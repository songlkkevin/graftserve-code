// H20 decode. Exact, standard Direct12 and U8S streams, no repacking of
// weights. Each CTA computes 16 rows, with a contiguous K range per warp.
#include "problem.cuh"
namespace gs {
#include "operand.cuh"

namespace bandwidth {
constexpr int D=4096;
constexpr int pairs=D/32;

// Each literal is one ordinary, aligned uint2. The larger L2 hint does
// not widen the load. In particular, no padding is required at the end
// of the compressed buffer. The packer orders literals by tile/half/lane.
__device__ __forceinline__ uint2 literal(const uint2* ptr) {
    uint2 v;
    asm("ld.global.L2::256B.v2.u32 {%0,%1}, [%2];"
        : "=r"(v.x),"=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ Fragment restore_ulp(const B* delta,uint2 tag,Fragment root) {
    auto stream=reinterpret_cast<const uint2*>(delta);
    Fragment f=add_bytes(root,tag);
    if(tag.x<(1u<<28)) {
        uint2 v=literal(stream+tag.x);
        f.p[0]=v.x; f.p[1]=v.y;
    }
    if(tag.y<(1u<<28)) {
        uint2 v=literal(stream+tag.y);
        f.p[2]=v.x; f.p[3]=v.y;
    }
    return f;
}

// Pack two adjacent m16n8k16 B operands in a single vector. For a single
// token, only the four distinct lane values are needed for each pair.
template<int H>
__global__ void pack_inputs(Problem p) {
    int pair=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    const Item& item=p.models[blockIdx.y];
    if(H==1 && lane>=4) return;
    int row=H==1 || lane/4>=item.rows?0:lane/4;
    auto x=reinterpret_cast<const U*>(item.x)+row*(D/2)+pair*16+lane%4;
    p.packed_x[(blockIdx.y*pairs+pair)*4*H+lane]=make_uint4(x[0],x[4],x[8],x[12]);
}

template<int G,int H,int S,int First>
__device__ __forceinline__ void store(const Problem& p,int stripe,Acc (&acc)[G]) {
    extern __shared__ float sums[];
    constexpr int stride=G*H*16;
    const int tid=threadIdx.x,w=tid/32,lane=tid%32;
    #pragma unroll
    for(int g=0;g<G;g++) {
        float *slab=sums+stride*w+g*H*16;
        if constexpr(H==1) {
            if(lane%4==0){
                slab[lane/4]=acc[g].v[0];
                slab[lane/4+8]=acc[g].v[2];
            }
        } else {
            #pragma unroll
            for(int j=0;j<4;j++) slab[swizzle((lane%4*2+j%2)*16+lane/4+j/2*8)]=acc[g].v[j];
        }
    }
    __syncthreads();
    // S is constant, so reduction is in the same rank order as the
    // dense FP32 reference. Extra activation rows never reach Y.
    #pragma unroll
    for(int i=tid;i<stride;i+=S*32) {
        const int g=i/(16*H),token=i/16%H;
        const Item& item=p.models[First+g];
        if(H>1 && token>=item.rows) continue;
        const int src=H==1?i:swizzle(i);
        float v=0;
        #pragma unroll
        for(int s=0;s<S;s++) v+=sums[s*stride+src];
        put(item.y,token*p.n+stripe*16+i%16,v);
    }
}

// First is a compile-time variant slot. In a joint CTA all G destinations
// reuse one expanded root. When G=5 slot zero also has a live base request.
template<int G,int H,int First>
struct Packet {
    static constexpr int root=G==5;
    uint2 low[2],tag[2][G-root];
    U high[2];

    template<class T>
    __device__ __forceinline__ static T load_root(const T* addr) {
        if constexpr(G==5) return __ldcs(addr);
        if constexpr(H==8 && (G==1 || G==3)) return *addr;
        return __ldcg(addr);
    }

    __device__ __forceinline__ void issue(const Problem& p,int first) {
        #pragma unroll
        for(int j=0;j<2;j++) {
            int i=first+j*32;
            #pragma unroll
            for(int g=root;g<G;g++) {
                auto ptr=reinterpret_cast<const uint2*>(p.models[First+g].delta)+i;
                if constexpr(G==5) tag[j][g-root]=__ldcs(ptr);
                else if constexpr(G==4) tag[j][g-root]=*ptr;
                else tag[j][g-root]=__ldcg(ptr);
            }
            low[j]=load_root(reinterpret_cast<const uint2*>(p.root)+i);
            high[j]=load_root(reinterpret_cast<const U*>(p.root+p.n*D)+i);
        }
    }

    __device__ __forceinline__ void consume(const Problem& p,int pair,int lane,Acc (&acc)[G]) {
        uint4 x[G];
        #pragma unroll
        for(int g=0;g<G;g++) {
            if constexpr(H==8)
                x[g]=p.packed_x[((First+g)*pairs+pair)*32+lane];
            else if constexpr(G>=4)
                x[g]=p.packed_x[(g*pairs+pair)*4+lane%4];
            else {
                auto v=reinterpret_cast<const U*>(p.models[First+g].x)+pair*16+lane%4;
                x[g]=make_uint4(v[0],v[4],v[8],v[12]);
            }
        }
        #pragma unroll
        for(int j=0;j<2;j++) {
            Fragment a=expand_r12(p.root,low[j],high[j]);
            #pragma unroll
            for(int g=0;g<G;g++) {
                Fragment f=a;
                if(g>=root) f=restore_ulp(p.models[First+g].delta,tag[j][g-root],a);
                acc[g].mma(f,j?x[g].z:x[g].x,j?x[g].w:x[g].y);
            }
        }
    }
};

template<int G,int H,int First,int S,int Steps,int Reg>
__global__ __maxnreg__(Reg) void project(Problem p) {
    static_assert(G==1 || First==0);
    static_assert(pairs%(S*Steps)==0);
    const int lane=threadIdx.x%32,w=threadIdx.x/32;
    const int stripe=blockIdx.x;
    constexpr int len=pairs/S;
    int start=w*len;
    int base=(stripe*pairs+start)*64+lane;
    Acc acc[G]={};
    using Stage=Packet<G,H,First>;
    Stage current[Steps];
    #pragma unroll
    for(int j=0;j<Steps;j++) current[j].issue(p,base+j*64);
    constexpr int roll=G==4?2:1;
    #pragma unroll roll
    for(int t=Steps;t<len;t+=Steps) {
        Stage next[Steps];
        #pragma unroll
        for(int j=0;j<Steps;j++) next[j].issue(p,base+(t+j)*64);
        #pragma unroll
        for(int j=0;j<Steps;j++) {
            current[j].consume(p,start+t-Steps+j,lane,acc);
            current[j]=next[j];
        }
    }
    #pragma unroll
    for(int j=0;j<Steps;j++) current[j].consume(p,start+len-Steps+j,lane,acc);
    store<G,H,S,First>(p,stripe,acc);
}

template<int G,int H,int First=0>
inline void launch(const Problem& p,cudaStream_t stream) {
    constexpr int reg=G==1?64:G==2?80:G==3?(H==1?64:80):G==4?96:128;
    constexpr int parts=G<=3?8:4,steps=G<=2?2:1;
    constexpr int bytes=parts*G*H*16*sizeof(float);
    project<G,H,First,parts,steps,reg><<<p.n/16,32*parts,bytes,stream>>>(p);
}

template<int H>
inline int dispatch(Problem p,int group,cudaStream_t stream) {
    if(H>1 || group>=4) {
        if(!p.packed_x) return -5;
        pack_inputs<H><<<dim3(pairs/4,p.k),128,0,stream>>>(p);
        if(auto e=cudaGetLastError()) return e;
    }
    switch(group) {
        case 1:
            launch<1,H,0>(p,stream);
            if(p.k>1) launch<1,H,1>(p,stream);
            if(p.k>2) launch<1,H,2>(p,stream);
            if(p.k>3) launch<1,H,3>(p,stream);
            break;
        case 2: launch<2,H>(p,stream);break;
        case 3: launch<3,H>(p,stream);break;
        case 4: launch<4,H>(p,stream);break;
        case 5: launch<5,H>(p,stream);break;
        default:return -4;
    }
    return cudaGetLastError();
}
} // namespace bandwidth
} // namespace gs

extern "C" int gs_bandwidth(const gs::Problem* args,int group,int parts,int unroll,cudaStream_t stream) {
    using namespace gs;
    if(!args) return -1;
    Problem p=*args;
    if(!p.root || p.d!=bandwidth::D || p.n<=0 || p.n%16 || p.n>(1<<29)/p.d
       || p.k<1 || p.k>5 || (group!=1 && group!=p.k)
       || parts!=(group<=3?8:4) || unroll!=(group<=2?4:2)) return -1;
    int root=-1,rows=1;
    for(int i=0;i<p.k;i++){
        const Item& item=p.models[i];
        if(!item.x || !item.y || item.rows<1 || item.rows>8) return -2;
        if(item.rows>rows) rows=item.rows;
        if(!item.delta) {
            if(root!=-1) return -3;
            root=i;
        }
    }
    if((root>=0)!=(group==5) || (p.k==5 && group!=5)) return -3;
    // Move descriptors, never data. Output pointers follow their inputs.
    if(root>0) {
        Item tmp=p.models[0];
        p.models[0]=p.models[root];
        p.models[root]=tmp;
    }
    if(rows==1) return bandwidth::dispatch<1>(p,group,stream);
    return bandwidth::dispatch<8>(p,group,stream);
}
