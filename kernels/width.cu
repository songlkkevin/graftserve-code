// One CTA owns G models and 16 output rows. The warps split D, decode the
// shared root in registers and combine FP32 partials in increasing warp order.
#include "problem.cuh"
namespace gs {
#include "operand.cuh"
}
#include "width.cuh"

namespace gs {
// Launching a matrix-wide unpack can exceed grid.y's 65535 limit. Keep
// adjacent models on the fast axis and split long tile ranges over grid.z.
constexpr unsigned slab_size=32768;
inline dim3 width_grid(const Problem& p,int g,unsigned blocks) {
    dim3 grid=tile_grid(p,g,blocks<slab_size?blocks:slab_size);
    grid.z=(blocks+slab_size-1)/slab_size;
    return grid;
}
__device__ __forceinline__ int width_tile(const Problem& p) {
    return tile_id(p)+blockIdx.z*slab_size;
}

template<int Bits, bool Compact>
__global__ void width_unpack(Problem p) {
    int i=width_tile(p)*blockDim.x+threadIdx.x;
    if(i>=p.n*p.d/8) return;
    int tile=i/32,lane=i%32;
    const Item& item=p.models[group_id(p)];
    Fragment a=r12_tile(p.root,tile,lane,p.n*p.d);
    if(item.delta) {
        Residual<Bits,Compact> q;
        q.read(item.delta,i,p.n*p.d);
        a=q.decode(item.delta,a);
    }
    // MMA assigns disjoint 4-byte pairs to each lane. Exchange the pairs
    // within a warp to emit two adjacent 16-byte stores per output row.
    // Swapping the halves of rows 4..7 and 12..15 avoids bank conflicts.
    __shared__ uint4 tmp[4][32];
    auto halves=tmp[threadIdx.x/32];
    int row=lane/4;
    U* words=reinterpret_cast<U*>(halves);
    #pragma unroll
    for(int j=0;j<4;j++) {
        int r=row+(j%2)*8, h=(j/2)^((r/4)&1);
        words[r*8+4*h+lane%4]=a.p[j];
    }
    __syncwarp();
    int r=lane/2, h=(lane%2)^((r/4)&1);
    int width=p.d/16;
    int k=((tile/width)*16+r)*p.d+tile%width*16+8*h;
    reinterpret_cast<uint4*>(item.y)[k/8]=halves[lane];
}

template<int H,int G>
__device__ __forceinline__ void finish(const Problem& p,int id,int stripe,
                                       Acc (&acc)[G][(H+7)/8]) {
    extern __shared__ float sums[];
    constexpr int stride=G*H*16;
    const int w=threadIdx.x/32, lane=threadIdx.x%32;
    #pragma unroll
    for(int g=0;g<G;g++) {
        float *slab=sums+stride*w+g*H*16;
        if constexpr(H==1) {
            if(lane%4==0) {
                slab[lane/4]=acc[g][0].v[0];
                slab[lane/4+8]=acc[g][0].v[2];
            }
        } else {
            #pragma unroll
            for(int t=0;t<H/8;t++) {
                #pragma unroll
                for(int j=0;j<4;j++)
                    slab[swizzle((t*8+lane%4*2+j%2)*16+lane/4+j/2*8)]=acc[g][t].v[j];
            }
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<stride;i+=blockDim.x) {
        const int g=i/(16*H), token=i/16%H;
        const Item& item=p.models[id+g];
        if(H>1 && token>=item.rows) continue;
        const int source=H==1?i:swizzle(i);
        float v=0;
        #pragma unroll 4
        for(int s=0;s<blockDim.x/32;s++) v+=sums[s*stride+source];
        put(item.y,token*p.n+stripe*16+i%16,v);
    }
}

// The 2..8 token kernel can consume two consecutive K=16 fragments with
// one uint4 load per model and lane. Keep the same 8*D BF16 scratch.
__global__ void transpose_pairs(Problem p) {
    int model=blockIdx.y, pair=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(pair>=p.d/32) return;
    const Item& item=p.models[model];
    int row=lane/4<item.rows?lane/4:0;
    auto x=reinterpret_cast<const U*>(item.x)+row*(p.d/2)+pair*16+lane%4;
    p.packed_x[model*p.d+pair*32+lane]=make_uint4(x[0],x[4],x[8],x[12]);
}

// Keep four contiguous uint2 tag pairs per fragment. The hot loop uses
// only standard U8S. No compact offsets or extra bit planes are needed.
template<int G>
struct PairedStage {
    static_assert(G==4 || G==5);
    static constexpr int Root=G==5;
    uint2 low[2], tag[2][G-Root];
    U high[2];
    __device__ __forceinline__ void issue(const Problem& p,int id,int first,int n){
        #pragma unroll
        for(int j=0;j<2;j++){
            int i=first+j*32;
            #pragma unroll
            for(int g=Root;g<G;g++) {
                auto ptr=reinterpret_cast<const uint2*>(p.models[id+g].delta)+i;
                tag[j][g-Root]=__ldcg(ptr);
            }
            auto a=reinterpret_cast<const uint2*>(p.root)+i;
            auto b=reinterpret_cast<const U*>(p.root+n)+i;
            low[j]=__ldcg(a);
            high[j]=__ldcg(b);
        }
    }

    __device__ __forceinline__ void consume(const Problem& p,int id,int col,int lane,int d,Acc (&acc)[G][1]) const {
        uint4 v[G];
        #pragma unroll
        for(int g=0;g<G;g++) {
            auto ptr=p.packed_x+(id+g)*d+col/2*32+lane;
            v[g]=*ptr;
        }
        #pragma unroll
        for(int j=0;j<2;j++) {
            Fragment a=expand_r12(p.root,low[j],high[j]);
            #pragma unroll
            for(int g=0;g<G;g++) {
                Fragment f=a;
                if(g>=Root) f=expand_half(p.models[id+g].delta,tag[j][g-Root],a);
                uint4 q=v[g];
                acc[g][0].mma(f,j?q.z:q.x,j?q.w:q.y);
            }
        }
    }
};

// Four U8S streams plus an optional root request. Specialize either D
// or the number of warps. The grid has no partial stripe or grid.z slab.
template<int G, int D=0>
__global__ __maxnreg__(G==5?112:96) void paired_linear(Problem p) {
    constexpr int H=8;
    const int w=threadIdx.x/32,lane=threadIdx.x%32;
    int stripe=tile_id(p), id=group_id(p)*G;
    int d=D?D:p.d;
    const int len=d/(16*(D?blockDim.x/32:4)), start=w*len;
    const int first=(stripe*(d/16)+start)*32+lane,n=p.n*d;
    Acc acc[G][1]={};
    PairedStage<G> current;
    current.issue(p,id,first,n);
    #pragma unroll 1
    for(int t=2;t<len;t+=2) {
        PairedStage<G> next;
        next.issue(p,id,first+t*32,n);
        current.consume(p,id,start+t-2,lane,d,acc);
        current=next;
    }
    current.consume(p,id,start+len-2,lane,d,acc);
    finish<H,G>(p,id,stripe,acc);
}

// Stage only fixed planes. The next tag fetch is independent of the
// current literal loads. Load X late since every stripe reuses it.
template<int Bits,bool Compact,int G,int H,int Steps,bool Root>
struct Stage {
    uint2 low[Steps];
    U high[Steps];
    Residual<Bits,Compact> tag[Steps][G-Root];

    __device__ __forceinline__ void issue(const Problem& p,int id,int first,int n) {
        #pragma unroll
        for(int j=0;j<Steps;j++) {
            int i=first+j*32;
            #pragma unroll
            for(int g=Root;g<G;g++) tag[j][g-Root].template read<true>(p.models[id+g].delta,i,n);
            auto lo=reinterpret_cast<const uint2*>(p.root)+i;
            auto hi=reinterpret_cast<const U*>(p.root+n)+i;
            low[j]=H!=8 || G==4?__ldcg(lo):*lo;
            high[j]=H!=8 || G==4?__ldcg(hi):*hi;
        }
    }

    __device__ __forceinline__ void consume(const Problem& p,int id,int col,int lane,
                                            Acc (&acc)[G][(H+7)/8]) const {
        #pragma unroll
        for(int j=0;j<Steps;j++) {
            if constexpr(H>8 || G>=3 || Root) {
                Fragment a=expand_r12(p.root,low[j],high[j]);
                #pragma unroll
                for(int g=0;g<G;g++) {
                    const Item& item=p.models[id+g];
                    Fragment b=a;
                    if(!Root || g!=0) b=tag[j][g-Root].decode(item.delta,a);
                    if constexpr(H==1) {
                        auto x=reinterpret_cast<const U*>(item.x)+(col+j)*8+lane%4;
                        acc[g][0].mma(b,x[0],x[4]);
                    } else consume_x<H/8>(p,id+g,col+j,lane,acc[g],b);
                }
            } else {
                uint2 x[G];
                #pragma unroll
                for(int g=0;g<G;g++) {
                    if constexpr(H==1) {
                        auto b=reinterpret_cast<const U*>(p.models[id+g].x)+(col+j)*8+lane%4;
                        x[g]=make_uint2(b[0],b[4]);
                    } else {
                        x[g]=reinterpret_cast<const uint2*>(p.packed_x)[(id+g)*p.d*2+(col+j)*32+lane];
                    }
                }
                Fragment a=expand_r12(p.root,low[j],high[j]);
                #pragma unroll
                for(int g=0;g<G;g++) {
                    Fragment b=tag[j][g].decode(p.models[id+g].delta,a);
                    acc[g][0].mma(b,x[g].x,x[g].y);
                }
            }
        }
    }
};

template<int Bits,bool Compact,int G,int H,int Steps,int D,bool Whole=false,bool Root=false>
__global__ __maxnreg__((H>8 || G>=3 || Root)?96:(H==1?80:64)) void staged_linear(Problem p) {
    const int lane=threadIdx.x%32, w=threadIdx.x/32;
    const int id=group_id(p)*G, stripe=Whole?width_tile(p)*4+w:(Root || G==3?width_tile(p):tile_id(p));
    if((Whole || Root || G==3) && stripe>=p.n/16) return;
    const int d=D?D:p.d, n=p.n*d;
    const int len=Whole?d/16:d/(16*(blockDim.x/32)), start=Whole?0:w*len;
    const int first=(stripe*(d/16)+start)*32+lane;
    Acc acc[G][(H+7)/8]={};
    using Packet=Stage<Bits,Compact,G,H,Steps,Root>;
    Packet current;
    current.issue(p,id,first,n);
    #pragma unroll 1
    for(int t=Steps;t<len;t+=Steps) {
        Packet next;
        next.issue(p,id,first+t*32,n);
        current.consume(p,id,start+t-Steps,lane,acc);
        current=next;
    }
    current.consume(p,id,start+len-Steps,lane,acc);
    if constexpr(Whole) {
        // One warp covers D. Preserve the MMA accumulation order and
        // bypass both the cross-warp sum and the shared-memory scratch.
        #pragma unroll
        for(int g=0;g<G;g++) {
            const Item& dst=p.models[id+g];
            #pragma unroll
            for(int j=0;j<H/2;j++) {
                int m=(j/4)*8+lane%4*2+j%2;
                int row=stripe*16+lane/4+(j/2)%2*8;
                if(m<dst.rows) put(dst.y,m*p.n+row,acc[g][j/4].v[j%4]);
            }
        }
    } else finish<H,G>(p,id,stripe,acc);
}

// Keep only one decoded MMA fragment live per consumer. The loop unroll
// gives ptxas independent main-plane and X loads around the literal reads.
template<int Bits,bool Compact,int G,int H,int Steps>
__global__ void width_linear(Problem p) {
    constexpr int T=(H+7)/8;
    const int w=threadIdx.x/32, lane=threadIdx.x%32;
    const int id=group_id(p)*G;
    const int stripe=width_tile(p);
    if(stripe>=p.n/16) return;
    const int length=p.d/(16*(blockDim.x/32)), start=w*length;
    const int begin=stripe*(p.d/16)+start;
    const int n=p.n*p.d;
    Acc acc[G][T]={};
    for(int t=0;t<length;t+=Steps) {
        #pragma unroll
        for(int j=0;j<Steps;j++) {
            int col=start+t+j, tile=begin+t+j;
            Fragment root=r12_tile(p.root,tile,lane,n);
            #pragma unroll
            for(int g=0;g<G;g++) {
                const Item& item=p.models[id+g];
                Fragment a=root;
                if(G>1 || item.delta) {
                    Residual<Bits,Compact> q;
                    q.read(item.delta,tile*32+lane,n);
                    a=q.decode(item.delta,root);
                }
                if constexpr(H==1) {
                    auto b=reinterpret_cast<const U*>(item.x)+col*8+lane%4;
                    acc[g][0].mma(a,b[0],b[4]);
                } else consume_x<T>(p,id+g,col,lane,acc[g],a);
            }
        }
    }
    finish<H,G>(p,id,stripe,acc);
}

template<int Bits,bool Compact,int H>
int launch_width(Problem p,int g,int parts,int u,cudaStream_t st) {
    int bytes=parts*g*H*16*sizeof(float);
    if(bytes>49152 || (H>1 && !p.packed_x)) return -4;
    // Co-schedule an active root with all its leaves. Swap descriptors
    // before packing X. The original x/y addresses still identify outputs.
    bool leaves=true;
    for(int i=0;i<p.k;i++) if(!p.models[i].delta) {
        if(g>1) { Item t=p.models[0]; p.models[0]=p.models[i]; p.models[i]=t; }
        leaves=false;
    }
    dim3 grid=width_grid(p,g,p.n/16);
    if constexpr(H==8 && Bits==8 && !Compact) {
        if(grid.z==1 && (leaves?g==4:g==5) && u==2 &&
           (parts==4 || (leaves && p.d==4096))) {
            transpose_pairs<<<dim3((p.d/32+3)/4,p.k),128,0,st>>>(p);
            if(!leaves)
                paired_linear<5><<<grid,128,bytes,st>>>(p);
            else if(p.d==4096)
                paired_linear<4,4096><<<grid,32*parts,bytes,st>>>(p);
            else
                paired_linear<4><<<grid,128,bytes,st>>>(p);
            return cudaGetLastError();
        }
    }
    if constexpr(H>1)
        transpose_inputs<H><<<dim3((p.d/16+3)/4,p.k),128,0,st>>>(p);
    if constexpr(H>8) {
        if(parts==1) {
            dim3 grid=width_grid(p,g,(p.n/16+3)/4);
            if(g==1 && u==4)
                staged_linear<Bits,Compact,1,H,4,0,true><<<grid,128,0,st>>>(p);
            else if(g==2 && u==2) {
                if(p.d==4096 && H==16)
                    staged_linear<Bits,Compact,2,H,2,4096,true><<<grid,128,0,st>>>(p);
                else staged_linear<Bits,Compact,2,H,2,0,true><<<grid,128,0,st>>>(p);
            } else return -5;
            return cudaGetLastError();
        }
    }
    if constexpr(H<=8) {
        if constexpr(Bits==8 && !Compact) {
            #define SET(G,R) if(g==G && u==2 && leaves!=R) { \
                staged_linear<8,false,G,H,2,0,false,R><<<grid,32*parts,bytes,st>>>(p); \
                return cudaGetLastError(); }
            SET(2,true)
            SET(3,true)
            SET(4,true)
            SET(5,true)
            SET(3,false)
            #undef SET
        }
        // The pipelined path has no speculative access beyond the last
        // K fragment and no per-tile model-kind check.
        if(leaves && grid.z==1) {
            #define PIPE(G,U,D) if(g==G && u==U) { \
                staged_linear<Bits,Compact,G,H,U,D><<<grid,32*parts,bytes,st>>>(p); \
                return cudaGetLastError(); }
            if constexpr(H==8 && Bits==8 && !Compact) {
                if(p.d==4096) { PIPE(2,2,4096) }
            }
            PIPE(2,2,0)
            PIPE(1,4,0)
            if constexpr(Bits==8 && !Compact) {
                if(p.d==4096) { PIPE(4,2,4096) }
                PIPE(4,2,0)
                PIPE(4,1,0)
                PIPE(1,2,0)
            }
            #undef PIPE
        }
    }
    #define RUN(G,U) if(g==G && u==U) { \
        width_linear<Bits,Compact,G,H,U><<<grid,32*parts,bytes,st>>>(p); \
        return cudaGetLastError(); }
    if constexpr(H<=8) {
        RUN(1,4)
        RUN(2,2)
        if constexpr(Bits==8 && !Compact) {
            RUN(1,1)
            RUN(1,2)
            RUN(1,8)
            RUN(2,1)
            RUN(2,4)
            RUN(4,1)
            RUN(4,2)
        }
    } else {
        RUN(1,2)
        RUN(2,2)
    }
    #undef RUN
    return -5;
}

template<int Bits,bool Compact=false>
int dispatch_width(Problem p,int g,int parts,int dump,int u,int m,cudaStream_t st) {
    if(dump) {
        width_unpack<Bits,Compact><<<width_grid(p,1,(p.n*p.d/8+127)/128),128,0,st>>>(p);
        return cudaGetLastError();
    }
    if(m==1) return launch_width<Bits,Compact,1>(p,g,parts,u,st);
    if(m<=8) return launch_width<Bits,Compact,8>(p,g,parts,u,st);
    if constexpr(Bits==8 && !Compact) {
        if(m<=16) return launch_width<Bits,Compact,16>(p,g,parts,u,st);
        return launch_width<Bits,Compact,32>(p,g,parts,u,st);
    }
    return -6;
}
} // namespace gs

extern "C" int gs_width(const gs::Problem *p,int bits,int compact,int g,int parts,
                         int dump,int u,cudaStream_t st) {
    using namespace gs;
    if(!p || !p->root || p->k<1 || p->k>MAX_MODELS || p->n<=0 || p->d<=0 ||
       p->n%16 || p->d%16 || size_t(p->n)*p->d>(1u<<29)) return -1;
    if(!dump && (g<1 || g>5 || p->k%g ||
       (parts!=1 && parts!=2 && parts!=4 && parts!=8 && parts!=16) ||
       (u!=1 && u!=2 && u!=4 && u!=8) || p->d%(16*parts*u))) return -2;
    int m=0,roots=0;
    for(int i=0;i<p->k;i++) {
        const Item& item=p->models[i];
        if(!item.y || (dump && uintptr_t(item.y)%16) ||
           (!dump && (!item.x || uintptr_t(item.x)%4 || (parts==1 && !item.delta) ||
           item.rows<1 || item.rows>32))) return -3;
        roots+=!item.delta;
        m=max(m,item.rows);
    }
    if(!dump && g>1 && (roots || g==3 || g==5) &&
       (bits!=8 || compact || m>8 || u!=2 || (roots && (roots!=1 || g!=p->k)) ||
        (g==5 && !roots))) return -3;
    if(!dump && parts==1 && (bits!=8 || compact || m<=8)) return -5;
    if(compact && bits==8) return dispatch_width<8,true>(*p,g,parts,dump,u,m,st);
    if(compact) return -7;
    #define CASE(B) case B: return dispatch_width<B>(*p,g,parts,dump,u,m,st)
    switch(bits) {
        CASE(4); CASE(5); CASE(6); CASE(7); CASE(8); CASE(9); CASE(10); CASE(11);
        default: return -7;
    }
    #undef CASE
}
