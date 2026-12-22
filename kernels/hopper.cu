// Optional SM90a kernel, compiled separately from the ordinary warp path.
// A is a lossless weight fragment per lane. One warpgroup of four warps
// shares an X tile (B) and writes 64 output features without split scratch.
#include "problem.cuh"

namespace gs {
using Desc=unsigned long long;

template<int Height>
__device__ __forceinline__ void product(float* c,Fragment a,Desc b) {
    // One four-register accumulator group for each eight tokens.
    if constexpr(Height==8)
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},%8,1,1,1,0;"
            : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
            : "r"(a.p[0]),"r"(a.p[1]),"r"(a.p[2]),"r"(a.p[3]),"l"(b) : "memory");
    if constexpr(Height==16)
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},%12,1,1,1,0;"
            : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),
              "+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
            : "r"(a.p[0]),"r"(a.p[1]),"r"(a.p[2]),"r"(a.p[3]),"l"(b) : "memory");
    if constexpr(Height==32)
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
            "{%16,%17,%18,%19},%20,1,1,1,0;"
            : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),
              "+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
              "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),
              "+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15])
            : "r"(a.p[0]),"r"(a.p[1]),"r"(a.p[2]),"r"(a.p[3]),"l"(b) : "memory");
}

template<int Height,int Steps>
__device__ __forceinline__ void stage_x(U addr,const Item& item,int d,int first) {
    // 128-byte K-major swizzle. Each panel spans 64 consecutive BF16s.
    // Both panels and the two stages start at a multiple of 1024 bytes.
    #pragma unroll
    for(int i=threadIdx.x;i<Height*Steps*2;i+=128) {
        int row=(i/8)%Height, chunk=(i/(8*Height))*8+i%8;
        const W* x=item.x+(row<item.rows?row:0)*d+first+chunk*8;
        U dest=addr+16*(i^(row&7));
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(dest),"l"(x) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int Method,int Height,int Steps>
__global__ __launch_bounds__(128) void warpgroup(Problem p) {
    constexpr int stage_bytes=Height*Steps*32;
    __shared__ __align__(1024) B storage[stage_bytes*2];
    const U smem=U(__cvta_generic_to_shared(storage));
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int stripe=tile_id(p)*4+warp;
    const Item& item=p.models[group_id(p)];
    float c[Height/2]={};
    stage_x<Height,Steps>(smem,item,p.d,0);
    const int length=p.d/(16*Steps);
    for(int s=0;s<length;s++) {
        const U stage=smem+(s&1)*stage_bytes;
        if(s+1<length) stage_x<Height,Steps>(smem+((s+1)&1)*stage_bytes,item,p.d,(s+1)*16*Steps);
        Fragment a[Steps];
        #pragma unroll
        for(int j=0;j<Steps;j++) {
            int tile=stripe*(p.d/16)+s*Steps+j;
            if constexpr(Method==DIRECT12) a[j]=r12_tile(item.delta,tile,lane,p.n*p.d);
            else {
                Fragment root;
                if constexpr(Method==(ROOT12|HALF_PTR)) root=r12_tile(p.root,tile,lane,p.n*p.d);
                else if constexpr(Method==ANCHOR) root=anchor_tile(p.root,tile,lane);
                else root=Fragment::load(p.root+512*tile+16*lane);
                a[j]=fixed_tile<Method&15>(item.delta,tile,root,lane,p.n*p.d);
            }
        }
        if(s+1<length) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        // Enforce the compiler dependency as well as the hardware WGMMA fence.
        #pragma unroll
        for(int j=0;j<Steps;j++) {
            asm volatile("" :: "r"(a[j].p[0]),"r"(a[j].p[1]),"r"(a[j].p[2]),"r"(a[j].p[3]));
        }
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        // K-major: 1 * 16B leading, 64 * 16B stride for eight rows.
        Desc base=(1ull<<62)|(64ull<<32)|(1ull<<16)|(stage>>4);
        #pragma unroll
        for(int j=0;j<Steps;j++) product<Height>(c,a[j],base+(j/4)*Height*8+(j%4)*2);
        asm volatile("wgmma.commit_group.sync.aligned;\n"
                     "wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    #pragma unroll
    for(int j=0;j<Height/2;j++) {
        int r=(j/4)*8+2*(lane%4)+j%2;
        int col=stripe*16+lane/4+(j%4)/2*8;
        if(r<item.rows) reinterpret_cast<__nv_bfloat16*>(item.y)[r*p.n+col]=__float2bfloat16_rn(c[j]);
    }
}

template<int Method,int Height>
void wg_launch(Problem p,int steps,cudaStream_t st) {
    dim3 grid=tile_grid(p,1,p.n/64);
    if(steps==4) warpgroup<Method,Height,4><<<grid,128,0,st>>>(p);
    if(steps==8) warpgroup<Method,Height,8><<<grid,128,0,st>>>(p);
}

template<int Method>
void wg_height(Problem p,int m,int steps,cudaStream_t st) {
    if(m<=8) wg_launch<Method,8>(p,steps,st);
    else if(m<=16) wg_launch<Method,16>(p,steps,st);
    else wg_launch<Method,32>(p,steps,st);
}
} // namespace gs

using namespace gs;
extern "C" int gs_wg(const Problem* p,int method,int steps,cudaStream_t st) {
    if(p->k<1 || p->k>8 || p->n%64 || (steps!=4 && steps!=8) || p->d%(steps*16) ||
       p->packed_x || p->partial || p->tile_n!=64 || (method!=DIRECT12 && !p->root)) return -20;
    int m=0;
    for(int i=0;i<p->k;i++) {
        if(!p->models[i].delta || !p->models[i].x || uintptr_t(p->models[i].x)%16 ||
           !p->models[i].y || p->models[i].rows<1 || p->models[i].rows>32) return -21;
        m=max(m,p->models[i].rows);
    }
    if(method==(ROOT12|HALF_PTR)) wg_height<ROOT12|HALF_PTR>(*p,m,steps,st);
    else if(method==HALF_PTR) wg_height<HALF_PTR>(*p,m,steps,st);
    else if(method==ANCHOR) wg_height<ANCHOR>(*p,m,steps,st);
    else if(method==DIRECT12) wg_height<DIRECT12>(*p,m,steps,st);
    else return -22;
    return cudaGetLastError();
}
