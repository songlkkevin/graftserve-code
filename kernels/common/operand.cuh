#pragma once
#include "problem.cuh"

namespace gs {
struct Acc {
    float v[4];
    __device__ __forceinline__ void mma(Fragment a,U b0,U b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
            : "r"(a.p[0]),"r"(a.p[1]),"r"(a.p[2]),"r"(a.p[3]),"r"(b0),"r"(b1));
    }
};
__device__ __forceinline__ void put(W *y,int i,float x) {
    reinterpret_cast<__nv_bfloat16*>(y)[i]=__float2bfloat16_rn(x);
}
__device__ __forceinline__ int pair_index(int row,int col,int d,int lane,int pair) {
    return (row+lane/4+(pair&1)*8)*d+col+(lane%4)*2+(pair/2)*8;
}
// Coalesce operand B for each warp. Pack the actual X every invocation,
// including graph replay. This never reads weights or persistent activations.
template<int Height>
__global__ void transpose_inputs(Problem p) {
    int model=blockIdx.y, tile=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    const Item& item=p.models[model];
    if(tile>=p.d/16) return;
    const U *x=reinterpret_cast<const U*>(item.x)+tile*8+lane%4;
    if constexpr(Height==8) {
        x+=(lane/4<item.rows?lane/4:0)*(p.d/2);
        auto out=reinterpret_cast<uint2*>(p.packed_x)+model*p.d*2;
        out[tile*32+lane]=make_uint2(x[0],x[4]);
    } else {
        #pragma unroll
        for(int t=0;t<Height/16;t++) {
            int row=lane/4+t*16;
            auto a=x+(row<item.rows?row:0)*(p.d/2);
            auto b=x+(row+8<item.rows?row+8:0)*(p.d/2);
            int i=((model*(p.d/16)+tile)*(Height/16)+t)*32+lane;
            p.packed_x[i]=make_uint4(a[0],a[4],b[0],b[4]);
        }
    }
}

template<int T>
__device__ __forceinline__ void consume_x(const Problem& p,int model,int col,
                                          int lane,Acc* acc,Fragment a) {
    if constexpr(T==1) {
        const auto b=reinterpret_cast<const uint2*>(p.packed_x)+model*p.d*2;
        uint2 v=b[col*32+lane];
        acc[0].mma(a,v.x,v.y);
    } else {
        #pragma unroll
        for(int t=0;t<T;t+=2) {
            int i=((model*(p.d/16)+col)*(T/2)+t/2)*32+lane;
            uint4 v=p.packed_x[i];
            acc[t].mma(a,v.x,v.y);
            acc[t+1].mma(a,v.z,v.w);
        }
    }
}

// For a fixed accumulator register, the four token pairs in a warp
// would alias the same eight banks. XOR their two bits into the bank ID.
// This permutation is self-inverse and preserves the 32-word read stripes.
__device__ __forceinline__ int swizzle(int index) {
    return index^((index>>2)&24);
}

// Issue independent, aligned main-stream loads for several MMA fragments
// before consuming any escape pointer. Only the main stream is read through
// these loads. The trusted offline packer guarantees the indicated alignment.
__device__ __forceinline__ uint2 issue_pair(const B *p) {
    uint2 x;
    asm volatile("ld.global.nc.v2.b32 {%0,%1},[%2];":"=r"(x.x),"=r"(x.y):"l"(p));
    return x;
}
} // namespace gs
