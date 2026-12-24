#pragma once
#include "operand.cuh"

namespace gs {
template<int G,int H,int S,int First,int Groups=1>
__device__ __forceinline__ void store(const Problem& p,int stripe,Acc (&acc)[G]) {
    extern __shared__ float reduction[];
    // Multiple output stripes reuse one block of activations. Give each
    // stripe independent storage and independent ranks within its reduction.
    constexpr int stride=G*H*16;
    const int group=Groups==1?0:threadIdx.x/(S*32);
    float* sums=reduction+group*S*stride;
    const int tid=threadIdx.x-group*S*32,w=tid/32,lane=tid%32;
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
            for(int j=0;j<4;j++) {
                if(lane%4<H/2) slab[swizzle((lane%4*2+j%2)*16+lane/4+j/2*8)]=acc[g].v[j];
            }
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
        // With fewer than 8 rows, the group ID can affect swizzle().
        const int src=H==1?i:(H==8?swizzle(i):g*16*H+swizzle(i%(16*H)));
        float v=0;
        #pragma unroll
        for(int s=0;s<S;s++) v+=sums[s*stride+src];
        put(item.y,token*p.n+stripe*16+i%16,v);
    }
}
} // namespace gs
