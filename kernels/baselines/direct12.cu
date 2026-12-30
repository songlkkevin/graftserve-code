#include "reference.cuh"

namespace gs {
// Independent Direct12 baseline. Four warps split the input dimension and
// reduce in rank order. Load a group of low/high codes before following any
// literal pointer, keeping the weights in registers throughout.
template<int Height, int Steps>
__global__ __launch_bounds__(128, 6) void prefetched(Problem p) {
    constexpr int T=(Height+7)/8, stride=Height*16;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int model=group_id(p), stripe=tile_id(p);
    const Item& item=p.models[model];
    int length=p.d/64, start=warp*length;
    int first=(stripe*(p.d/16)+start)*32+lane;
    Acc acc[T]={};
    for(int t=0;t<length;t+=Steps) {
        uint2 low[Steps];
        U high[Steps];
        Fragment a[Steps];
        #pragma unroll
        for(int j=0;j<Steps;j++)
            low[j]=issue_pair(item.delta+8*(first+(t+j)*32));
        #pragma unroll
        for(int j=0;j<Steps;j++)
            high[j]=__ldg(reinterpret_cast<const U*>(item.delta+p.n*p.d)+first+(t+j)*32);
        #pragma unroll
        for(int j=0;j<Steps;j++)
            a[j]=expand_r12(item.delta,low[j],high[j]);
        #pragma unroll
        for(int j=0;j<Steps;j++) {
            int col=start+t+j;
            if constexpr(Height==1) {
                auto b=reinterpret_cast<const U*>(item.x)+col*8+lane%4;
                acc[0].mma(a[j],b[0],b[4]);
            } else {
                consume_x<T>(p,model,col,lane,acc,a[j]);
            }
        }
    }

    __shared__ float sums[4*stride];
    #pragma unroll
    for(int t=0;t<T;t++) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            int token=t*8+2*(lane%4)+j%2;
            int row=lane/4+(j/2)*8;
            if(Height!=1 || token==0)
                sums[warp*stride+swizzle(token*16+row)]=acc[t].v[j];
        }
    }
    __syncthreads();
    #pragma unroll
    for(int i=threadIdx.x;i<stride;i+=128) {
        int token=i/16;
        if(token>=item.rows) continue;
        float v=0;
        #pragma unroll
        for(int j=0;j<4;j++) v+=sums[j*stride+swizzle(i)];
        put(item.y,token*p.n+stripe*16+i%16,v);
    }
}

template<int Height>
void pipeline(Problem p,cudaStream_t st) {
    if constexpr(Height>1)
        transpose_inputs<Height><<<dim3((p.d/16+3)/4,p.k),128,0,st>>>(p);
    constexpr int steps=Height<=8?8:4;
    prefetched<Height,steps><<<tile_grid(p,1,p.n/16),128,0,st>>>(p);
}

void launch_direct12(Problem p, int rows, int parts, bool dump, bool prefetch, cudaStream_t st) {
    if (!prefetch) {
        launch<true>(p,rows,parts,dump,st);
        return;
    }
    if (rows==1) pipeline<1>(p,st);
    else if (rows<=8) pipeline<8>(p,st);
    else if (rows<=16) pipeline<16>(p,st);
    else pipeline<32>(p,st);
}
} // namespace gs
