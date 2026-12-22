#pragma once
// Included inside namespace gs. X is small and shared across all output rows.
// An optional online shuffle makes its two consecutive MMA fragments a uint4.
__global__ void pack_x(Problem p) {
    const Item& item=p.models[blockIdx.y];
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=item.rows*(p.d/8)) return;
    const U *x=reinterpret_cast<const U*>(item.x)+(idx/4)*16+idx%4;
    p.packed_x[item.offset*(p.d/8)+idx]=make_uint4(x[0],x[4],x[8],x[12]);
}

template<int G,int T,int Unroll,bool Packed>
__device__ __forceinline__ void vector_loop(Problem p,Acc (&acc)[G][T],int start,
                                            int tiles,int split,int lane,int first) {
    constexpr int unroll=Unroll/2;
    #pragma unroll unroll
    for(int j=0;j<tiles/2;j++) {
        int i=start/2+j;
        int col=split*(tiles/2)+j;
        Fragment a=Fragment::load(p.root+1024*i+16*lane);
        Fragment b=Fragment::load(p.root+1024*i+512+16*lane);
        #pragma unroll
        for(int g=0;g<G;g++) {
            const Item& item=p.models[first+g];
            uint4 d=reinterpret_cast<const uint4*>(item.delta)[32*i+lane];
            Fragment w0=pointer_decode(item.delta,make_uint2(d.x,d.y),a);
            Fragment w1=pointer_decode(item.delta,make_uint2(d.z,d.w),b);
            #pragma unroll
            for(int t=0;t<T;t++) {
                int token=lane/4+t*8;
                if(token>=item.rows) token=0;
                uint4 x;
                if constexpr(Packed) {
                    x=p.packed_x[(item.offset+token)*(p.d/8)+4*col+lane%4];
                } else {
                    const U *v=reinterpret_cast<const U*>(item.x)+token*(p.d/2)+col*16+lane%4;
                    x=make_uint4(v[0],v[4],v[8],v[12]);
                }
                acc[g][t].mma(w0,x.x,x.y);
                acc[g][t].mma(w1,x.z,x.w);
            }
        }
    }
}
