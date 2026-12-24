#pragma once
#include "common/operand.cuh"
#include "codec/direct12.cuh"

namespace gs {
// Dense BF16 and independent Direct12 use identical MMA and FP32 split
// reduction order. A generic Direct12 call also supports bitwise export.
template<bool Direct,int T>
__global__ void grouped(Problem p,int parts,bool dump) {
    const int lane=threadIdx.x%32;
    const int stripe=tile_id(p)*WARPS+threadIdx.x/32;
    if(stripe>=p.n/16*parts) return;
    const int row=(p.order&2)?16*(stripe%(p.n/16)):16*(stripe/parts);
    const int split=(p.order&2)?stripe/(p.n/16):stripe%parts;
    const Item& item=p.models[group_id(p)];
    const int tiles=p.d/(16*parts), start=(row/16)*(p.d/16)+split*tiles;
    Acc acc[T]={};
    for(int it=0;it<tiles;++it) {
        const int col=(it+split*tiles)*16;
        Fragment a;
        if constexpr(Direct) {
            a=r12_tile(item.delta,start+it,lane,p.n*p.d);
            if(dump) {
                #pragma unroll
                for(int j=0;j<4;++j)
                    reinterpret_cast<U*>(item.y)[pair_index(row,col,p.d,lane,j)/2]=a.p[j];
                continue;
            }
        } else {
            #pragma unroll
            for(int j=0;j<4;++j)
                a.p[j]=reinterpret_cast<const U*>(item.delta)[pair_index(row,col,p.d,lane,j)/2];
        }
        #pragma unroll
        for(int t=0;t<T;++t) {
            int token=lane/4+t*8;
            const W* x=item.x+(token<item.rows?token:0)*p.d+col+2*(lane%4);
            const U *b=reinterpret_cast<const U*>(x);
            acc[t].mma(a,b[0],b[4]);
        }
    }
    if(dump) return;
    #pragma unroll
    for(int t=0;t<T;++t) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            int token=t*8+2*(lane%4)+(j%2);
            int out=row+lane/4+(j/2)*8;
            if(token<item.rows) {
                if(parts==1) put(item.y,token*p.n+out,acc[t].v[j]);
                else p.partial[(split*p.rows+item.offset+token)*p.n+out]=acc[t].v[j];
            }
        }
    }
}

template<bool Direct>
void launch(Problem p,int m,int parts,bool dump,cudaStream_t st) {
    dim3 grid=tile_grid(p,1,(p.n/16*parts+WARPS-1)/WARPS);
    if(m<=8) grouped<Direct,1><<<grid,WARPS*32,0,st>>>(p,parts,dump);
    else if(m<=16) grouped<Direct,2><<<grid,WARPS*32,0,st>>>(p,parts,dump);
    else grouped<Direct,4><<<grid,WARPS*32,0,st>>>(p,parts,dump);
}

void launch_direct12(Problem p, int rows, int parts, bool dump, bool prefetch, cudaStream_t st);
} // namespace gs
