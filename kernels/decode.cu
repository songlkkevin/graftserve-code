// Reference operators for Joint and Subset. Only the independent Direct12
// control uses the four-warp prefetch path. See engine.py for the host ABI.
#include "problem.cuh"
#include <cublas_v2.h>

namespace gs {
#include "operand.cuh"
#include "prefetch.cuh"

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

__global__ void reduce(Problem p,int parts) {
    int id=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    const Item& item=p.models[id];
    if(i>=item.rows*p.n) return;
    float v=0;
    for(int j=0;j<parts;j++) v+=p.partial[(j*p.rows+item.offset)*p.n+i];
    put(item.y,i,v);
}

template<bool Direct>
void launch(Problem p,int m,int parts,bool dump,cudaStream_t st) {
    dim3 grid=tile_grid(p,1,(p.n/16*parts+WARPS-1)/WARPS);
    if(m<=8) grouped<Direct,1><<<grid,WARPS*32,0,st>>>(p,parts,dump);
    else if(m<=16) grouped<Direct,2><<<grid,WARPS*32,0,st>>>(p,parts,dump);
    else grouped<Direct,4><<<grid,WARPS*32,0,st>>>(p,parts,dump);
}
} // namespace gs

using namespace gs;
extern "C" int gs_reference(const Problem* p,int direct,int parts,int dump,int prefetch,cudaStream_t st) {
    if(p->k<1 || p->k>MAX_MODELS || parts<1 || p->n<=0 || p->n%16 ||
       p->d<=0 || parts>p->d/16 || p->d%(16*parts) || (dump && !direct)) return -1;
    int m=0;
    for(int i=0;i<p->k;++i) {
        const auto& item=p->models[i];
        if(!item.delta || !item.y || !item.x || item.rows<1 || item.rows>32) return -2;
        m=max(m,item.rows);
    }
    if(prefetch) {
        if(!direct || dump || parts!=4 || p->d%(m<=8?512:256) || (m>1 && !p->packed_x)) return -3;
        if(m==1) pipeline<1>(*p,st);
        else if(m<=8) pipeline<8>(*p,st);
        else if(m<=16) pipeline<16>(*p,st);
        else pipeline<32>(*p,st);
        return cudaGetLastError();
    }
    if(parts>1 && !dump && !p->partial) return -4;
    if(direct) launch<true>(*p,m,parts,dump,st);
    else launch<false>(*p,m,parts,dump,st);
    if(parts>1 && !dump)
        reduce<<<dim3((m*p->n+255)/256,p->k),256,0,st>>>(*p,parts);
    return cudaGetLastError();
}

extern "C" int gs_cublas(const Problem* p,cudaStream_t st) {
    static thread_local cublasHandle_t handle=nullptr;
    if(!handle && cublasCreate(&handle)!=CUBLAS_STATUS_SUCCESS) return -1;
    if(cublasSetStream(handle,st)!=CUBLAS_STATUS_SUCCESS) return -2;
    const float alpha=1.0f,beta=0.f;
    for(int i=0;i<p->k;i++) {
        const Item& m=p->models[i];
        auto rc=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,p->n,m.rows,p->d,&alpha,
                          m.delta,CUDA_R_16BF,p->d,m.x,CUDA_R_16BF,p->d,&beta,
                          m.y,CUDA_R_16BF,p->n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
        if(rc!=CUBLAS_STATUS_SUCCESS) return (int)rc;
    }
    return 0;
}

extern "C" int gs_blas_version() {
    cublasHandle_t handle;
    int version=0;
    if(cublasCreate(&handle)!=CUBLAS_STATUS_SUCCESS) return -1;
    auto rc=cublasGetVersion(handle,&version);
    cublasDestroy(handle);
    return rc==CUBLAS_STATUS_SUCCESS ? version : -1;
}
