// On-chip lossless restore directly into BF16 MMA operands. No intermediate
// dense weight buffer on the linear path. See engine.py for the host ABI.
#include "problem.cuh"
#include "zip_root.cuh"
#include <cublas_v2.h>

namespace gs {
#include "operand.cuh"
#include "vector.cuh"
#include "block.cuh"
#include "prefetch.cuh"

template<int Algorithm,int G,int T,int Uroll=0,bool Packed=false>
__global__ void grouped(Problem p,int parts,bool dump) {
    constexpr int Method=Algorithm&15;
    __shared__ U shared[(Method==C4)?WARPS*256:1];
    int w=threadIdx.x/32, lane=threadIdx.x%32;
    int stripe=tile_id(p)*WARPS+w;
    if(stripe>=p.n/16*parts) return;
    int row=(p.order&2)?16*(stripe%(p.n/16)):16*(stripe/parts);
    int split=(p.order&2)?stripe/(p.n/16):stripe%parts;
    int first=group_id(p)*G;
    int tiles=p.d/(16*parts), start=(row/16)*(p.d/16)+split*tiles;
    Acc acc[G][T]={};
    AnsDecoder state[G];
    RegisterDecoder registers[G];
    ByteAnsDecoder single[G];
    PairDecoder<Method==ANS8?8:Method==ANS4?4:2> paired[G];
    // For a full group of leaves, remove both the root-bypass and validation
    // branches. This lets the compiler move independent memory reads ahead
    // of the dependent exception loads and overlap successive K tiles.
    if constexpr(Method==VEC && Uroll) {
        vector_loop<G,T,Uroll,Packed>(p,acc,start,tiles,split,lane,first);
    } else {
    constexpr int unroll=Uroll?Uroll:1;
    #pragma unroll unroll
    for(int it=0;it<tiles;++it) {
        int tile=start+it;
        int col=(it+split*tiles)*16;
        Fragment root;
        if constexpr(Algorithm&ZIP_ROOT) root=zip_tile(p.root,tile,p.d,lane);
        else if constexpr(Algorithm&ROOT12) root=r12_tile(p.root,tile,lane,p.n*p.d);
        else if constexpr(Method==ANCHOR) root=anchor_tile(p.root,tile,lane);
        else if constexpr(Method!=RAW && Method!=DIRECT12) root=Fragment::load(p.root+512*tile+16*lane);
        #pragma unroll
        for(int g=0;g<G;++g) {
            const Item& item=p.models[first+g];
            const B *data=item.delta;
            Fragment a;
            if constexpr(Method==RAW) {
                #pragma unroll
                for(int j=0;j<4;++j)
                    a.p[j]=reinterpret_cast<const U*>(data)[pair_index(row,col,p.d,lane,j)/2];
            } else if constexpr(Method==DIRECT12) a=r12_tile(data,tile,lane,p.n*p.d);
            else if(!Uroll && !data) {
                if constexpr(Method==ANCHOR) a=exact_root(p.root,tile,lane,p.n*p.d,root);
                else a=root;
            }
            else if constexpr(Method==C4) a=c4_tile(data,tile,root,shared+w*256,lane);
            else if constexpr(Method==ANS) a=state[g].next(data,tile,root,lane);
            else if constexpr(Method==ANS1) a=single[g].next(data,tile,root,lane);
            else if constexpr(Method==ANS8R) a=registers[g].next(data,tile,root,lane,p.n*p.d);
            else if constexpr(Method==ANS2 || Method==ANS4 || Method==ANS8) a=paired[g].next(data,tile,root,lane,p.n*p.d);
            else a=fixed_tile<Method>(data,tile,root,lane,p.n*p.d);
            if(!Uroll && dump) {
                #pragma unroll
                for(int j=0;j<4;++j)
                    reinterpret_cast<U*>(item.y)[pair_index(row,col,p.d,lane,j)/2]=a.p[j];
            } else if constexpr(Packed && Method==HALF_PTR) {
                consume_x<T>(p,first+g,it+split*tiles,lane,acc[g],a);
            } else {
                #pragma unroll
                for(int t=0;t<T;++t) {
                    int token=lane/4+t*8;
                    const W* x=item.x+(token<item.rows?token:0)*p.d+col+2*(lane%4);
                    const U *b=reinterpret_cast<const U*>(x);
                    acc[g][t].mma(a,b[0],b[4]);
                }
            }
        }
    }
    }
    if(!Uroll && dump) return;
    #pragma unroll
    for(int g=0;g<G;++g) {
        const Item& item=p.models[first+g];
        #pragma unroll
        for(int t=0;t<T;++t) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                int token=t*8+2*(lane%4)+(j%2);
                int out=row+lane/4+(j/2)*8;
                if(token<item.rows) {
                    if(parts==1) put(item.y,token*p.n+out,acc[g][t].v[j]);
                    else p.partial[((split*p.rows+item.offset+token)*p.n)+out]=acc[g][t].v[j];
                }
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

template<int F,int G>
void launch(Problem p,int m,int parts,bool dump,cudaStream_t st) {
    dim3 grid=tile_grid(p,G,(p.n/16*parts+WARPS-1)/WARPS);
    if(m<=8) grouped<F,G,1><<<grid,WARPS*32,0,st>>>(p,parts,dump);
    else if(m<=16) grouped<F,G,2><<<grid,WARPS*32,0,st>>>(p,parts,dump);
    else grouped<F,G,4><<<grid,WARPS*32,0,st>>>(p,parts,dump);
}

template<int F>
void dispatch(Problem p,int g,int m,int parts,bool dump,cudaStream_t st) {
    if(g==1) launch<F,1>(p,m,parts,dump,st);
    if(g==2) launch<F,2>(p,m,parts,dump,st);
    if(g==4) launch<F,4>(p,m,parts,dump,st);
}
template<int Method,int G>
void leaves(Problem p,int u,int parts,cudaStream_t st) {
    dim3 grid=tile_grid(p,G,(p.n/16*parts+WARPS-1)/WARPS);
    if constexpr(Method==VEC) {
        if(p.packed_x) {
            if(u==2) grouped<VEC,G,1,2,true><<<grid,WARPS*32,0,st>>>(p,parts,false);
            if(u==4) grouped<VEC,G,1,4,true><<<grid,WARPS*32,0,st>>>(p,parts,false);
            return;
        }
    } else if(u==1) grouped<Method,G,1,1><<<grid,WARPS*32,0,st>>>(p,parts,false);
    if(u==2) grouped<Method,G,1,2><<<grid,WARPS*32,0,st>>>(p,parts,false);
    if(u==4) grouped<Method,G,1,4><<<grid,WARPS*32,0,st>>>(p,parts,false);
}

template<int Method>
void fast(Problem p,int g,int u,int parts,cudaStream_t st) {
    if(g==1) leaves<Method,1>(p,u,parts,st);
    if(g==2) leaves<Method,2>(p,u,parts,st);
    if(g==4) leaves<Method,4>(p,u,parts,st);
}
template<int F>
void coded(Problem p,int g,int parts,cudaStream_t st) {
    dim3 grid=tile_grid(p,g,(p.n/16*parts+WARPS-1)/WARPS);
    if(g==1) grouped<F,1,1,1><<<grid,WARPS*32,0,st>>>(p,parts,false);
    if(g==2) grouped<F,2,1,1><<<grid,WARPS*32,0,st>>>(p,parts,false);
    if(g==4) grouped<F,4,1,1><<<grid,WARPS*32,0,st>>>(p,parts,false);
}

template<int G,int T>
void larger(Problem p,int u,int parts,cudaStream_t st) {
    dim3 grid=tile_grid(p,G,(p.n/16*parts+WARPS-1)/WARPS);
    if(u==1) grouped<PTR,G,T,1><<<grid,WARPS*32,0,st>>>(p,parts,false);
    if(u==2) grouped<PTR,G,T,2><<<grid,WARPS*32,0,st>>>(p,parts,false);
}

template<int T>
void large_m(Problem p,int g,int u,int parts,cudaStream_t st) {
    if(g==1) larger<1,T>(p,u,parts,st);
    if(g==2) larger<2,T>(p,u,parts,st);
    if(g==4) larger<4,T>(p,u,parts,st);
}
template<int T,int G>
void split_leaf(Problem p,int u,int parts,cudaStream_t st) {
    dim3 grid=tile_grid(p,G,(p.n/16*parts+WARPS-1)/WARPS);
    if(u==1) grouped<HALF_PTR,G,T,1,true><<<grid,WARPS*32,0,st>>>(p,parts,false);
    if(u==2) grouped<HALF_PTR,G,T,2,true><<<grid,WARPS*32,0,st>>>(p,parts,false);
}
template<int T>
void coalesced(Problem p,int g,int u,int parts,cudaStream_t st) {
    transpose_inputs<T*8><<<dim3((p.d/16+3)/4,p.k),128,0,st>>>(p);
    if(g==1) split_leaf<T,1>(p,u,parts,st);
    if(g==2) split_leaf<T,2>(p,u,parts,st);
    if(g==4) split_leaf<T,4>(p,u,parts,st);
}
} // namespace gs

using namespace gs;
extern "C" int gs_run(const Problem* p,int method,int g,int parts,int dump,int u,int block,cudaStream_t st) {
    int codec=method&15;
    if((method&ZIP_ROOT) && ((p->d%64) || (p->n%64) || u || block)) return -9;
    if(g>4 && (!(g==5 || g==8) || !block || !u || p->k!=g)) return -10;
    if((g!=1 && g!=2 && g!=4 && g!=5 && g!=8) || p->k<1 || p->k>MAX_MODELS || p->k%g || parts<1 ||
       p->n%16 || p->d%(16*parts) || ((codec==ANS || codec==ANS1 || codec==ANS2 || codec==ANS4 || codec==ANS8 || codec==ANS8R) && p->d%(256*parts))) return -1;
    int m=0;
    for(int i=0;i<p->k;i++) m=max(m,p->models[i].rows);
    if(m<1 || m>32) return -2;
    if(block && !u) return -7;
    if(p->order&4) {
        bool single=p->tile_n==16 && (parts==1 || parts==4) &&
                    (u==2 || u==4 || (m<=8 && u==8));
        bool panel=(p->tile_n==32 || p->tile_n==64) && p->n%p->tile_n==0 &&
                   parts==1 && m>1 && (u==1 || u==2 || (u==4 && p->tile_n==32));
        if((method!=ANCHOR && method!=HALF_PTR && method!=DIRECT12) ||
           g!=1 || dump || !block || !(single || panel) || p->d%(16*parts*u) ||
           (m>1 && !p->packed_x)) return -14;
        for(int i=0;i<p->k;i++) if(!p->models[i].delta) return -5;
        if(m==1) run_pipeline<1>(*p,method,u,parts,st);
        else if(m<=8) run_pipeline<8>(*p,method,u,parts,st);
        else if(m<=16) run_pipeline<16>(*p,method,u,parts,st);
        else run_pipeline<32>(*p,method,u,parts,st);
        return cudaGetLastError();
    }
    if(p->tile_n!=16) {
        int height=m==1?1:m<=8?8:m<=16?16:32;
        if((p->tile_n!=32 && p->tile_n!=64) || p->n%p->tile_n ||
           (method!=DIRECT12 && method!=HALF_PTR) || g!=1 || dump || !block ||
           (u!=1 && u!=2) || p->d%(16*parts*u) || parts<2 || parts>(m==1?32:16) ||
           parts*height*p->tile_n*4>49152 || (m>1 && !p->packed_x)) return -12;
        for(int i=0;i<p->k;i++) if(!p->models[i].delta) return -5;
        if(m==1) wide<1>(*p,method,u,parts,st);
        else if(m<=8) wide<8>(*p,method,u,parts,st);
        else if(m<=16) wide<16>(*p,method,u,parts,st);
        else wide<32>(*p,method,u,parts,st);
        return cudaGetLastError();
    }
    if(method==DIRECT12) {
        for(int i=0;i<p->k;i++) if(!p->models[i].delta) return -5;
        if(g!=1) return -11;
        if(u) {
            int height=m==1?1:m<=8?8:m<=16?16:32;
            if(dump || !block || (u!=1 && u!=2 && !(m<=8 && u==4)) ||
               p->d%(16*parts*u) || parts<2 || parts>(m==1?32:16) ||
               parts*height*16*4>49152 || (m>1 && !p->packed_x)) return -11;
            if(m==1) direct_block<1>(*p,u,parts,st);
            else if(m<=8) direct_block<8>(*p,u,parts,st);
            else if(m<=16) direct_block<16>(*p,u,parts,st);
            else direct_block<32>(*p,u,parts,st);
            return cudaGetLastError();
        }
    }
    if((method==ANS8R || method==ANCHOR) && block) {
        for(int i=0;i<p->k;i++) if(!p->models[i].delta) return -5;
        if(dump || m>8 || (u!=1 && u!=2 && !(u==4 && g==1)) || g>4 ||
           p->d%(16*parts*u) || parts<2 || parts>(m==1?32:16) ||
           parts*g*(m==1?1:8)*16*4>49152 || (m>1 && !p->packed_x)) return -13;
        if(method==ANCHOR) {
            if(m==1) blocks<ANCHOR,1>(*p,g,u,parts,st);
            else blocks<ANCHOR,8>(*p,g,u,parts,st);
        } else {
            if(m==1) blocks<ANS8R,1>(*p,g,u,parts,st);
            else blocks<ANS8R,8>(*p,g,u,parts,st);
        }
        return cudaGetLastError();
    }
    if(u) {
        if(dump || (u!=1 && u!=2 && u!=4 && u!=8) || p->d%(16*parts*u)) return -4;
        bool deep=method==HALF_PTR && block && m<=8 && (m==1 || p->packed_x)
                  && ((g==1 && u==8) || (g<=2 && u==4));
        if(u==8 && !deep) return -4;
        if(g>4 || !p->models[0].delta) {
            if(method!=HALF_PTR || !block || p->k!=g || u>2 || m>8 ||
               (g==8 && !p->models[0].delta) || (g!=8 && p->models[0].delta) ||
               (m>1 && !p->packed_x) || parts<2 || parts>32 ||
               parts*g*(m==1?1:8)*16*4>49152) return -10;
            for(int i=1;i<p->k;i++) if(!p->models[i].delta) return -5;
            if(m==1) whole<1>(*p,u,parts,st);
            else whole<8>(*p,u,parts,st);
            return cudaGetLastError();
        }
        for(int i=0;i<p->k;i++) if(!p->models[i].delta) return -5;
        if(block) {
            int height=m==1?1:m<=8?8:m<=16?16:32;
            if(parts<2 || parts>(m==1?32:16) || parts*g*height*16*4>49152 ||
               (m>8 && !p->packed_x) || (p->packed_x && ((u>2 && !deep) || method==BYTE))) return -7;
            if(method==ROOT12+HALF_PTR) launch_fixed<ROOT12+HALF_PTR>(*p,g,u,m,parts,st);
            else if(method==PTR) launch_fixed<PTR>(*p,g,u,m,parts,st);
            else if(method==BYTE) launch_fixed<BYTE>(*p,g,u,m,parts,st);
            else if(method==HALF_PTR) launch_fixed<HALF_PTR>(*p,g,u,m,parts,st);
            else return -7;
            return cudaGetLastError();
        }
        if(p->packed_x && method==HALF_PTR) {
            if(u>2) return -8;
            if(m<=8) coalesced<1>(*p,g,u,parts,st);
            else if(m<=16) coalesced<2>(*p,g,u,parts,st);
            else coalesced<4>(*p,g,u,parts,st);
        } else if(m>8) {
            if(method!=PTR || u>2) return -8;
            if(m<=16) large_m<2>(*p,g,u,parts,st);
            else large_m<4>(*p,g,u,parts,st);
        } else if(method==BYTE) fast<BYTE>(*p,g,u,parts,st);
        else if(method==HALF_PTR) fast<HALF_PTR>(*p,g,u,parts,st);
        else if(method==PTR) fast<PTR>(*p,g,u,parts,st);
        else if(method==VEC && u>=2) {
            if(p->packed_x) pack_x<<<dim3((m*(p->d/8)+127)/128,p->k),128,0,st>>>(*p);
            fast<VEC>(*p,g,u,parts,st);
        } else if(u==1) {
            if(method==C4) coded<C4>(*p,g,parts,st);
            else if(method==ANS) coded<ANS>(*p,g,parts,st);
            else if(method==ANS1) coded<ANS1>(*p,g,parts,st);
            else if(method==ANS2) coded<ANS2>(*p,g,parts,st);
            else if(method==ANS8) coded<ANS8>(*p,g,parts,st);
            else if(method==ANS8R) coded<ANS8R>(*p,g,parts,st);
            else if(method==ANS4) coded<ANS4>(*p,g,parts,st);
            else return -6;
        } else return -6;
    } else switch(method) {
        case DIRECT12: launch<DIRECT12,1>(*p,m,parts,dump,st); break;
        case RAW: dispatch<RAW>(*p,g,m,parts,dump,st); break;
        case C4: dispatch<C4>(*p,g,m,parts,dump,st); break;
        case ANS: dispatch<ANS>(*p,g,m,parts,dump,st); break;
        case BYTE: dispatch<BYTE>(*p,g,m,parts,dump,st); break;
        case PTR: dispatch<PTR>(*p,g,m,parts,dump,st); break;
        case ANS1: dispatch<ANS1>(*p,g,m,parts,dump,st); break;
        case VEC: dispatch<VEC>(*p,g,m,parts,dump,st); break;
        case ANS2: dispatch<ANS2>(*p,g,m,parts,dump,st); break;
        case HALF_PTR: dispatch<HALF_PTR>(*p,g,m,parts,dump,st); break;
        case ANS4: dispatch<ANS4>(*p,g,m,parts,dump,st); break;
        case ZIP_ROOT+C4: dispatch<ZIP_ROOT+C4>(*p,g,m,parts,dump,st); break;
        case ZIP_ROOT+HALF_PTR: dispatch<ZIP_ROOT+HALF_PTR>(*p,g,m,parts,dump,st); break;
        case ZIP_ROOT+ANS1: dispatch<ZIP_ROOT+ANS1>(*p,g,m,parts,dump,st); break;
        case ZIP_ROOT+ANS4: dispatch<ZIP_ROOT+ANS4>(*p,g,m,parts,dump,st); break;
        case ROOT12+HALF_PTR: dispatch<ROOT12+HALF_PTR>(*p,g,m,parts,dump,st); break;
        case ANS8: dispatch<ANS8>(*p,g,m,parts,dump,st); break;
        case ANS8R: dispatch<ANS8R>(*p,g,m,parts,dump,st); break;
        case ANCHOR: dispatch<ANCHOR>(*p,g,m,parts,dump,st); break;
        default: return -3;
    }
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
