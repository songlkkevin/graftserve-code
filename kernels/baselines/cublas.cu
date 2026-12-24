// One cuBLAS BF16 projection per active model.
#include "common/problem.cuh"
#include <cublas_v2.h>

using namespace gs;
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
