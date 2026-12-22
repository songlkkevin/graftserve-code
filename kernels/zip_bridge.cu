// ABI shim for xxyux/ZipServ, compiled by make zipserv or zip-cpu. No upstream
// kernel code is vendored here. See zipserv_build.py for the pinned revision.
#include <algorithm>
#include <cstring>
#include <numeric>
#ifdef GS_ZIP_HOST_ONLY
#include "zip_api_cpu.hpp"
using BF=uint16_t;
#else
#include "zip_api_121.cu"
using BF=__nv_bfloat16;
#endif
#include "zip_exponents.hpp"

struct Zipped {
    uint8_t* sign;
    BF* full;
    uint64_t *bits[3];
    int *medium, *global;
    int max_sign,max_full,start,n,d;
};

extern "C" int zip_pack(BF* w,int n,int d,Zipped *z) {
    if(n<=0 || d<=0 || n%64 || d%64 || size_t(n)*d>(1u<<29)) return -1;
    *z={};
    z->n=n;
    z->d=d;
    // The common case needs a histogram only. Let the pinned benchmark
    // choose its own contiguous interval if this fast path is inapplicable.
    int counts[256]={}, order[256];
    for(int i=0;i<n*d;i++) {
        uint16_t bits;
        std::memcpy(&bits,w+i,2);
        counts[(bits>>7)&255]++;
    }
    std::iota(order,order+256,0);
    std::sort(order,order+256,[&](int a,int b){return counts[a]>counts[b];});
    std::sort(order,order+7);
    if(order[6]-order[0]!=6 || !order[0] || !counts[order[0]])
        analyzeExponentDistribution_BF16(w,n,d,order,7);
    if(order[0]<1 || order[6]>255) return -2;
    for(int i=1;i<7;i++) if(order[i]!=order[0]+i) return -2;
    z->start=order[0]-1;
    int* unused=nullptr;
    int result=InitBF16MatrixTripleBitmap(w,n,d,8,16,64,8,64,64,order,
        &z->sign,&z->full,&z->bits[0],&z->bits[1],&z->bits[2],
        &unused,&z->medium,&z->global,z->max_sign,z->max_full);
    free(unused);
    return result==n*d/4096 ? 0 : -3;
}
extern "C" void zip_free(Zipped *z) {
    free(z->sign);
    free(z->full);
    for(auto p:z->bits) free(p);
    free(z->medium);
    free(z->global);
    *z={};
}

#ifndef GS_ZIP_HOST_ONLY
extern "C" int zip_run(const Zipped *z,cudaStream_t stream,const BF *x,BF *y,
                       int m,BF *scratch,int split) {
    if(!x) return BF16TripleBitmap_Decompress_API(stream,z->sign,z->full,
        z->bits[0],z->bits[1],z->bits[2],z->medium,z->global,z->max_sign,
        z->max_full,z->start,y,z->n,z->d);
    return BF16TripleBitmap_MM_API(stream,z->sign,z->full,
        z->bits[0],z->bits[1],z->bits[2],z->medium,z->global,z->max_sign,
        z->max_full,z->start,x,y,z->n,m,z->d,scratch,split);
}
#endif
