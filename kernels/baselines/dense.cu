// Same-order dense MMA and split reduction for the two reference paths.
#include "reference.cuh"

namespace gs {
__global__ void reduce(Problem p,int parts) {
    int id=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    const Item& item=p.models[id];
    if(i>=item.rows*p.n) return;
    float v=0;
    for(int j=0;j<parts;j++) v+=p.partial[(j*p.rows+item.offset)*p.n+i];
    put(item.y,i,v);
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
    if (prefetch && (!direct || dump || parts!=4 || p->d%(m<=8?512:256) ||
                     (m>1 && !p->packed_x))) return -3;
    if (parts>1 && !dump && !prefetch && !p->partial) return -4;
    if (direct) launch_direct12(*p,m,parts,dump,prefetch,st);
    else launch<false>(*p,m,parts,dump,st);
    if (parts>1 && !dump && !prefetch)
        reduce<<<dim3((m*p->n+255)/256,p->k),256,0,st>>>(*p,parts);
    return cudaGetLastError();
}
