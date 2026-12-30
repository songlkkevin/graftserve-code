#pragma once
#include "common/stream.cuh"

namespace gs {
__device__ __forceinline__ Fragment assemble_r12(uint2 low, U a, U b) {
    return {{__byte_perm(low.x,a,0x5140), __byte_perm(low.x,a,0x7362),
             __byte_perm(low.y,b,0x5140), __byte_perm(low.y,b,0x7362)}};
}

// Independent matrices use a contiguous low array followed by a high array.
__device__ __forceinline__ Fragment expand_r12(const B* base,uint2 low,U h) {
    U a=(h&0x87878787u)|0x38383838u;
    U b=(__funnelshift_r(h,h,4)&0x87878787u)|0x38383838u;
    Fragment f=assemble_r12(low,a,b);
    if(!low.x) f=Fragment::load(base+16*low.y);
    return f;
}
__device__ __forceinline__ Fragment r12_tile(const B* base,int tile,int lane,int n) {
    const int i=tile*32+lane;
    return expand_r12(base,reinterpret_cast<const uint2*>(base)[i],reinterpret_cast<const U*>(base+n)[i]);
}

} // namespace gs
