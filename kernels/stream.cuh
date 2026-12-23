#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Only trusted, offline-verified streams are passed to the device.
namespace gs {
using U = uint32_t;
using B = uint8_t;
using W = uint16_t;

struct Fragment {
    U p[4];
    __device__ __forceinline__ static Fragment load(const void* addr) {
        uint4 a=*static_cast<const uint4*>(addr);
        return {{a.x,a.y,a.z,a.w}};
    }
};

__device__ __forceinline__ Fragment expand_r12(const B* base,uint2 low,U h) {
    U a=(h&0x87878787u)|0x38383838u;
    U b=(__funnelshift_r(h,h,4)&0x87878787u)|0x38383838u;
    Fragment f={{__byte_perm(low.x,a,0x5140),__byte_perm(low.x,a,0x7362),
                 __byte_perm(low.y,b,0x5140),__byte_perm(low.y,b,0x7362)}};
    if(!low.x) f=Fragment::load(base+16*low.y);
    return f;
}
__device__ __forceinline__ Fragment r12_tile(const B* base,int tile,int lane,int n) {
    const int i=tile*32+lane;
    return expand_r12(base,reinterpret_cast<const uint2*>(base)[i],reinterpret_cast<const U*>(base+n)[i]);
}

// Two independent 16-bit words can use a single u32 add. For a normal
// lane both halfword results are in [0,65535], so the net cross carry
// (including the borrow from subtracting the two biases) is exactly zero.
__device__ __forceinline__ Fragment add_bytes(Fragment r, uint2 d) {
    constexpr U bias=0x00800080;
    return {{r.p[0]+__byte_perm(d.x,0,0x4140)-bias,
             r.p[1]+__byte_perm(d.x,0,0x4342)-bias,
             r.p[2]+__byte_perm(d.y,0,0x4140)-bias,
             r.p[3]+__byte_perm(d.y,0,0x4342)-bias}};
}
} // namespace gs
