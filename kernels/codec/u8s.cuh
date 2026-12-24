#pragma once
#include "common/stream.cuh"

namespace gs {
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

namespace joint {
constexpr U escape = 1u << 28;

// Replace the computed ULP sum only when the tag refers to a literal.
// A literal index is always nonnegative and < 2^28. Signed widening and
// addition fold into IMAD.WIDE on sm_90. The hint does not widen the load.
__device__ __forceinline__ void literal(const B* pool, U tag, U& x, U& y) {
    if (tag < escape) {
        unsigned long long addr;
        asm("{.reg .b64 tmp; mul.wide.s32 tmp,%1,8; add.u64 %0,tmp,%2;}"
            : "=l"(addr) : "r"(tag), "l"(pool));
        asm("ld.global.L2::256B.v2.b32 {%0,%1}, [%2];"
            : "=r"(x), "=r"(y) : "l"(addr));
    }
}

__device__ __forceinline__ Fragment variant(const B* pool, uint2 tag, Fragment a) {
    Fragment f = add_bytes(a,tag);
    literal(pool,tag.x,f.p[0],f.p[1]);
    literal(pool,tag.y,f.p[2],f.p[3]);
    return f;
}
} // namespace joint
} // namespace gs
