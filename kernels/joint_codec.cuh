#pragma once
// Shared packet format, included inside namespace gs::joint.
constexpr int D = 4096;
constexpr int pairs = D / 32;
constexpr int bytes = 2816;  // 512 low + 256 high + 4 * 512 tags
constexpr U escape = 1u << 28;

__device__ __forceinline__ U upper(U h) {
    U x;
    asm("lop3.b32 %0,%1,%2,0x87878787,0xf8;" : "=r"(x) : "r"(0x38383838u), "r"(h));
    return x;
}

__device__ __forceinline__ Fragment base(const B* pool, uint2 low, U h) {
    U a = upper(h), b = upper(__funnelshift_r(h,h,4));
    Fragment f = {{__byte_perm(low.x,a,0x5140), __byte_perm(low.x,a,0x7362),
                   __byte_perm(low.y,b,0x5140), __byte_perm(low.y,b,0x7362)}};
    if (!low.x) {
        asm("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(f.p[0]),"=r"(f.p[1]),"=r"(f.p[2]),"=r"(f.p[3])
            : "l"(reinterpret_cast<const uint4*>(pool)+low.y));
    }
    return f;
}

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

// Only store the distinct activation lanes. Missing rows are never read.
template<int H>
__global__ void inputs(Problem p) {
    int pair = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    const Item& item = p.models[blockIdx.y];
    if (lane>=4*H) return;
    int row = lane/4<item.rows ? lane/4 : 0;
    auto x = reinterpret_cast<const U*>(item.x) + row*(p.d/2) + pair*16 + lane%4;
    p.packed_x[(pair*p.k+blockIdx.y)*4*H+lane] = make_uint4(x[0],x[4],x[8],x[12]);
}
