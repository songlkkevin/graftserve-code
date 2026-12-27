#pragma once
#include "packet.cuh"
// Group C regular streams precede N U8S descriptors. Their payload offsets
// follow pair_delta::Codec, relative to byte 128 in each individual slot.
namespace gs::joint::multi {
enum { PredLoad = 4096, HintU = 8192 };

template <int C, int N, bool Zip = false, int Base = 1> struct U8Batch {
    uint2 tag[N][2];

    __device__ static __forceinline__ const B *pool(const Problem &p, int g) {
        return p.models[Base + C + g].delta + pair_delta::start_size;
    }
    __device__ __forceinline__ void issue(const Problem &p, int i, int lane) {
#pragma unroll
        for (int g = 0; g < N; ++g) {
            if constexpr (Zip) {
                const auto src = reinterpret_cast<const uint4 *>(pool(p, g)) + i * 32 + lane;
                auto v = __ldcs(src);
                tag[g][0] = make_uint2(v.x, v.y);
                tag[g][1] = make_uint2(v.z, v.w);
            } else {
                auto src = reinterpret_cast<const uint2 *>(pool(p, g)) + i * 64 + lane;
                tag[g][0] = __ldcs(src);
                tag[g][1] = __ldcs(src + 32);
            }
        }
    }
    __device__ __forceinline__ void hint(const Problem &p) const {
#pragma unroll
        for (int g = 0; g < N; ++g)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    U t = k ? tag[g][j].y : tag[g][j].x;
                    asm volatile("{.reg .pred ok; .reg .b64 addr;"
                                 "setp.lt.u32 ok,%0,0x10000000; "
                                 "mad.wide.u32 addr,%0,8,%1; "
                                 "@ok prefetch.global.L2 [addr];}"
                                 :
                                 : "r"(t), "l"(pool(p, g)));
                }
    }
    __device__ static __forceinline__ void patch(const B *ptr, U t, U &a, U &b) {
        // Keep false-predicate outputs equal to the pairwise signed sums.
        asm("{.reg .pred ok; .reg .b64 addr;"
            "setp.lt.u32 ok,%2,0x10000000; "
            "mad.wide.u32 addr,%2,8,%3; "
            "@ok ld.global.v2.b32 {%0,%1},[addr];}"
            : "+r"(a), "+r"(b)
            : "r"(t), "l"(ptr));
    }
    template <int Flags>
    __device__ static __forceinline__ Fragment expand(const B *ptr, uint2 v, Fragment a) {
        if constexpr (Flags & PredLoad) {
            Fragment f = add_bytes(a, v);
            patch(ptr, v.x, f.p[0], f.p[1]);
            patch(ptr, v.y, f.p[2], f.p[3]);
            return f;
        } else
            return gs::joint::variant(ptr, v, a);
    }
    template <int Flags>
    __device__ __forceinline__ Fragment apply(const Problem &p, int g, int j, Fragment a) const {
        return expand<Flags>(pool(p, g), tag[g][j], a);
    }
};

template <int C, int N, bool IncludeRoot = false, bool Zip = false, int Base = 1>
__global__ void restore_u8(Problem p) {
    int i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    Root root;
    root.issue(p, i, lane);
    U8Batch<C, N, Zip, Base> u;
    u.issue(p, i, lane);
    int row = i / (p.d / 32) * 16, col = i % (p.d / 32) * 32;
    if constexpr (IncludeRoot) {
        U *out = reinterpret_cast<U *>(p.models[0].y);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[pair_index(row, col, p.d, lane, k) / 2] = root.a.p[k];
            out[pair_index(row, col + 16, p.d, lane, k) / 2] = root.b.p[k];
        }
    }
#pragma unroll
    for (int g = 0; g < N; ++g) {
        U *out = reinterpret_cast<U *>(p.models[Base + C + g].y);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto f = u.template apply<0>(p, g, j, j ? root.b : root.a);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                out[pair_index(row, col + j * 16, p.d, lane, k) / 2] = f.p[k];
        }
    }
}

} // namespace gs::joint::multi
