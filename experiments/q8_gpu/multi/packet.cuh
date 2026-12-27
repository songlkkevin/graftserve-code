#pragma once
// Consume the original C stream with a single ABI for 8/9 bit pairs.
// A CTA reserves four 1 KiB pages per variant. Narrow tables occupy the
// upper halves, so bit 7 of the common ID need not be stripped in the loop.
#include "../../qscale/gpu/c_packet.cuh"

namespace gs::joint::multi {
using namespace pairs;
using qscale::StreamsC;

struct Stream : StreamsC {
    int slots, limit;
};

template <int V> struct View {
    Stream stream[V];
};

__device__ __forceinline__ U *align_table(U *storage) {
    return storage + ((-__cvta_generic_to_shared(storage)) & 1023u) / 4;
}

template <int V> __device__ __forceinline__ void stage_tables(const View<V> &s, U *table) {
#pragma unroll
    for (int g = 0; g < V; ++g) {
        const auto &t = s.stream[g];
        for (int at = threadIdx.x; at < t.slots; at += blockDim.x) {
            int slot = t.slots == 256 ? at : at + 32 * (1 + at / 32);
            U dst = __cvta_generic_to_shared(reinterpret_cast<uint4 *>(table) + 256 * g + slot);
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(dst), "l"(t.lut + at)
                         : "memory");
        }
    }
}

// The two contexts of a BF16 pair are bits 9 and 25. Compact four pairs
// to nibble order 0,2,1,3. This part is shared by *all* variants.
__device__ __forceinline__ U context(Fragment f) {
    U x = __byte_perm(f.p[0], f.p[1], 0x7531), y = __byte_perm(f.p[2], f.p[3], 0x7531);
    U first = __byte_perm(x, y, 0x6420);
    U second = __byte_perm(x, y, 0x7531);
    U bytes = ((first >> 1) & 0x01010101u) | (second & 0x02020202u);
    return (bytes | (bytes >> 12)) & 0x3333u;
}

struct Root {
    Fragment a, b;
    __device__ __forceinline__ void issue(const Problem &p, int i, int lane) {
        auto ptr = reinterpret_cast<const uint4 *>(p.root) + i * 64 + lane;
        auto x = __ldcs(ptr), y = __ldcs(ptr + 32);
        a = {{x.x, x.y, x.z, x.w}};
        b = {{y.x, y.y, y.z, y.w}};
    }
};

struct Delta {
    uint2 ids;
    U extra, flags, lo, hi, literal;

    __device__ __forceinline__ void issue(const Stream &s, int i, int lane, U directory) {
        auto ptr = s.ids + i * 64 + lane;
        ids = make_uint2(__ldcs(ptr), __ldcs(ptr + 32));
        extra = s.slots == 256 ? __ldg(s.high + i * 32 + lane) : 0;
        asm("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;" : "=r"(flags) : "r"(directory), "r"(i));
        auto pivot = s.stream + ((flags & 0x3fffffffu) + U(lane));
        lo = __ldg(pivot - 32);
        hi = __ldg(pivot - 64);
        literal = __ldg(pivot);
    }

    // Each warp reuses its 256-word private page for successive variants.
    // Both synchronizations are required even when a rare packet is dense.
    __device__ __forceinline__ void populate(const Stream &s, U *dst, int lane) const {
        using Pair = qscale::CPacket<128, 64, BF16>;
        __syncwarp();
        auto pivot = s.stream + ((flags & 0x3fffffffu) + U(lane));
        if (flags & 0x80000000u) {
            dst[lane] = literal;
#pragma unroll
            for (int k = 32; k < 256; k += 32)
                dst[k + lane] = __ldg(pivot + k);
        } else {
            int count = s.slots == 128 ? 96 : 128;
            auto end = reinterpret_cast<uint2 *>(dst + count);
            if (s.slots == 256 || lane >= 16)
                end[lane - 64] = Pair::unpack2(hi);
            end[lane - 32] = Pair::unpack2(lo);
            dst[count + lane] = literal;
            if (flags & 0x40000000u) {
#pragma unroll
                for (int k = 32; k < 128; k += 32)
                    dst[128 + k + lane] = __ldg(pivot + k);
            }
        }
        __syncwarp();
    }

    template <int J>
    __device__ __forceinline__ Fragment apply(Fragment f, U ctx, U common, U priv,
                                              bool wide) const {
        U id = J ? ids.y : ids.x;
        U selector;
        if (wide) {
            const U x = ~threadIdx.x;
            U m = ((x & 1) << 2) | ((x & 4) << 4) | ((x & 2) << 9) | ((x & 8) << 11);
            selector = __shfl_sync(0xffffffff, m, extra >> (J * 4), 16);
        } else {
            selector = ((~id & 0x80808080u) * 0x1001u) >> 17;
            if (flags & 0x80000000u)
                selector = 0x4444u;
        }
        U seg;
        asm("prmt.b32 %0,%1,%2,%3;" : "=r"(seg) : "r"(common), "r"(priv), "r"(ctx | selector));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int slot = (k & 1) * 2 + (k >> 1);
            U idx;
            // Sign extension of the first segment is zero since the tables
            // are at the beginning of dynamic shared memory (below 128 KiB).
            asm("prmt.b32 %0,%1,%2,%3;"
                : "=r"(idx)
                : "r"(seg), "r"(id), "r"(0x8804 + slot * 16 + k));
            f.p[k] += *reinterpret_cast<const U *>(__cvta_shared_to_generic(idx * 4));
        }
        return f;
    }
};

template <int V> struct PacketC {
    Root root;
    Delta delta[V];

    __device__ __forceinline__ void issue(const Problem &p, const View<V> &s, int i, int lane,
                                          const U (&hdr)[V]) {
        root.issue(p, i, lane);
#pragma unroll
        for (int g = 0; g < V; ++g)
            delta[g].issue(s.stream[g], i, lane, hdr[g]);
    }

    template <int H, int Pitch>
    __device__ static __forceinline__ uint4 x(const U *stash, int g, int pair, int lane) {
        U a =
            __cvta_generic_to_shared(stash + (g * H + lane % H) * Pitch + pair * 16 + lane / 8 * 4);
        uint4 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(a));
        return v;
    }

    template <int Base, int H, int Pitch>
    __device__ __forceinline__ void consume(const Problem &p, const View<V> &s, const U *stash,
                                            int pair, U *tab, int lane, Acc (&acc)[V + Base],
                                            const U (&)[V], int, U) const {
        auto dst = tab + 1024 * V + (threadIdx.x / 32) * 256;
        U origin = __cvta_generic_to_shared(tab) >> 10;
        U priv = (origin + 4 * V + threadIdx.x / 32) * 0x01010101u;
        const U ca = context(root.a), cb = context(root.b);
        if constexpr (Base) {
            const auto act = x<H, Pitch>(stash, 0, pair, lane);
            acc[0].mma(root.a, act.x, act.y);
            acc[0].mma(root.b, act.z, act.w);
        }
#pragma unroll
        for (int g = 0; g < V; ++g) {
            const auto &s0 = s.stream[g];
            U common = (origin + 4 * g) * 0x01010101u + 0x03020100u;
            const auto act = x<H, Pitch>(stash, g + Base, pair, lane);
            delta[g].populate(s0, dst, lane);
            auto a = delta[g].template apply<0>(root.a, ca, common, priv, s0.slots == 256);
            auto b = delta[g].template apply<1>(root.b, cb, common, priv, s0.slots == 256);
            acc[g + Base].mma(a, act.x, act.y);
            acc[g + Base].mma(b, act.z, act.w);
        }
    }
};
} // namespace gs::joint::multi
