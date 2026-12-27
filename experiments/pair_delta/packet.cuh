#pragma once
#include "format.hpp"
#include "codec/direct12.cuh"
#include "codec/u8s.cuh"
#include "common/problem.cuh"

namespace gs::joint::pairs {
using namespace pair_delta;
#define PD_INLINE __device__ __forceinline__

// Addresses of the selected variant's streams. No pointers are needed for
// inactive variants. All target streams share exactly one root.
struct Streams {
    const uint2 *codes;
    const B *high;
    const uint4 *common_pairs;
    const U *side;
};

// The root format is chosen once per matrix, independently of the target.
// For mixed14, two MMA fragments use 16 and 12 bits respectively.
enum Base : int { Direct12, Mixed14, BF16 };

template <int F, int Mode = Direct12> struct Packet {
    using Data = Streams;
    static constexpr int packets = 1;
    static constexpr int entries = F == U8S ? 0 : (1 << bits(F));
    static constexpr int table_words(int warps) { return (warps + 1) * entries; }
    uint4 low, other;
    U top;
    uint2 high, code;
    U extra = 0, small = 0;
    uint2 raw{};

    PD_INLINE static U *stage(Streams s, int lane, U *block) {
        if constexpr (F == U8S)
            return nullptr;
        // A naturally aligned table lets LOP3 combine the address base and
        // shifted index. Reserve one extra table for the alignment gap.
        constexpr U mask = entries * 4u - 1;
        block += ((-__cvta_generic_to_shared(block)) & mask) / 4;
        U *tab = block + threadIdx.x / 32 * entries;
#pragma unroll
        for (int i = 0; i < common(F) / 4; i += 32) {
            int k = i + lane;
            if (k < common(F) / 4) {
                U addr = __cvta_generic_to_shared(reinterpret_cast<uint4 *>(tab) + k);
                asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(addr),
                             "l"(s.common_pairs + k)
                             : "memory");
            }
        }
        return tab;
    }

    PD_INLINE static U headers(Streams s, int i, int lane) {
        if constexpr (F == U8S)
            return 0;
        return __ldcs(s.side + (i & ~31) + lane);
    }

    PD_INLINE void load_root(const Problem &p, int i, int lane) {
        if constexpr (Mode == BF16) {
            const auto r = reinterpret_cast<const uint4 *>(p.root) + i * 64 + lane;
            low = __ldcs(r);
            other = __ldcs(r + 32);
        } else {
            const B *r = p.root + i * (Mode == Mixed14 ? 896 : 768);
            low = __ldcs(reinterpret_cast<const uint4 *>(r) + lane);
            high = __ldcs(reinterpret_cast<const uint2 *>(r + 512) + lane);
            if constexpr (Mode == Mixed14)
                top = __ldcs(reinterpret_cast<const U *>(r + 768) + lane);
        }
    }
    PD_INLINE void issue(const Problem &p, Streams s, int i, int lane, U addresses) {
        load_root(p, i, lane);
        if constexpr (F == U8S) {
            code = __ldcs(s.codes + i * 64 + lane);
            raw = __ldcs(s.codes + i * 64 + 32 + lane);
        } else {
            // A complete warp processes one 16x32 packet. The shuffle
            // uses the low five bits of the packet number.
            U offset;
            asm("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;" : "=r"(offset) : "r"(addresses), "r"(i));
            if constexpr (bits(F) == 9)
                extra = __ldcs(s.high + i * 32 + lane);
            code = __ldcs(s.codes + i * 32 + lane);
            const U *end = s.side + int(offset);
            if constexpr (F == Fixed8)
                small = __ldcs(reinterpret_cast<const U *>(s.high) + i * 32 + lane);
            else
                small = __ldg(end + lane - 32);
            if constexpr (raws(F) == 64)
                raw = __ldg(reinterpret_cast<const uint2 *>(end) + lane);
            else
                raw.x = __ldg(end + lane);
        }
    }

    PD_INLINE void populate(U *tab, int lane) const {
        if constexpr (F != U8S) {
            __syncwarp();
            constexpr int n = common(F);
            U a = __byte_perm(small, 0, 0x4140) - 0x00800080;
            U b = __byte_perm(small, 0, 0x4342) - 0x00800080;
            reinterpret_cast<uint2 *>(tab)[n / 2 + lane] = make_uint2(a, b);
            if constexpr (raws(F) == 64)
                reinterpret_cast<uint2 *>(tab)[n / 2 + 32 + lane] = raw;
            else
                tab[n + 64 + lane] = raw.x;
            __syncwarp();
        }
    }

    PD_INLINE static U fetch(U origin, U value) {
        U out;
        // Address = origin | (value & ((entries-1)*4)).
        asm volatile("{.reg .u32 addr; lop3.b32 addr,%1,%2,%3,0xea; ld.shared.u32 %0,[addr];}"
                     : "=r"(out)
                     : "r"(value), "n"((entries - 1) * 4), "r"(origin)
                     : "memory");
        return out;
    }

    template <int J> PD_INLINE Fragment root(const B *pool) const {

        if constexpr (Mode == BF16 || (Mode == Mixed14 && J == 0)) {
            uint4 v = J ? other : low;
            return {{v.x, v.y, v.z, v.w}};
        }
        uint2 l = Mode == Mixed14 ? high : (J ? make_uint2(low.z, low.w) : make_uint2(low.x, low.y));
        U h = Mode == Mixed14 ? top : (J ? high.y : high.x);
        constexpr U bias = 0x01010101u * 55;
        U a = (h & 0x87878787u) + bias, b = (__funnelshift_r(h, h, 4) & 0x87878787u) + bias;
        Fragment result = assemble_r12(l, a, b);
        if (!l.x) {
            if constexpr (Mode == Mixed14)
                asm("ld.global.L1::evict_last.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(result.p[0]), "=r"(result.p[1]), "=r"(result.p[2]), "=r"(result.p[3])
                    : "l"(reinterpret_cast<const uint4 *>(pool) + l.y));
            else
                asm("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(result.p[0]), "=r"(result.p[1]), "=r"(result.p[2]), "=r"(result.p[3])
                    : "l"(reinterpret_cast<const uint4 *>(pool) + l.y));
        }
        return result;
    }
    template <int J> PD_INLINE Fragment apply(const U *tab, const B *pool, Fragment a) const {
        if constexpr (F == U8S) {
            return variant(pool, J ? raw : code, a);
        } else {
            U x = J ? code.y : code.x;
            U addr = __cvta_generic_to_shared(tab);
            if constexpr (bits(F) == 8) {
                a.p[0] += fetch(addr, x);
                a.p[1] += fetch(addr, x >> 8);
                a.p[2] += fetch(addr, x >> 16);
                a.p[3] += fetch(addr, __funnelshift_r(x, x, 24));
            } else {
                a.p[0] += fetch(addr, x >> 3);
                a.p[1] += fetch(addr, x >> 12);
                a.p[2] += fetch(addr, x >> 21);
                a.p[3] += fetch(addr, __funnelshift_r(J ? extra << 24 : extra << 28, x, 26));
            }
            return a;
        }
    }
};
#undef PD_INLINE
} // namespace gs::joint::pairs
