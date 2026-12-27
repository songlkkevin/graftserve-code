#pragma once
// Narrow streams precede wide streams in the argument list. This changes
// neither byte order nor the public ordering of inputs and outputs.
#include "packet.cuh"
#include <type_traits>

namespace gs::joint::multi {

// A nonnegative policy encodes the number of narrow streams. The extra
// bit indicates that wide packets may have more than 32 literal entries.
// Fold all selected directories into a single mask for the next 32 packets.
constexpr int extended = 8;
template <int Policy, int V> __device__ __forceinline__ U repair_mask(const U (&hdr)[V]) {
    if constexpr (Policy >= extended) {
        U flags = 0;
#pragma unroll
        for (int g = Policy - extended; g < V; ++g)
            flags |= hdr[g];
        return __ballot_sync(0xffffffff, flags & 0xc0000000u);
    }
    return 0;
}

// One private page per selected stream and warp. A single pair of warp
// barriers now protects all the private lookups for the packet.
template <int V, int Policy> struct Bounded : PacketC<V> {
    static constexpr int Eight = Policy & (extended - 1);
    static_assert(0 <= Eight && Eight <= V);
    using PacketC<V>::root;
    using PacketC<V>::delta;

    __device__ __forceinline__ void issue(const Problem &p, const View<V> &s, int i, int lane,
                                          const U (&hdr)[V]) {
        root.issue(p, i, lane);
#pragma unroll
        for (int g = 0; g < V; ++g) {
            const auto &t = s.stream[g];
            auto &d = delta[g];
            d.flags = 0;
            const auto ptr = t.ids + i * 64 + lane;
            d.ids = make_uint2(__ldcs(ptr), __ldcs(ptr + 32));
            d.extra = g >= Eight ? __ldg(t.high + i * 32 + lane) : 0;
            U offset;
            asm("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;" : "=r"(offset) : "r"(hdr[g]), "r"(i));
            if constexpr (Policy >= extended)
                offset &= 0x3fffffffu;
            const auto pivot = t.stream + (offset + U(lane));
            d.lo = __ldg(pivot - 32);
            d.literal = __ldg(pivot);
            if (t.limit > 64) {
                if (g >= Eight && t.limit == 128)
                    d.hi = __ldg(pivot - 64);
                else
                    d.hi = __ldg(reinterpret_cast<const W *>(t.stream + offset) - 96 + lane);
            }
        }
    }
    __device__ __forceinline__ void populate(const View<V> &s, U *tab, int lane, const U (&hdr)[V],
                                             int i, U repairs) const {
        using Pair = qscale::CPacket<128, 64, BF16>;
        auto first = tab + 1024 * V + (threadIdx.x / 32) * 256 * V;
        __syncwarp();
#pragma unroll
        for (int g = 0; g < V; ++g) {
            const auto &d = delta[g];
            const auto &t = s.stream[g];
            U *end = first + g * 256 + (g >= Eight ? 128 : 96);
            if (t.limit > 64) {
                if (g >= Eight && t.limit == 128)
                    reinterpret_cast<uint2 *>(end - 128)[lane] = Pair::unpack2(d.hi);
                else
                    end[lane - 96] = Pair::expand(d.hi, 0x4140);
            }
            reinterpret_cast<uint2 *>(end - 64)[lane] = Pair::unpack2(d.lo);
            end[lane] = d.literal;
        }
        __syncwarp();
        // Do not retain one pivot and flag per variant through the hot loop.
        // Only the exceptional iterations recover the directory word. The
        // preceding barrier orders overwrites of provisional narrow entries.
        if constexpr (Policy >= extended) {
            if (__funnelshift_r(repairs, repairs, i) & 1u) {
#pragma unroll
                for (int g = Eight; g < V; ++g) {
                    U mark;
                    asm("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;"
                        : "=r"(mark)
                        : "r"(hdr[g]), "r"(i));
                    if (!(mark & 0xc0000000u))
                        continue;
                    auto dst = first + 256 * g;
                    auto src = s.stream[g].stream + ((mark & 0x3fffffffu) + U(lane));
                    if (mark & 0x80000000u) {
                        // Dense 9-bit packets have zero high selectors, so
                        // all 256 IDs address the private page directly.
#pragma unroll
                        for (int q = 0; q < 256; q += 32)
                            dst[q + lane] = __ldg(src + q);
                    } else {
#pragma unroll
                        for (int q = 32; q < 128; q += 32)
                            dst[128 + q + lane] = __ldg(src + q);
                    }
                }
                __syncwarp();
            }
        }
    }
    template <int Base, int H, int Pitch>
    __device__ __forceinline__ void consume(const Problem &, const View<V> &s, const U *stash,
                                            int pair, U *tab, int lane, Acc (&acc)[V + Base],
                                            const U (&hdr)[V], int i, U repairs) const {
        U origin = __cvta_generic_to_shared(tab) >> 10;
        U page = origin + 4 * V + (threadIdx.x / 32) * V;
        U ca = context(root.a), cb = context(root.b);
        populate(s, tab, lane, hdr, i, repairs);
        if constexpr (Base) {
            const auto act = PacketC<V>::template x<H, Pitch>(stash, 0, pair, lane);
            acc[0].mma(root.a, act.x, act.y);
            acc[0].mma(root.b, act.z, act.w);
        }
#pragma unroll
        for (int g = 0; g < V; ++g) {
            U common = (origin + 4 * g) * 0x01010101u + 0x03020100u;
            U priv = (page + g) * 0x01010101u;
            const auto act = PacketC<V>::template x<H, Pitch>(stash, g + Base, pair, lane);
            auto a = delta[g].template apply<0>(root.a, ca, common, priv, g >= Eight);
            auto b = delta[g].template apply<1>(root.b, cb, common, priv, g >= Eight);
            acc[g + Base].mma(a, act.x, act.y);
            acc[g + Base].mma(b, act.z, act.w);
        }
    }
};

template <int V, int Eight>
using Tile = std::conditional_t<(Eight < 0), PacketC<V>, Bounded<V, Eight>>;

} // namespace gs::joint::multi
