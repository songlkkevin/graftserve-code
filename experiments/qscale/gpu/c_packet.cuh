#pragma once
#include "joint.cuh"

namespace gs::joint::qscale {
using namespace pairs;

struct StreamsC {
    const U *ids;
    const U *directory;
    const uint4 *lut;
    const B *high;
    const U *stream;
};

// C's 8- and 9-bit tables. Limit=0 admits extended and dense packets.
// Otherwise the upper bound comes from the encoder, for the whole matrix.
template <int S, int Limit, int RootMode = BF16>
struct CPacket : Packet<pair_delta::U8S, RootMode> {
    using Data = StreamsC;
    static constexpr int slots = S;
    static constexpr int ns = S == 128 ? 96 : 128;
    static constexpr bool full = Limit == 0;
    static constexpr bool rotate = !full && S == 128;
    static constexpr int stride = full ? 256 : S;
    static_assert(S == 128 || S == 256);
    static_assert(full || Limit == 64 || Limit == 96 || (S == 256 && Limit == 128));
    static constexpr int table_words(int warps) { return 4 * S + warps * stride + 1024; }

    const U *pivot;
    U flags, lo, hi, literal;

    __device__ __forceinline__ static U *stage(Data s, int, U *block) {
        block += ((-__cvta_generic_to_shared(block)) & 4095u) / 4;
        for (int k = threadIdx.x; k < S; k += blockDim.x) {
            int slot = rotate ? k ^ ((k / 32) * 2) : k;
            U addr = __cvta_generic_to_shared(reinterpret_cast<uint4 *>(block) + slot);
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::
                         "r"(addr), "l"(s.lut + k) : "memory");
        }
        return block;
    }
    __device__ __forceinline__ static U headers(Data s, int i, int lane) {
        return __ldcs(s.directory + (i & ~31) + lane);
    }
    __device__ __forceinline__ void issue(const Problem &p, Data s, int i, int lane, U hdr) {
        this->load_root(p, i, lane);
        const U *id = s.ids + i * 64 + lane;
        this->code = make_uint2(__ldcs(id), __ldcs(id + 32));
        if constexpr (S == 256)
            this->extra = __ldg(s.high + i * 32 + lane);
        asm("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;" : "=r"(flags) : "r"(hdr), "r"(i));
        const U *end = s.stream + (full ? flags & 0x3fffffffu : flags);
        pivot = end + lane;
        lo = __ldg(pivot - 32);
        if constexpr (full || Limit == 128)
            hi = __ldg(pivot - 64);
        else if constexpr (Limit == 96)
            hi = __ldg(reinterpret_cast<const unsigned short *>(end) - 96 + lane);
        literal = __ldg(pivot);
    }
    __device__ __forceinline__ static U expand(U v, U perm) {
        return __byte_perm(v, 0, perm) - 0x00800080u;
    }
    __device__ __forceinline__ static uint2 unpack2(U v) {
        return make_uint2(expand(v, 0x4140), expand(v, 0x4342));
    }
    __device__ __forceinline__ void populate(U *tab, int lane) const {
        U *dst = tab + 4 * S + threadIdx.x / 32 * stride;
        __syncwarp();
        if (full && (flags & 0x80000000u)) {
            dst[lane] = literal;
#pragma unroll
            for (int i = 32; i < 256; i += 32)
                dst[i + lane] = __ldg(pivot + i);
        } else {
            if constexpr (full && S == 128) {
                if (lane >= 16)
                    reinterpret_cast<uint2 *>(dst)[lane - 16] = unpack2(hi);
            } else if constexpr (full || Limit == 128) {
                reinterpret_cast<uint2 *>(dst)[lane] = unpack2(hi);
            } else if constexpr (Limit == 96) {
                dst[ns - 96 + lane] = expand(hi, 0x4140);
            }
            reinterpret_cast<uint2 *>(dst + ns - 64)[lane] = unpack2(lo);
            dst[ns + lane] = literal;
            if constexpr (full && S == 256) {
                if (flags & 0x40000000u) {
#pragma unroll
                    for (int i = 32; i < 128; i += 32)
                        dst[ns + i + lane] = __ldg(pivot + i);
                }
            }
        }
        __syncwarp();
    }

    template <int J>
    __device__ __forceinline__ Fragment apply(const U *tab, const B *, Fragment f) const {
        U origin = __cvta_generic_to_shared(tab);
        U priv = origin + 16 * S + (threadIdx.x / 32) * (4 * stride);
        constexpr int shift = S == 128 ? 15 : 14;
        U base = origin << shift;
        U ids = J ? this->code.y : this->code.x;
        U masks = S == 128 ? ids : this->extra;
        if constexpr (full && S == 128) {
            bool dense = flags & 0x80000000u;
            masks = dense ? 0 : ids;
            ids = dense ? ids : (ids & 0x7f7f7f7fu);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            U a = f.p[k], common, shifted = k ? ids >> (8 * k - 2) : ids << 2;
            bool fixed = (masks >> (S == 256 ? J * 4 + k : 8 * k + 7)) & 1;
            if constexpr (rotate)
                common = origin | (((a & 0x02000200u) * (0x8001u * 17u)) >> 19);
            else
                common = ((a & 0x02000200u) * 0x8001u + base) >> shift;
            U dest = fixed ? common : priv, delta;
            if constexpr (rotate)
                asm volatile("{.reg .u32 addr; lop3.b32 addr,%1,0x1fc,%2,0x6a; ld.shared.u32 %0,[addr];}"
                             : "=r"(delta) : "r"(shifted), "r"(dest) : "memory");
            else
                asm volatile("{.reg .u32 addr; lop3.b32 addr,%1,0x3fc,%2,0xea; ld.shared.u32 %0,[addr];}"
                             : "=r"(delta) : "r"(shifted), "r"(dest) : "memory");
            f.p[k] = a + delta;
        }
        return f;
    }
};
} // namespace gs::joint::qscale
