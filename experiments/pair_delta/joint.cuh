#pragma once
// Lossless base + one selected variant. Keep both products in registers.
#include "packet.cuh"
#include "common/stripe.cuh"
#include "decode/inputs.cuh"

namespace gs::joint::pairs {
template <int G, int H, int S, int First, int Groups = 1>
__device__ __forceinline__ void valid_store(const Problem &p, int stripe, Acc (&acc)[G]) {
    extern __shared__ float reduction[];
    // Multiple output stripes reuse one block of activations. Give each
    // stripe independent storage and independent ranks within its reduction.
    constexpr int stride = G * H * 16;
    const int group = Groups == 1 ? 0 : threadIdx.x / (S * 32);
    float *sums = reduction + group * S * stride;
    const int tid = threadIdx.x - group * S * 32, w = tid / 32, lane = tid % 32;
#pragma unroll
    for (int g = 0; g < G; g++) {
        float *slab = sums + stride * w + g * H * 16;
        if constexpr (H == 1) {
            if (lane % 4 == 0) {
                slab[lane / 4] = acc[g].v[0];
                slab[lane / 4 + 8] = acc[g].v[2];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (lane % 4 < H / 2)
                    slab[swizzle((lane % 4 * 2 + j % 2) * 16 + lane / 4 + j / 2 * 8)] = acc[g].v[j];
            }
        }
    }
    __syncthreads();
// S is constant, so reduction is in the same rank order as the
// dense FP32 reference. Extra activation rows never reach Y.
#pragma unroll
    for (int i = tid; i < stride; i += S * 32) {
        const int g = i / (16 * H), token = i / 16 % H;
        const Item &item = p.models[First + g];
        if (H > 1 && token >= item.rows)
            continue;
        // With fewer than 8 rows, the group ID can affect swizzle().
        const int src = H == 1 ? i : (H == 8 ? swizzle(i) : g * 16 * H + swizzle(i % (16 * H)));
        float v = 0;
#pragma unroll
        for (int s = 0; s < S; s++)
            v += sums[s * stride + src];
        if (stripe * 16 < p.n)
            put(item.y, token * p.n + stripe * 16 + i % 16, v);
    }
}

enum Pipeline { TwoAhead, Alternate, Four, Rolling };
enum Input { Shared, Packed, Parts };

__device__ __forceinline__ void wait_for_input() {
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
}

template <int F, int Mode, int H, int Width, int Split, int Stripes, Pipeline P, int Reg, Input M,
          class T = Packet<F, Mode>>
struct Shape {
    using Data = typename T::Data;
    static constexpr bool dual = T::packets == 2;
    static constexpr int cols = 32 * T::packets;
    static constexpr int warps = M == Parts ? Stripes : Split * Stripes,
                         pitch = Width / (M == Parts ? 2 * Split : 2) + 4, step = Width / cols / Split;
    static constexpr int span = dual       ? (step < 16 ? step : 16)
                                : F == U8S ? step
                                           : (step % 32 == 0   ? 32
                                              : step % 16 == 0 ? 16
                                                               : 8);
    static constexpr int tables = T::table_words(warps);
    static constexpr int activations = M != Packed ? 2 * H * pitch : 0;
    static constexpr int sums = Split == 1 || M == Parts ? 0 : warps * 2 * H * 16;
    static constexpr int total = tables + activations;
    static constexpr int bytes = (total > sums ? total : sums) * 4;
    static_assert(Width % (cols * Split) == 0 && step % span == 0 && span % 4 == 0);
    // H20 allocates registers in groups of four warps, rounded to a
    // multiple of eight per thread. In particular 23 warps cannot use 88.
    static_assert(((warps + 3) / 4) * ((Reg + 7) / 8) <= 64);
    static_assert(warps <= 32 && bytes <= 227 * 1024);

    template <int Half = 0>
    __device__ static __forceinline__ void consume(const T &pkt, const Problem &p, U *tab,
                                                   const U *stash, int pair, int lane, Acc (&acc)[2],
                                                   Data s = {}, const uint2 *table = nullptr) {
        // In the mixed base's long gate/up loop, overlap the loads of X
        // and both fragments with the final stages of the table update.
        constexpr bool late = Mode == Mixed14 && Split == 1;
        if constexpr (!dual && !late)
            pkt.populate(tab, lane);
        uint4 x[2];
#pragma unroll
        for (int g = 0; g < 2; g++) {
            if constexpr (M != Packed) {
                const U *r = stash + (g * H + lane % H) * pitch;
                U addr = __cvta_generic_to_shared(r + pair * 16 + lane / 8 * 4);
                uint4 v;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                             : "r"(addr));
                x[g] = v;
            } else
                x[g] = p.packed_x[(pair * 2 + g) * 4 * H + lane % (4 * H)];
        }
        const B *pool = p.root + 16 * lane;
        if constexpr (dual) {
            auto a = pkt.root[Half].template root<0>(pool);
            auto b = pkt.root[Half].template root<1>(pool);
            acc[0].mma(a, x[0].x, x[0].y);
            acc[0].mma(b, x[0].z, x[0].w);
            pkt.template decode<Half>(tab, table, a, b, s);
            acc[1].mma(a, x[1].x, x[1].y);
            acc[1].mma(b, x[1].z, x[1].w);
        } else {
            auto a = pkt.template root<0>(pool), b = pkt.template root<1>(pool);
            if constexpr (late)
                pkt.populate(tab, lane);
            acc[0].mma(a, x[0].x, x[0].y);
            acc[0].mma(b, x[0].z, x[0].w);
            acc[1].mma(pkt.template apply<0>(tab, p.models[1].delta, a), x[1].x, x[1].y);
            acc[1].mma(pkt.template apply<1>(tab, p.models[1].delta, b), x[1].z, x[1].w);
        }
    }
    __device__ static __forceinline__ void process(const T &pkt, const Problem &p, U *tab,
                                                   const uint2 *table, const U *stash, int pos, int lane,
                                                   Acc (&acc)[2], Data s) {
        pkt.populate(tab, lane);
        consume<0>(pkt, p, tab, stash, pos * 2, lane, acc, s, table);
        consume<1>(pkt, p, tab, stash, pos * 2 + 1, lane, acc, s, table);
    }

    __device__ static __forceinline__ void body(const Problem &p, Data s) {
        extern __shared__ float reduction[];
        U *block = reinterpret_cast<U *>(reduction);
        U *stash = block + tables;
        int lane = threadIdx.x % 32, rank = M == Parts ? int(blockIdx.y) : int(threadIdx.x) / 32 % Split;
        int stripe = blockIdx.x * Stripes + threadIdx.x / (M == Parts ? 32 : 32 * Split);
        int start = rank * step, first = stripe * (Width / cols) + start;
        static_assert(Stripes != 5 || (Split > 1 && M != Parts), "tail stripes require masked store");
        bool active = (M != Parts && Stripes != 5 && Split > 1) || stripe < p.n / 16;
        if constexpr (Stripes == 5)
            if (!active)
                // Mirror the first active stripe of this CTA. Buffered roots
                // only stage literal fragments from the CTA's own K ranges.
                first = blockIdx.x * Stripes * (Width / cols) + start;
        U *tab;
        decltype(T::headers(s, first, lane)) next = {};
        uint2 *table = reinterpret_cast<uint2 *>(block);
        if constexpr (dual) {
            static_assert(M != Packed);
            T::stage(s, table);
            tab = T::workspace(block);
        } else {
            tab = T::stage(s, lane, block);
            if (active || Stripes == 5)
                next = T::headers(s, first, lane);
        }

        if constexpr (M != Packed) {
            // Stage the common dictionary and both X tiles in one group.
            constexpr int vecs = M == Parts ? Width / (8 * Split) : Width / 8;
#pragma unroll
            for (int g = 0; g < 2; g++) {
                const Item &item = p.models[g];
#pragma unroll
                for (int off = 0; off < H * vecs; off += warps * 32) {
                    int i = off + threadIdx.x;
                    if (i >= H * vecs)
                        continue;
                    int row = i / vecs, col = i % vecs;
                    auto x = reinterpret_cast<const uint4 *>(item.x);
                    auto src = x + (row < item.rows ? row : 0) * (Width / 8) + col +
                               (M == Parts ? int(blockIdx.y) * vecs : 0);
                    U dst = __cvta_generic_to_shared(stash + (g * H + row) * pitch + col * 4);
                    asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(dst), "l"(src)
                                 : "memory");
                }
            }
            wait_for_input();
            __syncthreads();
        } else {
            wait_for_input();
            __syncwarp();
        }
        if (!active && Stripes != 5)
            return;

        Acc acc[2] = {};
#pragma unroll 1
        for (int tile = 0; tile < step; tile += span) {
            int origin = first + tile, pos = M == Parts ? tile : start + tile;
            if constexpr (dual) {
                U addresses = T::headers(s, origin, lane);
                if constexpr (P == Alternate) {
                    T a, b;
                    a.issue(p, s, origin, lane, addresses);
#pragma unroll 1
                    for (int j = 1; j < span - 1; j += 2) {
                        b.issue(p, s, origin + j, lane, addresses);
                        process(a, p, tab, table, stash, pos + j - 1, lane, acc, s);
                        a.issue(p, s, origin + j + 1, lane, addresses);
                        process(b, p, tab, table, stash, pos + j, lane, acc, s);
                    }
                    b.issue(p, s, origin + span - 1, lane, addresses);
                    process(a, p, tab, table, stash, pos + span - 2, lane, acc, s);
                    process(b, p, tab, table, stash, pos + span - 1, lane, acc, s);
                } else {
#pragma unroll 1
                    for (int j = 0; j < span; j++) {
                        T pkt;
                        pkt.issue(p, s, origin + j, lane, addresses);
                        process(pkt, p, tab, table, stash, pos + j, lane, acc, s);
                    }
                }
            } else {
                auto headers = next;
                if (tile + span < step)
                    next = T::headers(s, origin + span, lane);
                // Explicit registers avoid local-memory indexing in the hot loop.
                T a, b, c, d;
                if constexpr (P == Rolling) {
                    // Keep two packets in flight. Interleave the next issue
                    // with each consume, rotating register roles every four.
                    static_assert(span >= 4 && span % 4 == 0);
                    a.issue(p, s, origin, lane, headers);
                    b.issue(p, s, origin + 1, lane, headers);
#pragma unroll 1
                    for (int j = 0; j < span - 4; j += 4) {
                        c.issue(p, s, origin + j + 2, lane, headers);
                        consume(a, p, tab, stash, pos + j, lane, acc);
                        d.issue(p, s, origin + j + 3, lane, headers);
                        consume(b, p, tab, stash, pos + j + 1, lane, acc);
                        a.issue(p, s, origin + j + 4, lane, headers);
                        consume(c, p, tab, stash, pos + j + 2, lane, acc);
                        b.issue(p, s, origin + j + 5, lane, headers);
                        consume(d, p, tab, stash, pos + j + 3, lane, acc);
                    }
                    c.issue(p, s, origin + span - 2, lane, headers);
                    consume(a, p, tab, stash, pos + span - 4, lane, acc);
                    d.issue(p, s, origin + span - 1, lane, headers);
                    consume(b, p, tab, stash, pos + span - 3, lane, acc);
                    consume(c, p, tab, stash, pos + span - 2, lane, acc);
                    consume(d, p, tab, stash, pos + span - 1, lane, acc);
                } else if constexpr (P == TwoAhead) {
                    a.issue(p, s, origin, lane, headers);
                    b.issue(p, s, origin + 1, lane, headers);
#pragma unroll 1
                    for (int j = 2; j < span; j += 2) {
                        c.issue(p, s, origin + j, lane, headers);
                        d.issue(p, s, origin + j + 1, lane, headers);
                        consume(a, p, tab, stash, pos + j - 2, lane, acc);
                        consume(b, p, tab, stash, pos + j - 1, lane, acc);
                        a = c;
                        b = d;
                    }
                    consume(a, p, tab, stash, pos + span - 2, lane, acc);
                    consume(b, p, tab, stash, pos + span - 1, lane, acc);
                } else if constexpr (P == Alternate) {
                    a.issue(p, s, origin, lane, headers);
#pragma unroll 1
                    for (int j = 1; j < span - 1; j += 2) {
                        b.issue(p, s, origin + j, lane, headers);
                        consume(a, p, tab, stash, pos + j - 1, lane, acc);
                        a.issue(p, s, origin + j + 1, lane, headers);
                        consume(b, p, tab, stash, pos + j, lane, acc);
                    }
                    b.issue(p, s, origin + span - 1, lane, headers);
                    consume(a, p, tab, stash, pos + span - 2, lane, acc);
                    consume(b, p, tab, stash, pos + span - 1, lane, acc);
                } else {
#pragma unroll 1
                    for (int j = 0; j < span; j += 4) {
                        a.issue(p, s, origin + j, lane, headers);
                        b.issue(p, s, origin + j + 1, lane, headers);
                        c.issue(p, s, origin + j + 2, lane, headers);
                        d.issue(p, s, origin + j + 3, lane, headers);
                        consume(a, p, tab, stash, pos + j, lane, acc);
                        consume(b, p, tab, stash, pos + j + 1, lane, acc);
                        consume(c, p, tab, stash, pos + j + 2, lane, acc);
                        consume(d, p, tab, stash, pos + j + 3, lane, acc);
                    }
                }
            }
        }
        if constexpr (M == Parts) {
#pragma unroll
            for (int g = 0; g < 2; g++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int token = lane % 4 * 2 + j % 2;
                    int at = ((rank * 2 + g) * H + token) * p.n + stripe * 16 + lane / 4 + j / 2 * 8;
                    if (token < p.models[g].rows)
                        p.partial[at] = acc[g].v[j];
                }
            }
        } else if constexpr (Split > 1) {
            __syncthreads();
            if constexpr (Stripes == 5)
                valid_store<2, H, Split, 0, Stripes>(p, stripe, acc);
            else
                store<2, H, Split, 0, Stripes>(p, stripe, acc);
        } else {
#pragma unroll
            for (int g = 0; g < 2; g++) {
                const Item &model = p.models[g];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int row = lane % 4 * 2 + j % 2;
                    if (row < model.rows)
                        put(model.y, row * p.n + stripe * 16 + lane / 4 + j / 2 * 8, acc[g].v[j]);
                }
            }
        }
    }
};

template <int S, int H> __global__ void finish(Problem p) {
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    int g = blockIdx.y;
    if (at >= p.models[g].rows * p.n)
        return;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < S; s++)
        v += p.partial[(s * 2 + g) * H * p.n + at];
    put(p.models[g].y, at, v);
}

template <class T, int Reg>
#if CUDART_VERSION < 12040
// Older nvcc lacks __maxnreg__. Round the target register budget to
// Hopper's allocation units and request a block that fits that budget.
__global__ __launch_bounds__(128 * (512 / (((Reg + 7) / 8) * 8)))
#else
__global__ __maxnreg__(Reg)
#endif
void product(Problem p, typename T::Data s) {
    T::body(p, s);
}

template <int F, int Mode, int H, int Width, int Split, int Stripes, Pipeline P, int Reg, Input M,
          class PacketType = Packet<F, Mode>>
int run(const Problem &p, typename PacketType::Data s, cudaStream_t stream, int *plan) {
    using T = Shape<F, Mode, H, Width, Split, Stripes, P, Reg, M, PacketType>;
    if (M != Parts && Stripes != 5 && Split > 1 && p.n / 16 % Stripes)
        return -2;
    if (plan) {
        plan[0] = Split;
        plan[1] = M == Parts ? 2 : M == Packed;
        plan[2] = T::bytes;
        return 0;
    }
    if constexpr (T::bytes > 48 * 1024) {
        static const auto status =
            cudaFuncSetAttribute(product<T, Reg>, cudaFuncAttributeMaxDynamicSharedMemorySize, T::bytes);
        if (status != cudaSuccess)
            return status;
    }
    if constexpr (M == Parts)
        if (!p.partial)
            return -3;
    if constexpr (M == Packed) {
        if (!p.packed_x)
            return -3;
        inputs<H><<<dim3(Width / 128, 2), 128, 0, stream>>>(p);
        if (auto rc = cudaGetLastError())
            return rc;
    }
    int blocks = (p.n / 16 + Stripes - 1) / Stripes;
    product<T, Reg><<<dim3(blocks, M == Parts ? Split : 1), T::warps * 32, T::bytes, stream>>>(p, s);
    if constexpr (M == Parts) {
        if (auto e = cudaGetLastError())
            return e;
        finish<Split, H><<<dim3(p.n * H / 128, 2), 128, 0, stream>>>(p);
    }
    return cudaGetLastError();
}

} // namespace gs::joint::pairs
