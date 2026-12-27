// Included in gs::joint::multi after the Direct12 helpers. The base, its
// literal pool, and its scheduling groups are identical for both delta types.
#include "flat.cuh"

template <int H, int Width, int Split, int Stripes, int Cap, int S, int Depth, int F>
struct Compact {
    using Core = Words<H, Width, Split, Stripes, Cap, false, true, Depth, F>;
    using X = typename Core::X;
    using Packet = FlatPacket<S, 64, 32>;
    static constexpr int steps = X::count;
    static constexpr int tables = Packet::table_words(X::warps);
    static constexpr int bytes = Core::bytes + 4 * tables;
    static_assert(bytes <= 227 * 1024 && !(steps % 32) && Depth >= 2 && Depth <= 4);
    struct Data {
        const U *index;
        StreamsC s;
    };

    struct Item {
        typename Core::Word root;
        Packet delta;
        __device__ __forceinline__ void issue(const Problem &p, StreamsC s, int i, int lane,
                                              U hdr) {
            auto src = p.root + 768 * i;
            root.lo = __ldcs(reinterpret_cast<const uint4 *>(src) + lane);
            root.hi = __ldcs(reinterpret_cast<const uint2 *>(src + 512) + lane);
            delta.code = __ldcs(reinterpret_cast<const uint2 *>(s.ids) + 32 * i + lane);
            if constexpr (S == 256)
                delta.extra = __ldcs(s.high + 32 * i + lane);
            U off = __shfl_sync(0xffffffffu, hdr, i & 31);
            auto a = s.stream + off + lane;
            delta.lo = __ldg(a - 32);
            delta.literal = __ldg(a);
        }
    };
    template <bool More>
    __device__ static __forceinline__ void consume(Item &t, const Problem &p, StreamsC s, int i,
                                                   int pos, int lane, U hdr, U *tab, const U *x,
                                                   Acc (&acc)[2]) {
        auto old = t;
        if constexpr (More && (F & Eager))
            t.issue(p, s, i + Depth, lane, hdr);
        old.delta.populate(tab, lane);
        auto x0 = Core::operand(p, x, 0, pos, lane);
        auto x1 = H == 1 ? x0 : Core::operand(p, x, 1, pos, lane);
        auto a = old.root.template base<0>();
        auto b = old.root.template base<1>();
        if constexpr (!(F & Next)) {
            acc[0].mma(a, x0.x, x0.y);
            acc[0].mma(b, x0.z, x0.w);
        }
        auto f = old.delta.template apply<0>(tab, nullptr, a);
        auto g = old.delta.template apply<1>(tab, nullptr, b);
        if constexpr (F & Next) {
            acc[0].mma(a, x0.x, x0.y);
            acc[0].mma(b, x0.z, x0.w);
        }
        if constexpr (More && !(F & Eager))
            t.issue(p, s, i + Depth, lane, hdr);
        acc[1].mma(f, x1.x, x1.y);
        acc[1].mma(g, x1.z, x1.w);
    }
    // The directory is distributed across lanes. Keep reading the next
    // directory before draining the last packets of the preceding group.
    __device__ static __forceinline__ void run(const Problem &p, StreamsC s, int first, int pos,
                                               int lane, U *tab, const U *x, Acc (&acc)[2]) {
        Item q[Depth];
        U next = __ldcs(s.directory + first + lane);
#pragma unroll
        for (int j = 0; j < Depth; ++j)
            q[j].issue(p, s, first + j, lane, next);
#pragma unroll 1
        for (int tile = 0; tile < steps; tile += 32) {
            U h = next;
            if (tile + 32 < steps)
                next = __ldcs(s.directory + first + tile + 32 + lane);
            constexpr int reg = (32 - Depth) / Depth * Depth;
#pragma unroll 1
            for (int j = 0; j < reg; j += Depth) {
#pragma unroll
                for (int k = 0; k < Depth; ++k)
                    consume<true>(q[k], p, s, first + tile + j + k, pos + tile + j + k, lane, h,
                                  tab, x, acc);
            }
#pragma unroll
            for (int j = reg; j < 32 - Depth; ++j)
                consume<true>(q[j % Depth], p, s, first + tile + j, pos + tile + j, lane, h, tab, x,
                              acc);
            if (tile + 32 < steps) {
#pragma unroll
                for (int j = 32 - Depth; j < 32; ++j)
                    consume<true>(q[j % Depth], p, s, first + tile + j, pos + tile + j, lane, next,
                                  tab, x, acc);
                if constexpr (Depth == 3) {
                    auto a = q[2];
                    q[2] = q[1];
                    q[1] = q[0];
                    q[0] = a;
                }
            } else {
#pragma unroll
                for (int j = 32 - Depth; j < 32; ++j)
                    consume<false>(q[j % Depth], p, s, first + tile + j, pos + tile + j, lane, h,
                                   tab, x, acc);
            }
        }
    }
    __device__ static __forceinline__ void body(const Problem &p, Data data) {
        extern __shared__ float reduction[];
        auto s = data.s;
        int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        int stripe = Core::cycle ? blockIdx.x + 77 * warp : blockIdx.x * Stripes + warp / X::ranks;
        int rank = X::partial ? blockIdx.y : warp % X::ranks;
        int first = stripe * (Width / 32) + rank * steps;
        bool valid = stripe < p.n / 16;
        if constexpr (H && Core::cycle)
            if (valid && lane == 1)
                asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(s.ids + 64 * first),
                             "r"(24 * 256)
                             : "memory");
        Core::stage_literals(p, data.index, warp, lane);
        U *block = reinterpret_cast<U *>(reduction) + Core::words;
        U *tab = Packet::stage(s, lane, block);
        asm volatile("cp.async.commit_group;" ::: "memory");
        U *x = block + tables;
        if constexpr (H)
            X::stage_x(p, x, 0);
        wait_for_input();
        __syncthreads();
        if constexpr (!H) {
            if (!valid)
                return;
#pragma unroll 1
            for (int j = 0; j < steps; ++j) {
                U head = __ldg(s.directory + first + (j & ~31) + lane);
                Item t;
                t.issue(p, s, first + j, lane, head);
                t.delta.populate(tab, lane);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    auto r = k ? t.root.template base<1>() : t.root.template base<0>();
                    auto f = k ? t.delta.template apply<1>(tab, nullptr, r)
                               : t.delta.template apply<0>(tab, nullptr, r);
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        int at = pair_index(stripe * 16, (rank * steps + j) * 32 + 16 * k, Width,
                                            lane, h) /
                                 2;
                        reinterpret_cast<U *>(p.models[0].y)[at] = r.p[h];
                        reinterpret_cast<U *>(p.models[1].y)[at] = f.p[h];
                    }
                }
            }
        } else {
            Acc acc[2] = {};
            if (valid)
                run(p, s, first, (warp % X::ranks) * steps, lane, tab, x, acc);
            Core::finish(p, stripe, rank, lane, valid, acc);
        }
    }
};

template <int H, int Width, int Split, int Stripes, int Cap, int S, int Depth, int F>
int launch_compact(const Problem &p, cudaStream_t st, int *plan) {
    using T = Compact<H, Width, Split, Stripes, Cap, S, Depth, F>;
    using X = typename T::X;
    constexpr int reg = X::warps == 20 ? 96 : 128;
    static_assert(X::warps == 16 || X::warps == 20);
    if (plan) {
        plan[0] = Split;
        plan[1] = X::partial ? 2 : 0;
        plan[2] = T::bytes;
        return 0;
    }
    if constexpr (H && X::partial)
        if (!p.partial)
            return -3;
    if constexpr (T::bytes > 48 * 1024) {
        static const auto rc = cudaFuncSetAttribute(
            product<T, reg>, cudaFuncAttributeMaxDynamicSharedMemorySize, T::bytes);
        if (rc != cudaSuccess)
            return rc;
    }
    auto b = p.models[1].delta, main = b + 128 + 16 * S, high = main + p.n * p.d / 2;
    StreamsC s{reinterpret_cast<const U *>(main),
               reinterpret_cast<const U *>(high + (S == 256 ? p.n * p.d / 16 : 0)),
               reinterpret_cast<const uint4 *>(b + 128), high, reinterpret_cast<const U *>(b)};
    auto arg = p;
    arg.root += X::partial ? 6272 : Cap == 4096 ? 1280 : 384;
    int blocks = (p.n / 16 + Stripes - 1) / Stripes;
    typename T::Data params{reinterpret_cast<const U *>(p.root), s};
    product<T, reg>
        <<<dim3(blocks, X::partial ? Split : 1), X::warps * 32, T::bytes, st>>>(arg, params);
    if constexpr (H && X::partial) {
        if (auto rc = cudaGetLastError())
            return rc;
        reduce<2, H, Split><<<dim3(p.n * H / 128, 2), 128, 0, st>>>(p);
    }
    return cudaGetLastError();
}

// The root prefix and literal cap are chosen once, independently of the
// delta. No request-dependent repacking or format conversion is permitted.
template <int H, int S> int compact_shape(const Problem &p, int mode, cudaStream_t st, int *plan) {
    constexpr int T = H ? 8 : 0;
    if (p.d == 12288 && p.n == 4096) {
        if (mode == 0)
            return launch_compact<H, 12288, 6, 20, 32, S, (S == 256 ? 2 : 3), Next>(p, st, plan);
        if (mode == 1)
            return launch_compact<H, 12288, 6, 20, 256, S, (S == 256 ? 2 : 3), Next>(p, st, plan);
    }
    if (p.d != 4096)
        return -1;
    if (p.n == 24576) {
        if (mode == 0)
            return launch_compact<T, 4096, 1, 20, 512, S, 3, Next>(p, st, plan);
        if (mode == 1)
            return launch_compact<T, 4096, 1, 20, 1024, S, 3, Next>(p, st, plan);
        if constexpr (S == 128)
            if (mode == 2)
                return launch_compact<T, 4096, 4, 5, 4096, S, 3, Next>(p, st, plan);
    }
    if (p.n == 6144) {
        if (mode == 0)
            return launch_compact<H, 4096, 4, 5, 128, S, 3, Next>(p, st, plan);
        if (mode == 1)
            return launch_compact<T, 4096, 4, 5, 256, S, 3, Next>(p, st, plan);
    }
    // The O directory groups four output stripes even when the K split
    // differs from the U8S path. A fifth stripe would need the next pool.
    if (p.n == 4096 && mode == 0)
        return launch_compact<H, 4096, 4, 4, 128, S, 3, Next>(p, st, plan);
    return -1;
}

template <int H> int compact_dispatch(const Problem &p, int tag, cudaStream_t st, int *plan) {
    if (tag >= 8 && tag <= 10)
        return serve<H>(p, tag & 3, st, plan);
    if (tag >= 16 && tag <= 18)
        return compact_shape<H, 128>(p, tag & 3, st, plan);
    if (tag == 20 || tag == 21)
        return compact_shape<H, 256>(p, tag & 3, st, plan);
    return -1;
}
