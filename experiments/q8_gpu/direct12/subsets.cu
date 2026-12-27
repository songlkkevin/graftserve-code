// One cyclic Direct12 root, one lane-interleaved U8S stream per variant.
// Only the active descriptors travel with a request. Slot 0 is optional.
#define GS_CYCLIC_WORDS
#define GS_WORDS_LIBRARY
#include "pair_words.cu"

namespace gs::joint::multi {
enum SubsetFlags {
    ReadTags = 1,
    ReadRoot = 2,
    EarlyTags = 4,
    Preload = 8,
    WarmTags = 16,
    PlainPatch = 32,
    Pipeline = 64,
    HalfStep = 128
};

// All models consume the same base fragments. K includes the base only
// when it also has input rows. The root pool stays live for all X phases.
template <int Base, int V, int H, int Width, int Split, int Stripes, int Cap, int Depth, int Flags>
struct Subsets {
    using Data = const U *;
    using Root = Words<H, Width, Split, Stripes, Cap, false, true, Depth, NoCache>;
    using X = ShapeC<V, Base, H ? H : 1, Width, Split, Stripes, -1, Root::words>;
    using Delta = U8Batch<0, V, true, Base>;
    static constexpr int K = Base + V;
    static constexpr int bytes = H ? X::bytes : 4 * Root::words;
    static_assert(X::count >= Depth && bytes <= 227 * 1024 && X::warps == Root::X::warps);
    static_assert(K >= 2 && K <= 5 && V >= 1 && V <= 4);

    struct Packet {
        typename Root::Word root;
        uint4 tags[V];
        __device__ __forceinline__ void read_one(const Problem &p, int at, int g) {
            auto addr = reinterpret_cast<const uint4 *>(Delta::pool(p, g)) + at;
            tags[g] = Flags & ReadTags ? __ldg(addr) : __ldcs(addr);
        }
        __device__ __forceinline__ void read_tags(const Problem &p, int at) {
#pragma unroll
            for (int g = 0; g < V; ++g)
                read_one(p, at, g);
        }
        __device__ __forceinline__ void read_root(const Problem &p, int i, int lane) {
            auto data = p.root + 768 * i;
            auto low = reinterpret_cast<const uint4 *>(data) + lane;
            auto high = reinterpret_cast<const uint2 *>(data + 512) + lane;
            root.lo = Flags & ReadRoot ? __ldg(low) : __ldcs(low);
            root.hi = Flags & ReadRoot ? __ldg(high) : __ldcs(high);
        }
        __device__ __forceinline__ void issue(const Problem &p, int i, int lane) {
            if constexpr (Flags & EarlyTags)
                read_tags(p, i * 32 + lane);
            read_root(p, i, lane);
            if constexpr (!(Flags & EarlyTags))
                read_tags(p, i * 32 + lane);
        }
        template <int J>
        __device__ __forceinline__ Fragment patch(const Problem &p, int g, Fragment a) const {
            uint4 t = tags[g];
            auto v = J ? make_uint2(t.z, t.w) : make_uint2(t.x, t.y);
            return Delta::template expand<(Flags & PlainPatch) ? PredLoad : 0>(Delta::pool(p, g), v,
                                                                               a);
        }
    };
    // At height one, all K right operands fit in a single MMA's columns.
    // For higher batches each model has its own padded H-row tile.
    __device__ static __forceinline__ uint4 operand(const U *x, int g, int pos, int lane) {
        int row = H == 1 ? (lane % 8 < K ? lane % 8 : 0) : g * H + lane % H;
        U addr = __cvta_generic_to_shared(x + row * X::pitch + pos * 16 + lane / 8 * 4);
        uint4 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(addr));
        return v;
    }
    template <int J>
    __device__ static __forceinline__ uint2 half_x(const U *x, int g, int pos, int lane) {
        int row = H == 1 ? (lane % 8 < K ? lane % 8 : 0) : g * H + lane % H;
        U addr = __cvta_generic_to_shared(x + row * X::pitch + pos * 16 + J * 8 + lane / 8 % 2 * 4);
        uint2 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "r"(addr));
        return v;
    }
    template <int J, bool More>
    __device__ static __forceinline__ void half_step(Packet &q, const Problem &p, const U *x,
                                                     int pos, int lane, Acc (&acc)[K], int next) {
        auto a = q.root.template base<J>();
        if constexpr (J && More)
            q.read_root(p, next, lane);
        auto first = half_x<J>(x, 0, pos, lane);
        if constexpr (Base)
            acc[0].mma(a, first.x, first.y);
#pragma unroll
        for (int g = 0; g < V; ++g) {
            auto f = q.template patch<J>(p, g, a);
            auto t = H == 1 || g + Base == 0 ? first : half_x<J>(x, g + Base, pos, lane);
            if constexpr (J && More)
                q.read_one(p, next * 32 + lane, g);
            acc[g + Base].mma(f, t.x, t.y);
        }
    }

    template <bool More>
    __device__ static __forceinline__ void apply(Packet &q, const Problem &p, const U *x, int pos,
                                                 int lane, Acc (&acc)[K], int next) {
        if constexpr (Flags & HalfStep) {
            half_step<0, More>(q, p, x, pos, lane, acc, next);
            half_step<1, More>(q, p, x, pos, lane, acc, next);
            return;
        }
        Fragment a = q.root.template base<0>();
        Fragment b = q.root.template base<1>();
        if constexpr (More && (Flags & Pipeline))
            q.read_root(p, next, lane);
        auto first = operand(x, 0, pos, lane);
        if constexpr (Base) {
            acc[0].mma(a, first.x, first.y);
            acc[0].mma(b, first.z, first.w);
        }
#pragma unroll
        for (int g = 0; g < V; ++g) {
            auto f = q.template patch<0>(p, g, a);
            auto t = H == 1 || g + Base == 0 ? first : operand(x, g + Base, pos, lane);
            auto h = q.template patch<1>(p, g, b);
            if constexpr (More && (Flags & Pipeline))
                q.read_one(p, next * 32 + lane, g);
            acc[g + Base].mma(f, t.x, t.y);
            acc[g + Base].mma(h, t.z, t.w);
        }
        if constexpr (More && !(Flags & Pipeline))
            q.issue(p, next, lane);
    }

    __device__ static __forceinline__ void prime(Packet (&q)[Depth], const Problem &p, int first,
                                                 int lane) {
#pragma unroll
        for (int j = 0; j < Depth; ++j)
            q[j].issue(p, first + j, lane);
    }
    __device__ static __forceinline__ void run(Packet (&q)[Depth], const Problem &p, const U *x,
                                               int first, int pos, int lane, Acc (&acc)[K]) {
        constexpr int regular = (X::count - Depth) / Depth * Depth;
#pragma unroll 1
        for (int j = 0; j < regular; j += Depth) {
#pragma unroll
            for (int t = 0; t < Depth; ++t) {
                apply<true>(q[t], p, x, pos + j + t, lane, acc, first + j + t + Depth);
            }
        }
#pragma unroll
        for (int j = regular; j < X::count; ++j) {
            if (j + Depth < X::count)
                apply<true>(q[j % Depth], p, x, pos + j, lane, acc, first + j + Depth);
            else
                apply<false>(q[j % Depth], p, x, pos + j, lane, acc, 0);
        }
    }
    __device__ static __forceinline__ void store(const Problem &p, int stripe, int rank, int lane,
                                                 bool valid, Acc (&acc)[K]) {
        if constexpr (X::ranks > 1) {
            // Each K partition writes its own sum. All ranks, including
            // padding stripes, must reach both barriers before we return.
            if constexpr (H == 1) {
#pragma unroll
                for (int g = 0; g < K; ++g) {
                    acc[g].v[0] = __shfl_sync(0xffffffff, acc[g].v[g % 2], g / 2, 4);
                    acc[g].v[2] = __shfl_sync(0xffffffff, acc[g].v[g % 2 + 2], g / 2, 4);
                }
            }
            __syncthreads();
            valid_store<K, H, Split, 0, Stripes>(p, stripe, acc);
        } else if (valid) {
#pragma unroll
            for (int g = 0; g < K; ++g) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int col = lane % 4 * 2 + j % 2;
                    if (H == 1 ? col != g : col >= p.models[g].rows)
                        continue;
                    int at = (H == 1 ? 0 : col * p.n) + stripe * 16 + lane / 4 + j / 2 * 8;
                    if constexpr (X::partial)
                        p.partial[(rank * K + g) * H * p.n + at] = acc[g].v[j];
                    else
                        put(p.models[g].y, at, acc[g].v[j]);
                }
            }
        }
    }
    __device__ static __forceinline__ void restore(const Problem &p, int stripe, int rank,
                                                   int first, int lane) {
#pragma unroll 1
        for (int j = 0; j < X::step; ++j) {
            Packet q;
            q.issue(p, first + j, lane);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                auto a = half ? q.root.template base<1>() : q.root.template base<0>();
#pragma unroll
                for (int g = 0; g < K; ++g) {
                    Fragment out = a;
                    if (g >= Base)
                        out = half ? q.template patch<1>(p, g - Base, a)
                                   : q.template patch<0>(p, g - Base, a);
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        int at = pair_index(stripe * 16, (rank * X::step + j) * 32 + 16 * half,
                                            Width, lane, h) /
                                 2;
                        reinterpret_cast<U *>(p.models[g].y)[at] = out.p[h];
                    }
                }
            }
        }
    }
    __device__ static __forceinline__ void body(const Problem &p, Data index) {
        extern __shared__ float reduction[];
        int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        int stripe = Root::cycle ? blockIdx.x + 77 * warp : blockIdx.x * Stripes + warp / X::ranks;
        int rank = X::partial ? blockIdx.y : warp % X::ranks;
        int first = stripe * (Width / 32) + rank * X::step;
        bool valid = stripe < p.n / 16;
        if constexpr (H && Root::cycle && (Flags & WarmTags)) {
#pragma unroll
            for (int g = 0; g < V; ++g)
                if (valid && lane == g) {
                    auto src = Delta::pool(p, g) + first * 512;
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(src),
                                 "r"(12 * 512)
                                 : "memory");
                }
        }
        Root::stage_literals(p, index, warp, lane);
        if constexpr (!H) {
            wait_for_input();
            __syncthreads();
            if (valid)
                restore(p, stripe, rank, first, lane);
        } else {
            U *x = reinterpret_cast<U *>(reduction) + Root::words;
            Acc acc[K] = {};
#pragma unroll 1
            for (int phase = 0; phase < X::phases; ++phase) {
                if (phase)
                    __syncthreads();
                int begin = first + phase * X::count;
                X::stage_x(p, x, phase);
                Packet q[Depth];
                if constexpr (Flags & Preload)
                    if (valid)
                        prime(q, p, begin, lane);
                wait_for_input();
                __syncthreads();
                if (valid) {
                    if constexpr (!(Flags & Preload))
                        prime(q, p, begin, lane);
                    run(q, p, x, begin, (warp % X::ranks) * X::count, lane, acc);
                }
            }
            store(p, stripe, rank, lane, valid, acc);
        }
    }
};

template <int Base, int V, int H, int Width, int Split, int Stripes, int Cap, int Depth, int Flags>
int launch_subset(const Problem &p, cudaStream_t st, int *plan) {
    using T = Subsets<Base, V, H, Width, Split, Stripes, Cap, Depth, Flags>;
    using X = typename T::X;
    constexpr int reg = X::warps == 16 ? 128 : 96;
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
    int blocks = (p.n / 16 + Stripes - 1) / Stripes;
    Problem arg = p;
    arg.root += X::partial ? 6272 : Cap == 4096 ? 1280 : 384;
    product<T, reg><<<dim3(blocks, X::partial ? Split : 1), X::warps * 32, T::bytes, st>>>(
        arg, reinterpret_cast<const U *>(p.root));
    if constexpr (H && X::partial) {
        if (auto rc = cudaGetLastError())
            return rc;
        reduce<T::K, H, Split><<<dim3(p.n * H / 128, T::K), 128, 0, st>>>(p);
    }
    return cudaGetLastError();
}

template <int Base, int V, int H>
int paired_shape(const Problem &p, int mode, cudaStream_t st, int *plan) {
    if constexpr (V == 1) {
        static_assert(Base == 1);
        return serve<H>(p, mode, st, plan);
    } else {
        constexpr int depth = V == 2 ? 2 : 1;
        constexpr int flags = (H == 8 ? ReadTags | ReadRoot : 0) | (V >= 3 ? Pipeline : 0);
        if (p.d == 12288 && p.n == 4096) {
            if (mode == 0)
                return launch_subset<Base, V, H, 12288, 6, 20, 32, depth, flags>(p, st, plan);
            // Down has an independent directory entry per warp. Sixteen
            // warps keep even five 8-row inputs and all 256 literals in SMEM.
            if (mode == 1)
                return launch_subset<Base, V, H, 12288, 6, 16, 256, depth, flags>(p, st, plan);
        }
        if (p.d != 4096)
            return -1;
        constexpr int smallDepth = (H == 8 || V >= 3 || Base) ? 1 : 2;
        // The eight-row five-model split uses the short predicated patch.
        // This keeps all four variant fragments in the register budget.
        constexpr int smallFlags = H == 8 ? HalfStep | (Base && V == 4 ? PlainPatch : 0) : Pipeline;
        if (p.n == 24576) {
            if (mode == 0)
                return launch_subset<Base, V, H, 4096, 1, 20, 512, depth, flags | WarmTags>(p, st,
                                                                                            plan);
            if (mode == 1)
                return launch_subset<Base, V, H, 4096, 1, 20, 1024, depth,
                                     (H == 8 ? HalfStep : Pipeline)>(p, st, plan);
            if (mode == 2)
                return launch_subset<Base, V, H, 4096, 4, 5, 4096, smallDepth, smallFlags>(p, st,
                                                                                           plan);
        }
        if (p.n == 6144) {
            if (mode == 0)
                return launch_subset<Base, V, H, 4096, 4, 5, 128, smallDepth, smallFlags>(p, st,
                                                                                          plan);
            if (mode == 1)
                return launch_subset<Base, V, H, 4096, 4, 5, 256, smallDepth, smallFlags>(p, st,
                                                                                          plan);
        }
        if (p.n == 4096 && mode == 0)
            return launch_subset<Base, V, H, 4096, 4, 4, 128, smallDepth, smallFlags>(p, st, plan);
        return -1;
    }
}

template <int Base, int V> int paired_run(const Problem &p, int h, cudaStream_t st, int *plan) {
    int mode = p.tile_n - 8;
    switch (h) {
    case 0:
        return paired_shape<Base, V, 0>(p, mode, st, plan);
    case 1:
        return paired_shape<Base, V, 1>(p, mode, st, plan);
    case 2:
        return paired_shape<Base, V, 2>(p, mode, st, plan);
    case 4:
        return paired_shape<Base, V, 4>(p, mode, st, plan);
    case 8:
        return paired_shape<Base, V, 8>(p, mode, st, plan);
    default:
        return -4;
    }
}

#ifndef GS_SUBSETS_LIBRARY
// tile_n is the packing-time root tag (8 + directory mode). Inactive
// descriptors are never read. Base, if active, is first in the host ABI.
extern "C" int pd_run(const Problem *q, int tag, int h, cudaStream_t st, int *plan) {
    if (!q || tag || !q->root || q->tile_n < 8 || q->tile_n > 10 ||
        (q->order != 0 && q->order != 1) || q->k < 2 || q->k > 4 + q->order)
        return -1;
    if (!h && plan)
        return -4;
    for (int i = 0; i < q->k; ++i) {
        auto &m = q->models[i];
        if (i < q->order) {
            if (m.delta || m.offset)
                return -1;
        } else if (!m.delta || m.offset != 17)
            return -1;
        if (!plan && (!m.y || (h && !m.x)))
            return -2;
        if (h && (m.rows < 1 || m.rows > h))
            return -2;
    }
    if (q->order) {
        switch (q->k) {
        case 2:
            return paired_run<1, 1>(*q, h, st, plan);
        case 3:
            return paired_run<1, 2>(*q, h, st, plan);
        case 4:
            return paired_run<1, 3>(*q, h, st, plan);
        case 5:
            return paired_run<1, 4>(*q, h, st, plan);
        }
    } else {
        switch (q->k) {
        case 2:
            return paired_run<0, 2>(*q, h, st, plan);
        case 3:
            return paired_run<0, 3>(*q, h, st, plan);
        case 4:
            return paired_run<0, 4>(*q, h, st, plan);
        }
    }
    return -1;
}
#endif
} // namespace gs::joint::multi
