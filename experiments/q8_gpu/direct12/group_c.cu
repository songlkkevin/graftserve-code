// A single cyclic Direct12 root with the original C streams (8-bit,
// 9-bit, extended or dense). The subset changes only the descriptors.
#define GS_SUBSETS_LIBRARY
#include "subsets.cu"

namespace gs::joint::multi {
#ifdef GS_MAPPED_C
#include "mapped_packet.cuh"
using GroupDelta = MixedDelta;
#else
using GroupDelta = Delta;
#endif

template <int Base, int V> View<V> group_view(const Problem &p) {
    auto view = view_of<Base, V>(p);
#ifdef GS_MAPPED_C
    for (int i = 0; i < V; ++i) {
        int code = p.models[Base + i].offset;
        if (is_mapped(code))
            view.stream[i].limit = code;
    }
#endif
    return view;
}

template <int Base, int V, int H, int Width, int Split, int Stripes, int Cap> struct ContextSet {
    using Common = Subsets<Base, V, H, Width, Split, Stripes, Cap, 1, 0>;
    using Root = typename Common::Root;
    static constexpr int K = Base + V;
    static constexpr int tables = V * 1024 + 256 * (1 + Stripes * (Width == 12288 ? 1 : Split));
    static constexpr int words = Root::words + tables;
    using X = ShapeC<V, Base, H ? H : 1, Width, Split, Stripes, -1, words>;
    static constexpr int bytes = H ? X::bytes : 4 * words;
    static_assert(words * 4 <= 128 * 1024 && X::warps == Root::X::warps);
    struct Data {
        const U *index;
        View<V> view;
    };
    struct Packet {
        uint4 lo;
        uint2 hi;
        GroupDelta delta[V];
        __device__ __forceinline__ void issue(const Problem &p, const View<V> &s, int i, int lane,
                                              const U (&hdr)[V]) {
            auto root = p.root + 768 * i;
            lo = __ldcs(reinterpret_cast<const uint4 *>(root) + lane);
            hi = __ldcs(reinterpret_cast<const uint2 *>(root + 512) + lane);
#pragma unroll
            for (int g = 0; g < V; g++)
                delta[g].issue(s.stream[g], i, lane, hdr[g]);
        }
        template <int J> __device__ __forceinline__ Fragment root() const {
            typename Root::Word value;
            value.lo = lo;
            value.hi = hi;
            return value.template base<J>();
        }
    };

    __device__ static __forceinline__ uint4 operand(const U *x, int g, int pos, int lane) {
        int row = H == 1 ? (lane % 8 < K ? lane % 8 : 0) : g * H + lane % H;
        U addr = __cvta_generic_to_shared(x + row * X::pitch + pos * 16 + lane / 8 * 4);
        uint4 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(addr));
        return v;
    }
    __device__ static __forceinline__ void consume(const Problem &p, const Packet &q,
                                                   const View<V> &s, U *table, const U *x,
                                                   int stripe, int firstCol, int j, int pos,
                                                   int lane, Acc (&acc)[K]) {
        auto a = q.template root<0>();
        auto b = q.template root<1>();
        U ctx0 = context(a), ctx1 = context(b);
        int warp = threadIdx.x / 32;
        U origin = __cvta_generic_to_shared(table) >> 10;
        U priv = (origin + 4 * V + warp) * 0x01010101u;
        U *dst = table + V * 1024 + warp * 256;
        uint4 one;
        if constexpr (H == 1)
            one = operand(x, 0, pos, lane);
#pragma unroll
        for (int i = 0; i < K; i++) {
            auto f = a, t = b;
            if (i >= Base) {
                int g = i - Base;
                auto &spec = s.stream[g];
#ifdef GS_MAPPED_C
                if (spec.limit >= 208) {
                    const auto &d = q.delta[g];
                    d.stage(lane, dst, spec.limit);
                    f = d.template patch<0>(f, spec, table + g * 1024, dst);
                    t = d.template patch<1>(t, spec, table + g * 1024, dst);
                } else
#endif
                {
                    q.delta[g].populate(spec, dst, lane);
                    U common = (origin + 4 * g) * 0x01010101u + 0x03020100u;
                    f = q.delta[g].template apply<0>(f, ctx0, common, priv, spec.slots == 256);
                    t = q.delta[g].template apply<1>(t, ctx1, common, priv, spec.slots == 256);
                }
            }
            if constexpr (H) {
                auto act = H == 1 ? one : operand(x, i, pos, lane);
                acc[i].mma(f, act.x, act.y);
                acc[i].mma(t, act.z, act.w);
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int col = (firstCol + j) * 32;
                    auto y = reinterpret_cast<U *>(p.models[i].y);
                    y[pair_index(stripe * 16, col, Width, lane, k) / 2] = f.p[k];
                    y[pair_index(stripe * 16, col + 16, Width, lane, k) / 2] = t.p[k];
                }
            }
        }
    }
    __device__ static __forceinline__ void body(const Problem &p, const Data data) {
        extern __shared__ float reduction[];
        int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        int stripe = Root::cycle ? blockIdx.x + 77 * warp : blockIdx.x * Stripes + warp / X::ranks;
        int rank = X::partial ? blockIdx.y : warp % X::ranks;
        bool valid = stripe < p.n / 16;
        auto block = reinterpret_cast<U *>(reduction);
        auto table = align_table(block + Root::words);
        auto x = block + words;
        const auto &s = data.view;
        Root::stage_literals(p, data.index, warp, lane);
#ifdef GS_MAPPED_C
        stage_mixed(s, table);
#else
        stage_tables(s, table);
#endif
        asm volatile("cp.async.commit_group;" ::: "memory");
        Acc acc[K] = {};
#pragma unroll 1
        for (int phase = 0; phase < X::phases; ++phase) {
            if (phase)
                __syncthreads();
            if constexpr (H)
                X::stage_x(p, x, phase);
            wait_for_input();
            __syncthreads();
            if (!valid)
                continue;
            int begin = rank * X::step + phase * X::count;
            int first = stripe * (Width / 32) + begin;
#pragma unroll 1
            for (int i = 0; i < X::count; i += X::span) {
                U hdr[V];
#pragma unroll
                for (int g = 0; g < V; ++g)
                    hdr[g] = __ldcs(s.stream[g].directory + ((first + i) & ~31) + lane);
#pragma unroll 1
                for (int j = i; j < i + X::span; ++j) {
                    Packet q;
                    q.issue(p, s, first + j, lane, hdr);
                    consume(p, q, s, table, x, stripe, begin, j, (warp % X::ranks) * X::count + j,
                            lane, acc);
                }
            }
        }
        if constexpr (H)
            Common::store(p, stripe, rank, lane, valid, acc);
    }
};
template <int Base, int V, int H, int Width, int Split, int Stripes, int Cap,
          class T = ContextSet<Base, V, H, Width, Split, Stripes, Cap>>
int launch_context(const Problem &p, cudaStream_t st, int *plan) {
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
        arg, {reinterpret_cast<const U *>(p.root), group_view<Base, V>(p)});
    if constexpr (H && X::partial) {
        if (auto rc = cudaGetLastError())
            return rc;
        reduce<T::K, H, Split><<<dim3(p.n * H / 128, T::K), 128, 0, st>>>(p);
    }
    return cudaGetLastError();
}

#ifdef GS_MAPPED_C
#include "mapped_fast.cuh"
#endif

template <int Base, int V, int H>
int context_shape(const Problem &p, int mode, cudaStream_t st, int *plan) {
#ifdef GS_MAPPED_C
    if constexpr (V >= 2 && H) {
        if (mode == 0) {
            int rc = dispatch_mapped<Base, V, H>(p, st, plan);
            if (rc != no_specialization)
                return rc;
        }
    }
#endif
    {
        if (p.d == 12288 && p.n == 4096) {
            if (mode == 0)
                return launch_context<Base, V, H, 12288, 6, 20, 32>(p, st, plan);
            // Down has an independent directory entry per warp. Sixteen
            // warps keep even five 8-row inputs and all 256 literals in SMEM.
            if (mode == 1)
                return launch_context<Base, V, H, 12288, 6, 16, 256>(p, st, plan);
        }
        if (p.d != 4096)
            return -1;
        if (p.n == 24576) {
            if (mode == 0)
                return launch_context<Base, V, H, 4096, 1, 20, 512>(p, st, plan);
            if (mode == 1)
                return launch_context<Base, V, H, 4096, 1, 20, 1024>(p, st, plan);
            if (mode == 2)
                return launch_context<Base, V, H, 4096, 4, 5, 4096>(p, st, plan);
        }
        if (p.n == 6144) {
            if (mode == 0)
                return launch_context<Base, V, H, 4096, 4, 5, 128>(p, st, plan);
            if (mode == 1)
                return launch_context<Base, V, H, 4096, 4, 5, 256>(p, st, plan);
        }
        if (p.n == 4096 && mode == 0)
            return launch_context<Base, V, H, 4096, 4, 4, 128>(p, st, plan);
        return -1;
    }
}

template <int Base, int V> int context_run(const Problem &p, int h, cudaStream_t st, int *plan) {
    int mode = p.tile_n - 8;
    switch (h) {
    case 0:
        return context_shape<Base, V, 0>(p, mode, st, plan);
    case 1:
        return context_shape<Base, V, 1>(p, mode, st, plan);
    case 2:
        return context_shape<Base, V, 2>(p, mode, st, plan);
    case 4:
        return context_shape<Base, V, 4>(p, mode, st, plan);
    case 8:
        return context_shape<Base, V, 8>(p, mode, st, plan);
    default:
        return -4;
    }
}

constexpr bool is_c_code(int x) {
#ifdef GS_MAPPED_C
    if (is_mapped(x))
        return true;
#endif
    return x == 8 || x == 9 || x == 72 || x == 73 || x == 136 || x == 137 || x == 169;
}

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
        } else if (!m.delta || !is_c_code(m.offset))
            return -1;
        if (!plan && (!m.y || (h && !m.x)))
            return -2;
        if (h && (m.rows < 1 || m.rows > h))
            return -2;
    }
    if (q->order) {
        switch (q->k) {
        case 2:
            return context_run<1, 1>(*q, h, st, plan);
        case 3:
            return context_run<1, 2>(*q, h, st, plan);
        case 4:
            return context_run<1, 3>(*q, h, st, plan);
        case 5:
            return context_run<1, 4>(*q, h, st, plan);
        }
    } else {
        switch (q->k) {
        case 2:
            return context_run<0, 2>(*q, h, st, plan);
        case 3:
            return context_run<0, 3>(*q, h, st, plan);
        case 4:
            return context_run<0, 4>(*q, h, st, plan);
        }
    }
    return -1;
}
} // namespace gs::joint::multi
