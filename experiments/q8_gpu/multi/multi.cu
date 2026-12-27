// One BF16 root and selected C streams. The caller assembles descriptors
// only for active models, so changing the subset requires no repacking.
#include "bounded.cuh"

namespace gs::joint::multi {
template <int V, int Base, int Eight> __global__ void restore(Problem p, View<V> view) {
    constexpr int warps = 4;
    extern __shared__ float reduction[];
    U *tab = align_table(reinterpret_cast<U *>(reduction));
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int i = blockIdx.x * warps + warp;
    stage_tables(view, tab);
    U hdr[V];
#pragma unroll
    for (int g = 0; g < V; ++g)
        hdr[g] = __ldcs(view.stream[g].directory + (i & ~31) + lane);
    Tile<V, Eight> pkt;
    pkt.issue(p, view, i, lane, hdr);
    wait_for_input();
    __syncthreads();
    if constexpr (Eight >= 0)
        pkt.populate(view, tab, lane, hdr, i, repair_mask<Eight>(hdr));
    auto a = pkt.root.a, b = pkt.root.b;
    U *dst = tab + 1024 * V + warp * 256;
    U origin = __cvta_generic_to_shared(tab) >> 10;
    U priv = (origin + 4 * V + warp) * 0x01010101u;
    int row = i / (p.d / 32) * 16, col = (i % (p.d / 32)) * 32;
#pragma unroll
    for (int m = 0; m < V + Base; ++m) {
        Fragment x = a, y = b;
        if (m >= Base) {
            int j = m - Base;
            auto &s = view.stream[j];
            U common = (origin + 4 * j) * 0x01010101u + 0x03020100u;
            if constexpr (Eight < 0)
                pkt.delta[j].populate(s, dst, lane);
            else
                priv = (origin + 4 * V + warp * V + j) * 0x01010101u;
            x = pkt.delta[j].template apply<0>(a, context(a), common, priv, s.slots == 256);
            y = pkt.delta[j].template apply<1>(b, context(b), common, priv, s.slots == 256);
        }
        auto out = reinterpret_cast<U *>(p.models[m].y);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            out[pair_index(row, col, p.d, lane, k) / 2] = x.p[k];
            out[pair_index(row, col + 16, p.d, lane, k) / 2] = y.p[k];
        }
    }
}

// A warp processes one 16-row stripe or a contiguous part thereof.
// With 4/5 tall inputs the shared X tile is staged in two phases. Each
// rank visits consecutive columns in increasing order across both phases.
template <int V, int Base, int H, int Width, int Split, int Stripes, int Eight, int Pool = -1,
          bool LowPages = true, bool DoubleX = false>
struct ShapeC {
    using Data = View<V>;
    static constexpr int models = Base + V;
    static constexpr bool partial = Width == 12288;
    static constexpr int ranks = partial ? 1 : Split;
    static constexpr int warps = Stripes * ranks;
    static constexpr int pages = Eight >= 0 ? V : 1;
    // A paired Direct12 root stages one literal pool instead of per-delta tables.
    static constexpr int tables = Pool >= 0 ? Pool : V * 1024 + (warps * pages + 1) * 256;
    // A Down CTA stages just its K partition, including the extra C tables.
    static constexpr int input_width = partial ? Width / Split : Width;
    static constexpr int phases =
        DoubleX                                                            ? 8
        : (4 * tables + models * H * (input_width * 2 + 16)) <= 227 * 1024 ? 1
        : (4 * tables + models * H * (input_width + 16)) <= 227 * 1024     ? 2
        : (4 * tables + models * H * (input_width / 2 + 16)) <= 227 * 1024 ? 4
                                                                           : 8;
    static constexpr int step = Width / 32 / Split;
    static constexpr int count = step / phases;
    static constexpr int span = count < 32 ? count : 32;
    static constexpr int pitch = count * ranks * 16 + 4;
    static constexpr int slab = models * H * pitch;
    static constexpr int used = tables + (DoubleX ? 2 : 1) * slab;
    static constexpr int sums = ranks == 1 ? 0 : warps * models * H * 16;
    static constexpr int bytes = 4 * (used > sums ? used : sums);
    static_assert(Width % (32 * Split * phases) == 0 && !(count % span) && !(span % 2));
    // The byte-permute decoder uses a signed page index. Single-table C uses
    // a full shared address and only needs to fit the hardware limit.
    static_assert(!LowPages || tables * 4 <= 128 * 1024);
    static_assert(bytes <= 227 * 1024 && warps <= 32);

    __device__ static __forceinline__ void stage_x(const Problem &p, U *stash, int phase) {
        constexpr int vectors = count * 4;
        constexpr int cols = vectors * ranks;
#pragma unroll
        for (int m = 0; m < models; ++m) {
            const auto &model = p.models[m];
#pragma unroll
            for (int offset = 0; offset < H * cols; offset += warps * 32) {
                int i = threadIdx.x + offset;
                if (i >= H * cols)
                    continue;
                int row = i / cols, col = i % cols;
                int rank = partial ? blockIdx.y : col / vectors;
                auto in = reinterpret_cast<const uint4 *>(model.x) +
                          (row < model.rows ? row : 0) * (Width / 8) +
                          (rank * phases + phase) * vectors + col % vectors;
                U dst = __cvta_generic_to_shared(stash + (m * H + row) * pitch + 4 * col);
                asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(dst), "l"(in)
                             : "memory");
            }
            if constexpr (H * cols > warps * 32 * 2)
                asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }

    __device__ static __forceinline__ void body(const Problem &p, Data s) {
        extern __shared__ float reduction[];
        U *block = reinterpret_cast<U *>(reduction), *tab = align_table(block),
          *stash = block + tables;
        int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        int stripe = blockIdx.x * Stripes + warp / ranks;
        int rank = partial ? blockIdx.y : warp % ranks;
        bool active = stripe < p.n / 16;
        stage_tables(s, tab);
        Acc acc[models] = {};
#pragma unroll 1
        for (int phase = 0; phase < phases; ++phase) {
            if (phase)
                __syncthreads();
            stage_x(p, stash, phase);
            wait_for_input();
            __syncthreads();
            if (!active)
                continue;
            int start = stripe * (Width / 32) + rank * step + phase * count;
#pragma unroll 1
            for (int tile = 0; tile < count; tile += span) {
                int i = start + tile;
                int pos = (warp % ranks) * count + tile;
                U hdr[V];
#pragma unroll
                for (int g = 0; g < V; ++g)
                    hdr[g] = __ldcs(s.stream[g].directory + (i & ~31) + lane);
                U repairs = repair_mask<Eight>(hdr);
                Tile<V, Eight> a, b;
                a.issue(p, s, i, lane, hdr);
#pragma unroll 1
                for (int j = 1; j < span - 1; j += 2) {
                    b.issue(p, s, i + j, lane, hdr);
                    a.template consume<Base, H, pitch>(p, s, stash, pos + j - 1, tab, lane, acc,
                                                       hdr, i + j - 1, repairs);
                    a.issue(p, s, i + j + 1, lane, hdr);
                    b.template consume<Base, H, pitch>(p, s, stash, pos + j, tab, lane, acc, hdr,
                                                       i + j, repairs);
                }
                b.issue(p, s, i + span - 1, lane, hdr);
                a.template consume<Base, H, pitch>(p, s, stash, pos + span - 2, tab, lane, acc, hdr,
                                                   i + span - 2, repairs);
                b.template consume<Base, H, pitch>(p, s, stash, pos + span - 1, tab, lane, acc, hdr,
                                                   i + span - 1, repairs);
            }
        }
        if constexpr (ranks > 1) {
            // Tail warps participate in both barriers. Their zero sums are
            // private to invalid stripes and valid_store masks final writes.
            __syncthreads();
            valid_store<models, H, Split, 0, Stripes>(p, stripe, acc);
        } else if (active) {
#pragma unroll
            for (int g = 0; g < models; ++g) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int row = (lane % 4) * 2 + j % 2;
                    if (row >= p.models[g].rows)
                        continue;
                    int at = row * p.n + stripe * 16 + lane / 4 + (j / 2) * 8;
                    if constexpr (partial)
                        p.partial[(rank * models + g) * H * p.n + at] = acc[g].v[j];
                    else
                        put(p.models[g].y, at, acc[g].v[j]);
                }
            }
        }
    }
};

template <int K, int H, int Split> __global__ void reduce(Problem p) {
    int g = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.models[g].rows * p.n)
        return;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < Split; ++s)
        sum += p.partial[(s * K + g) * H * p.n + i];
    put(p.models[g].y, i, sum);
}

template <int Base, int H, int Width, int Split, int Stripes, int Reg, int Eight, int V>
int launch(const Problem &p, const View<V> &s, cudaStream_t st, int *plan) {
    using T = ShapeC<V, Base, H, Width, Split, Stripes, Eight>;
    static_assert(((T::warps + 3) / 4) * ((Reg + 7) / 8) <= 64);
    if (plan) {
        plan[0] = Split;
        plan[1] = T::partial ? 2 : 0;
        plan[2] = T::bytes;
        return 0;
    }
    if constexpr (T::partial)
        if (!p.partial)
            return -3;
    if constexpr (T::bytes > 48 * 1024) {
        static const auto rc = cudaFuncSetAttribute(
            product<T, Reg>, cudaFuncAttributeMaxDynamicSharedMemorySize, T::bytes);
        if (rc != cudaSuccess)
            return rc;
    }
    int blocks = (p.n / 16 + Stripes - 1) / Stripes;
    product<T, Reg><<<dim3(blocks, T::partial ? Split : 1), 32 * T::warps, T::bytes, st>>>(p, s);
    if constexpr (T::partial) {
        if (auto rc = cudaGetLastError())
            return rc;
        reduce<T::models, H, Split><<<dim3(p.n * H / 128, T::models), 128, 0, st>>>(p);
    }
    return cudaGetLastError();
}

template <int Base, int H, int Eight, int V>
int select(const Problem &p, const View<V> &s, cudaStream_t st, int *plan) {
    if (p.d == 12288) {
        if constexpr (V <= 2)
            return launch<Base, H, 12288, 6, 16, 128, Eight>(p, s, st, plan);
        else
            return launch<Base, H, 12288, 6, 10, 168, Eight>(p, s, st, plan);
    }
    if (p.n == 24576) {
        if constexpr (V <= 2)
            return launch<Base, H, 4096, 1, 16, 128, Eight>(p, s, st, plan);
        else
            return launch<Base, H, 4096, 1, 10, 168, Eight>(p, s, st, plan);
    }
    if constexpr (V <= 2)
        return launch<Base, H, 4096, 4, 4, 128, Eight>(p, s, st, plan);
    else
        return launch<Base, H, 4096, 4, 3, 168, Eight>(p, s, st, plan);
}

template <int Base, int V> View<V> view_of(const Problem &p) {
    View<V> s;
    for (int i = 0; i < V; ++i) {
        const auto &model = p.models[Base + i];
        int slots = (model.offset & 1) ? 256 : 128;
        auto body = model.delta + 128 + 16 * slots;
        auto high = body + p.n * p.d / 2;
        auto directory = high + (slots == 256 ? p.n * p.d / 16 : 0);
        s.stream[i] = {{reinterpret_cast<const U *>(body), reinterpret_cast<const U *>(directory),
                        reinterpret_cast<const uint4 *>(model.delta + 128), high,
                        reinterpret_cast<const U *>(model.delta)},
                       slots,
                       (model.offset == 9 || model.offset == 73)   ? 128
                       : model.offset == 72 || model.offset == 169 ? 96
                                                                   : 64};
    }
    return s;
}

template <int Base, int V, int Eight>
int execute(const Problem &p, int h, cudaStream_t st, int *plan) {
    auto s = view_of<Base, V>(p);
    switch (h) {
    case 0:
        if (plan)
            return -4;
        restore<V, Base, Eight>
            <<<p.n * p.d / 2048, 128, (V * 1024 + (4 * (Eight < 0 ? 1 : V) + 1) * 256) * 4, st>>>(
                p, s);
        return cudaGetLastError();
    case 1:
        return select<Base, 1, Eight>(p, s, st, plan);
    case 2:
        return select<Base, 2, Eight>(p, s, st, plan);
    case 4:
        return select<Base, 4, Eight>(p, s, st, plan);
    case 8:
        return select<Base, 8, Eight>(p, s, st, plan);
    default:
        return -4;
    }
}

// There are V+1 possible width counts. Sort descriptors once on the host,
// keeping delta, X, Y and row count together. No device writes take place.
template <int Base, int V>
int dispatch(const Problem &p, int h, cudaStream_t st, int *plan, int tag) {
    if constexpr (V > 1) {
        if (tag == 1 || tag == 2) {
            int narrow = 0;
            bool long_packets = false;
            for (int j = Base; j < V + Base; ++j) {
                int code = p.models[j].offset;
                if (code == 8 || (code == 9 && tag == 1))
                    return execute<Base, V, -1>(p, h, st, plan);
                long_packets |= (code == 9);
                narrow += !(p.models[j].offset & 1);
            }
            Problem ordered = p;
            int lo = Base, hi = Base + narrow;
            for (int j = Base; j < V + Base; ++j)
                ordered.models[p.models[j].offset & 1 ? hi++ : lo++] = p.models[j];
            if (long_packets) {
                switch (narrow) {
                case 0:
                    return execute<Base, V, extended>(ordered, h, st, plan);
                case 1:
                    return execute<Base, V, extended + 1>(ordered, h, st, plan);
                case 2:
                    if constexpr (V >= 3)
                        return execute<Base, V, extended + 2>(ordered, h, st, plan);
                    break;
                case 3:
                    if constexpr (V >= 4)
                        return execute<Base, V, extended + 3>(ordered, h, st, plan);
                    break;
                }
            }
            switch (narrow) {
            case 0:
                return execute<Base, V, 0>(ordered, h, st, plan);
            case 1:
                return execute<Base, V, 1>(ordered, h, st, plan);
            case 2:
                return execute<Base, V, 2>(ordered, h, st, plan);
            case 3:
                if constexpr (V >= 3)
                    return execute<Base, V, 3>(ordered, h, st, plan);
                break;
            case 4:
                if constexpr (V >= 4)
                    return execute<Base, V, 4>(ordered, h, st, plan);
                break;
            }
        }
    }
    return execute<Base, V, -1>(p, h, st, plan);
}

#ifndef GS_MULTI_SWEEP
extern "C" int pd_run(const Problem *q, int tag, int h, cudaStream_t st, int *plan) {
    if (!q || !q->root || tag < 0 || tag > 2)
        return -1;
    const auto &p = *q;
    if (!((p.d == 4096 && (p.n == 4096 || p.n == 6144 || p.n == 24576)) ||
          (p.d == 12288 && p.n == 4096)))
        return -1;
    if ((p.order != 0 && p.order != 1) || p.k < 2 || p.k > 4 + p.order)
        return -1;
    if (h != 0 && h != 1 && h != 2 && h != 4 && h != 8)
        return -4;
    for (int i = 0; i < p.k; ++i) {
        const auto &m = p.models[i];
        if (i < p.order) {
            if (m.delta || m.offset != 0)
                return -1;
        } else {
            if (!m.delta)
                return -1;
            switch (m.offset) {
            case 8:
            case 9:
            case 72:
            case 73:
            case 136:
            case 137:
            case 169:
                break;
            default:
                return -1;
            }
        }
        if (!plan && (!m.y || (h && !m.x)))
            return -2;
        if (h && (m.rows < 1 || m.rows > h))
            return -2;
    }
    if (p.order) {
        switch (p.k) {
        case 2:
            return dispatch<1, 1>(p, h, st, plan, tag);
        case 3:
            return dispatch<1, 2>(p, h, st, plan, tag);
        case 4:
            return dispatch<1, 3>(p, h, st, plan, tag);
        case 5:
            return dispatch<1, 4>(p, h, st, plan, tag);
        }
    } else {
        switch (p.k) {
        case 2:
            return dispatch<0, 2>(p, h, st, plan, tag);
        case 3:
            return dispatch<0, 3>(p, h, st, plan, tag);
        case 4:
            return dispatch<0, 4>(p, h, st, plan, tag);
        }
    }
    return -1;
}
#endif
} // namespace gs::joint::multi
