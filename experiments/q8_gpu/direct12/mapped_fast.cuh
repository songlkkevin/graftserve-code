// Descriptors are ordered as 8-bit mapped, 9-bit mapped, then 9-bit native C.
// This does not change any packed bytes or user-visible input/output order.
// Use independent private slots per warp and stream so one pair of warp
// barriers covers the whole packet, including dense and extended repairs.
#include "flat.cuh"
template <int Base, int V, int H, int Width, int Split, int Stripes, int Cap, int Eight,
          int Native = 0, bool Large = false>
struct MappedSet {
    using Common = Subsets<Base, V, H, Width, Split, Stripes, Cap, 1, 0>;
    using Root = typename Common::Root;
    static constexpr int K = Base + V;
    static constexpr int mapped = V - Native;
    static constexpr int pages = Native * (1024 + 256 * Root::X::warps);
    static constexpr int tables = 512 + pages + 256 * (2 * mapped - Eight) * Root::X::warps;
    // Native C forms addresses by byte permutation, so its pages precede
    // the single-table data and must have index < 128.
    static_assert(!Native || 4 * (Root::words + 512 + pages) <= 128 * 1024);
    static_assert(!Large || Native == 0);
    static_assert(Native >= 0 && Native <= V && Eight <= mapped);
    static constexpr int words = Root::words + tables;
    static constexpr bool gate = Cap == 512;
    static constexpr bool double_x = !Native && gate && H == 8 && V == 3;
    static constexpr bool overlap = H == 8 && V == 4;
    static constexpr bool loop2 = !overlap;
    static constexpr bool l1 = loop2 && (H != 1 || V != 3);
    using X = ShapeC<V, Base, H, Width, Split, Stripes, -1, words, false, double_x>;
    static constexpr int bytes = X::bytes;
    static_assert(H > 0 && V >= 2 && Eight >= 0 && Eight <= V);
    static_assert(X::warps == Root::X::warps);
    struct Data {
        const U *index;
        View<V> view;
    };
    __device__ __forceinline__ static U *addr(U *table, int g) {
        if (g >= mapped)
            return table + Native * 1024 + 256 * ((threadIdx.x / 32) * Native + (g - mapped));
        table += pages;
        int n = g < Eight ? 256 : 512;
        return table + 256 * Root::X::warps * (g + (g < Eight ? 0 : g - Eight)) +
               (threadIdx.x / 32) * n;
    }
    __device__ __forceinline__ static void stage(const View<V> &s, U *table, int lane) {
#pragma unroll
        for (int g = 0; g < Native; g++) {
            if (threadIdx.x < 256) {
                U dst = __cvta_generic_to_shared(reinterpret_cast<uint4 *>(table) + 256 * g +
                                                 threadIdx.x);
                asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(dst),
                             "l"(s.stream[mapped + g].lut + threadIdx.x)
                             : "memory");
            }
        }
#pragma unroll
        for (int g = 0; g < mapped; g++) {
            U *tab = addr(table, g);
#pragma unroll
            for (int k = 0; k < (g < Eight ? 40 : 104); k += 32) {
                if (lane + k >= (g < Eight ? 40 : 104))
                    continue;
                U dst = __cvta_generic_to_shared(reinterpret_cast<uint4 *>(tab) + k + lane);
                asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(dst),
                             "l"(s.stream[g].lut + k + lane)
                             : "memory");
            }
        }
    }
    template <class T> static __device__ __forceinline__ T read(const T *p) {
        return l1 ? __ldg(p) : __ldcs(p);
    }
    struct Packet {
        uint4 lo;
        uint2 hi;
        Delta data[V];
        __device__ __forceinline__ void ids(const View<V> &s, int g, int i, int lane) {
            const auto &t = s.stream[g];
            auto &d = data[g];
            if (g >= mapped) {
                auto ptr = t.ids + 64 * i + lane;
                d.ids = make_uint2(read(ptr), read(ptr + 32));
            } else
                d.ids = read(reinterpret_cast<const uint2 *>(t.ids) + 32 * i + lane);
            if (g >= Eight)
                d.extra = read(t.high + i * 32 + lane);
        }
        __device__ __forceinline__ void get(const View<V> &s, int g, int i, int lane, U h) {
            ids(s, g, i, lane);
            suffix(s, g, i, lane, h);
        }
        __device__ __forceinline__ void suffix(const View<V> &s, int g, int i, int lane, U h) {
            const auto &t = s.stream[g];
            auto &d = data[g];
            U offset;
            asm("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;" : "=r"(offset) : "r"(h), "r"(i));
            if (g >= mapped) {
                d.flags = offset;
                offset &= 0x3fffffffu;
                // The native stream has a 256-byte left guard. Unused
                // leading short entries are never referenced by a valid ID.
                d.hi = __ldg(t.stream + offset + lane - 64);
            }
            if constexpr (Large) {
                // Only large streams use the two high bits. The lower
                // 30 bits are always a word offset into this matrix.
                d.flags = offset;
                offset &= 0x3fffffffu;
            }
            const auto src = t.stream + offset + lane;
            if (Large && g >= Eight)
                d.hi = __ldg(src - 64);
            else if (g >= Eight && g < mapped && t.limit == 211)
                d.hi = __ldg(reinterpret_cast<const W *>(t.stream + offset) - 96 + lane);
            d.lo = __ldg(src - 32);
            d.literal = __ldg(src);
        }
        __device__ __forceinline__ void readroot(const Problem &p, int i, int lane) {
            auto root = p.root + 768 * i;
            lo = read(reinterpret_cast<const uint4 *>(root) + lane);
            hi = read(reinterpret_cast<const uint2 *>(root + 512) + lane);
        }
        __device__ __forceinline__ void issue(const Problem &p, const View<V> &s, int i, int lane,
                                              const U (&hdr)[V]) {
            readroot(p, i, lane);
#pragma unroll
            for (int g = 0; g < V; g++)
                get(s, g, i, lane, hdr[g]);
        }
        __device__ __forceinline__ void populate(const View<V> &s, U *table, int lane) const {
            __syncwarp();
#pragma unroll
            for (int g = 0; g < V; g++) {
                if (g >= mapped) {
                    using Pair = qscale::CPacket<128, 64, BF16>;
                    auto dst = addr(table, g);
                    const auto &d = data[g];
                    if (d.flags & 0x80000000u) {
                        auto src = s.stream[g].stream + (d.flags & 0x3fffffffu) + lane;
                        dst[lane] = d.literal;
#pragma unroll
                        for (int k = 32; k < 256; k += 32)
                            dst[lane + k] = __ldg(src + k);
                    } else {
                        reinterpret_cast<uint2 *>(dst)[lane] = Pair::unpack2(d.hi);
                        reinterpret_cast<uint2 *>(dst + 64)[lane] = Pair::unpack2(d.lo);
                        dst[128 + lane] = d.literal;
                        if (d.flags & 0x40000000u) {
                            auto src = s.stream[g].stream + (d.flags & 0x3fffffffu) + lane;
#pragma unroll
                            for (int k = 32; k < 128; k += 32)
                                dst[128 + lane + k] = __ldg(src + k);
                        }
                    }
                    continue;
                }
                if (Large && g >= Eight) {
                    const auto &t = s.stream[g];
                    const auto &d = data[g];
                    int raw = t.limit == 215 ? 96 : t.limit == 213 ? 64 : 32;
                    auto dst = addr(table, g) + 512 - raw;
                    if (t.limit >= 213 || (t.limit == 211 && lane >= 16))
                        reinterpret_cast<uint2 *>(dst - 128)[lane] = signed_pairs(d.hi);
                    reinterpret_cast<uint2 *>(dst - 64)[lane] = signed_pairs(d.lo);
                    dst[lane] = d.literal;
                    // Load the extra raw groups only when referenced.
                    auto src = t.stream + (d.flags & 0x3fffffffu);
                    if (t.limit == 215)
                        dst[lane - 160] =
                            signed_pairs(__ldg(reinterpret_cast<const W *>(src) - 160 + lane)).x;
                    if (d.flags & 0x80000000u)
                        dst[lane + 32] = __ldg(src + lane + 32);
                    if (d.flags & 0x40000000u)
                        dst[lane + 64] = __ldg(src + lane + 64);
                    continue;
                }
                auto dst = addr(table, g) + (g < Eight ? 224 : 480);
                reinterpret_cast<uint2 *>(dst - 64)[lane] = signed_pairs(data[g].lo);
                if (g >= Eight && s.stream[g].limit == 211)
                    dst[lane - 96] = signed_pairs(data[g].hi).x;
                dst[lane] = data[g].literal;
            }
            __syncwarp();
        }
        template <int J>
        __device__ __forceinline__ Fragment patch(U *table, int g, Fragment f, U ctx) const {
            auto dst = addr(table, g);
            if (g >= mapped) {
                U origin = __cvta_generic_to_shared(table) >> 10;
                U common = (origin + 4 * (g - mapped)) * 0x01010101u + 0x03020100u;
                U priv = (__cvta_generic_to_shared(dst) >> 10) * 0x01010101u;
                return data[g].template apply<J>(f, ctx, common, priv, true);
            }
            if (g < Eight) {
                FlatPacket<128, 64, 32> t;
                t.code = data[g].ids;
                return t.template apply<J>(dst, nullptr, f);
            } else {
                FlatPacket<256, 64, 32> t;
                t.code = data[g].ids;
                t.extra = data[g].extra;
                return t.template apply<J>(dst, nullptr, f);
            }
        }
        template <int J> __device__ __forceinline__ Fragment root() const {
            typename Root::Word value;
            value.lo = lo;
            value.hi = hi;
            return value.template base<J>();
        }
    };

    // Each MMA covers eight input rows. For short requests, one ldmatrix
    // can feed several models. Accumulation still uses each model's own
    // weight fragments. Restrict this path to the measured single-table cases.
    static constexpr bool pack_rows = !Native && (H == 2 || (H == 4 && V >= 3));
    __device__ static __forceinline__ void align_outputs(Acc (&acc)[K], int lane) {
        if constexpr (pack_rows) {
#pragma unroll
            for (int i = 0; i < K; ++i) {
                // A group of four lanes owns eight columns. The ordinary
                // store path consumes the first H, including partial sums.
                int src = (i * H % 8) / 2 + lane % (H / 2);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i].v[j] = __shfl_sync(0xffffffff, acc[i].v[j], src, 4);
            }
        }
    }
    __device__ static __forceinline__ uint4 operand(const U *x, int g, int pos, int lane) {
        int row = H == 1 ? (lane % 8 < K ? lane % 8 : 0) : g * H + lane % H;
        if constexpr (pack_rows) {
            row = g * H / 8 * 8 + lane % 8;
            if (row >= K * H)
                row = 0;
        }
        U addr = __cvta_generic_to_shared(x + row * X::pitch + pos * 16 + lane / 8 * 4);
        uint4 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(addr));
        return v;
    }
    template <bool More>
    __device__ static __forceinline__ void consume(const Problem &p, Packet &q, const View<V> &s,
                                                   U *table, const U *x, int pos, int lane,
                                                   Acc (&acc)[K], const U (&hdr)[V], int at) {
        auto a = q.template root<0>();
        auto b = q.template root<1>();
        if constexpr (More)
            q.readroot(p, at + 1, lane);
        U ca = Native ? context(a) : 0, cb = Native ? context(b) : 0;
        q.populate(s, table, lane);
        uint4 one;
        if constexpr (H == 1)
            one = operand(x, 0, pos, lane);
#pragma unroll
        for (int i = 0; i < K; ++i) {
            if (pack_rows && i * H % 8 == 0)
                one = operand(x, i, pos, lane);
            auto f = a, t = b;
            if (i >= Base) {
                int g = i - Base;
                f = q.template patch<0>(table, g, f, ca);
                t = q.template patch<1>(table, g, t, cb);
                if constexpr (More)
                    q.get(s, g, at + 1, lane, hdr[g]);
            }
            auto act = H == 1 || pack_rows ? one : operand(x, i, pos, lane);
            acc[i].mma(f, act.x, act.y);
            acc[i].mma(t, act.z, act.w);
        }
    }
    __device__ static __forceinline__ void body(const Problem &p, const Data data) {
        extern __shared__ float reduction[];
        int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        int stripe = Root::cycle ? blockIdx.x + 77 * warp : blockIdx.x * Stripes + warp / X::ranks;
        int rank = X::partial ? blockIdx.y : warp % X::ranks;
        bool valid = stripe < p.n / 16;
        auto block = reinterpret_cast<U *>(reduction);
        auto start = block + Root::words;
        auto table = start + ((-__cvta_generic_to_shared(start)) & 2047u) / 4;
        auto buffer = block + words;
        const auto &s = data.view;
        Root::stage_literals(p, data.index, warp, lane);
        stage(s, table, lane);
        asm volatile("cp.async.commit_group;" ::: "memory");
        Acc acc[K] = {};
        if constexpr (double_x)
            X::stage_x(p, buffer, 0);
#pragma unroll 1
        for (int phase = 0; phase < X::phases; ++phase) {
            U *x = buffer + (double_x ? (phase % 2) * X::slab : 0);
            if constexpr (!double_x) {
                if (phase)
                    __syncthreads();
                X::stage_x(p, x, phase);
            }
            int begin = rank * X::step + phase * X::count;
            int first = stripe * (Width / 32) + begin;
            Packet q;
            U firsthdr[V];
            auto fetch = [&](U(&hdr)[V], int i) {
#pragma unroll
                for (int g = 0; g < V; g++)
                    hdr[g] = read(s.stream[g].directory + ((first + i) & ~31) + lane);
            };
            if constexpr (overlap)
                if (valid)
                    fetch(firsthdr, 0);
            wait_for_input();
            __syncthreads();
            if constexpr (double_x)
                if (phase + 1 < X::phases)
                    X::stage_x(p, buffer + ((phase + 1) % 2) * X::slab, phase + 1);
            if (!valid)
                continue;
            if constexpr (overlap)
                q.issue(p, s, first, lane, firsthdr);
            int pos = (warp % X::ranks) * X::count;
#pragma unroll 1
            for (int i = 0; i < X::count; i += X::span) {
                U hdr[V];
                if constexpr (overlap) {
#pragma unroll
                    for (int g = 0; g < V; g++)
                        hdr[g] = firsthdr[g];
                    if (i + X::span < X::count)
                        fetch(firsthdr, i + X::span);
                } else {
                    fetch(hdr, i);
                    q.issue(p, s, first + i, lane, hdr);
                }
                auto step = [&](int j) {
                    consume<true>(p, q, s, table, x, pos + j, lane, acc, hdr, first + j);
                };
                if constexpr (loop2) {
#pragma unroll 1
                    for (int j = i; j < i + X::span - 2; j += 2) {
                        step(j);
                        step(j + 1);
                    }
                    step(i + X::span - 2);
                } else {
#pragma unroll 1
                    for (int j = i; j < i + X::span - 1; j++)
                        step(j);
                }
                int k = i + X::span - 1;
                if (overlap && i + X::span < X::count)
                    consume<true>(p, q, s, table, x, pos + k, lane, acc, firsthdr, first + k);
                else
                    consume<false>(p, q, s, table, x, pos + k, lane, acc, hdr, first + k);
            }
        }
        align_outputs(acc, lane);
        Common::store(p, stripe, rank, lane, valid, acc);
    }
};

// ContextSet handles special root directories, 8-bit native C and more
// than two native streams. Do not form a specialization for an unknown tag.
constexpr int no_specialization = -100;

template <int B, int V, int H, int D, int Split, int Stripes, int Cap, int Native, bool Large,
          int Eight = 0>
int by_width(const Problem &p, int count, cudaStream_t st, int *plan) {
    if (count == Eight) {
        using T = MappedSet<B, V, H, D, Split, Stripes, Cap, Eight, Native, Large>;
        return launch_context<B, V, H, D, Split, Stripes, Cap, T>(p, st, plan);
    }
    if constexpr (Eight + (Large ? 1 : 0) < V - Native)
        return by_width<B, V, H, D, Split, Stripes, Cap, Native, Large, Eight + 1>(p, count, st,
                                                                                   plan);
    return no_specialization;
}
template <int B, int V, int H, int Native, bool Large = false>
int mapped_shape(const Problem &p, int count, cudaStream_t st, int *plan) {
    if (p.d == 4096) {
        if (p.n == 6144)
            return by_width<B, V, H, 4096, 4, 5, 128, Native, Large>(p, count, st, plan);
        if (p.n == 4096)
            return by_width<B, V, H, 4096, 4, 4, 128, Native, Large>(p, count, st, plan);
        if (p.n == 24576)
            return by_width<B, V, H, 4096, 1, 20, 512, Native, Large>(p, count, st, plan);
    }
    if (p.d == 12288 && p.n == 4096)
        return by_width<B, V, H, 12288, 6, 20, 32, Native, Large>(p, count, st, plan);
    return no_specialization;
}
template <int B, int V, int H> int dispatch_mapped(const Problem &q, cudaStream_t st, int *plan) {
    int count = 0, native = 0;
    bool large = false;
    for (int i = B; i < B + V; i++) {
        int code = q.models[i].offset;
        if (!is_mapped(code)) {
            if (code != 9 && code != 73 && code != 137 && code != 169)
                return no_specialization;
            ++native;
        }
        count += code == 208;
        large |= code == 213 || code == 215;
    }
    Problem p = q;
    int lo = B, hi = B + count, last = B + V - native;
    for (int i = B; i < B + V; i++) {
        auto m = q.models[i];
        p.models[!is_mapped(m.offset) ? last++ : m.offset == 208 ? lo++ : hi++] = m;
    }
    if (large) {
        if (native)
            return no_specialization;
        return mapped_shape<B, V, H, 0, true>(p, count, st, plan);
    }
    if (!native)
        return mapped_shape<B, V, H, 0>(p, count, st, plan);

    if (native == 1)
        return mapped_shape<B, V, H, 1>(p, count, st, plan);
    if (native == 2)
        return mapped_shape<B, V, H, 2>(p, count, st, plan);
    return no_specialization;
}
