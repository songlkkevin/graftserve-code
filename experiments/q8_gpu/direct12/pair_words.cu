// The uncompressed comparison is separate. Here every matrix uses a
// Direct12 root, or alternates a BF16 tile and a Direct12 tile.
#define GS_MULTI_SWEEP
#include "../multi/multi.cu"
#include "../multi/u8.cuh"

namespace gs::joint::multi {
// The two builds share the vectorized loads. Only the regular Gate/Up
// pool has a different physical order in the cyclic build.
#ifdef GS_CYCLIC_WORDS
constexpr bool cyclic_build = true;
#else
constexpr bool cyclic_build = false;
#endif
enum WordFlags {
    Eager = 1,
    Prime = 2,
    Unroll = 4,
    Reverse = 8,
    Next = 16,
    Separate = 32,
    NoCache = 64,
    HintOff = 256,
    PrimeLate = 512,
    Independent = 2048,
    DirectX = 4096
};

template <int H, int Width, int Split, int Stripes, int Cap, bool Mixed, bool Zip, int Depth, int F>
struct Words {
#ifdef GS_CYCLIC_WORDS
    using Arg = const Problem &;
    using Data = const U *;
#else
    using Arg = Problem;
    using Data = int;
#endif
    using X = ShapeC<1, 1, H ? H : 1, Width, Split, Stripes, -1>;
    static constexpr int K = 2;
    static constexpr int steps = X::count;
    static constexpr int xwords = F & DirectX ? 0 : K * H * X::pitch;
    static constexpr int words = 4 * Cap * (X::partial ? X::warps : 1);
    static constexpr int bytes = 4 * (words + (xwords > X::sums ? xwords : X::sums));
    static constexpr bool shifted = Cap == 4096;
    static constexpr U bias = shifted ? 0x36363636u : 0x37373737u;
    static_assert(steps >= Depth && bytes <= 227 * 1024 && X::phases == 1);
    template <class T> __device__ static __forceinline__ T read(const T *addr) {
        return F & NoCache ? __ldcs(addr) : __ldg(addr);
    }
    struct Word {
        uint4 lo;
        uint2 hi;
        uint2 mid;
        uint4 tag;
        __device__ __forceinline__ void stream(const Problem &p, int j, int lane) {
            auto s = p.models[1].delta + 128;
            if constexpr (Zip)
                tag = read(reinterpret_cast<const uint4 *>(s) + 32 * j + lane);
            else {
                auto src = reinterpret_cast<const uint2 *>(s) + 64 * j + lane;
                auto a = read(src), b = read(src + 32);
                tag = make_uint4(a.x, a.y, b.x, b.y);
            }
        }
        __device__ __forceinline__ void issue(const Problem &p, int j, int lane) {
            if constexpr (F & Reverse)
                stream(p, j, lane);
            auto s = p.root + (Mixed ? 896 : 768) * j;
            lo = read(reinterpret_cast<const uint4 *>(s) + lane);
            if constexpr (Mixed) {
                mid = read(reinterpret_cast<const uint2 *>(s + 512) + lane);
                hi.y = read(reinterpret_cast<const U *>(s + 768) + lane);
            } else
                hi = read(reinterpret_cast<const uint2 *>(s + 512) + lane);
            if constexpr (!(F & Reverse))
                stream(p, j, lane);
        }
        template <int J> __device__ __forceinline__ Fragment base() const {
            if constexpr (Mixed && !J)
                return {{lo.x, lo.y, lo.z, lo.w}};
            extern __shared__ float reduction[];
            auto pool =
                reinterpret_cast<uint4 *>(reduction) + (X::partial ? Cap * (threadIdx.x / 32) : 0);
            uint2 l = Mixed ? mid : J ? make_uint2(lo.z, lo.w) : make_uint2(lo.x, lo.y);
            U h = J ? hi.y : hi.x;
            auto a = assemble_r12(l, (h & 0x87878787u) + bias,
                                  (__funnelshift_r(h, h, 4) & 0x87878787u) + bias);
            U dst = __cvta_generic_to_shared(pool) + l.y;
            asm("{ .reg .pred p; setp.eq.u32 p,%4,0; @p ld.shared.v4.u32 "
                "{%0,%1,%2,%3}, [%5]; }"
                : "+r"(a.p[0]), "+r"(a.p[1]), "+r"(a.p[2]), "+r"(a.p[3])
                : "r"(l.x), "r"(dst)
                : "memory");
            return a;
        }
        template <int J>
        __device__ __forceinline__ Fragment apply(const Problem &p, Fragment a) const {
            auto u = J ? make_uint2(tag.z, tag.w) : make_uint2(tag.x, tag.y);
            return U8Batch<0, 1>::template expand<(F & HintOff) ? PredLoad : 0>(
                p.models[1].delta + 128, u, a);
        }
    };
    __device__ static __forceinline__ uint4 operand(const Problem &p, const U *x, int g, int pos,
                                                    int lane) {
        if constexpr (F & DirectX) {
            auto m = H == 1 ? ((lane / 4) & 1 ? p.models[1] : p.models[0]) : p.models[g];
            int row = (lane / 4) % H;
            auto v = reinterpret_cast<const U *>(m.x) + (row < m.rows ? row : 0) * 2048 + pos * 16 +
                     lane % 4;
            return make_uint4(__ldg(v), __ldg(v + 4), __ldg(v + 8), __ldg(v + 12));
        }
        int row = H == 1 ? (lane & 1) : g * H + lane % H;
        U a = __cvta_generic_to_shared(x + row * X::pitch + pos * 16 + lane / 8 * 4);
        uint4 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(a));
        return v;
    }
    template <bool More>
    __device__ static __forceinline__ void step(Word &t, const Problem &p, const U *x, int j,
                                                int pos, int lane, Acc (&acc)[2]) {
        auto old = t;
        if constexpr (More && (F & Eager))
            t.issue(p, j + Depth, lane);
        auto x0 = operand(p, x, 0, pos, lane);
        auto x1 = H == 1 ? x0 : operand(p, x, 1, pos, lane);
        if constexpr (F & Independent) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                auto value = h ? old.template base<1>() : old.template base<0>();
                acc[0].mma(value, h ? x0.z : x0.x, h ? x0.w : x0.y);
                auto decoded =
                    h ? old.template apply<1>(p, value) : old.template apply<0>(p, value);
                if constexpr (More && !(F & Eager))
                    if (h)
                        t.issue(p, j + Depth, lane);
                acc[1].mma(decoded, h ? x1.z : x1.x, h ? x1.w : x1.y);
            }
            return;
        }
        auto a = old.template base<0>(), b = old.template base<1>();
        if constexpr (!(F & Next)) {
            acc[0].mma(a, x0.x, x0.y);
            acc[0].mma(b, x0.z, x0.w);
        }
        auto f = old.template apply<0>(p, a);
        if constexpr (F & Separate)
            acc[1].mma(f, x1.x, x1.y);
        auto g = old.template apply<1>(p, b);
        if constexpr (F & Next) {
            acc[0].mma(a, x0.x, x0.y);
            acc[0].mma(b, x0.z, x0.w);
        }
        if constexpr (More && !(F & Eager))
            t.issue(p, j + Depth, lane);
        if constexpr (!(F & Separate))
            acc[1].mma(f, x1.x, x1.y);
        acc[1].mma(g, x1.z, x1.w);
    }
    __device__ static __forceinline__ void run(Word (&q)[Depth], const Problem &p, const U *x,
                                               int first, int pos, int lane, Acc (&acc)[2]) {
        constexpr int u = Depth * ((F & Unroll) ? 2 : 1), reg = (steps - Depth) / u * u;
#pragma unroll 1
        for (int j = 0; j < reg; j += u) {
#pragma unroll
            for (int k = 0; k < u; ++k)
                step<true>(q[k % Depth], p, x, first + j + k, pos + j + k, lane, acc);
        }
#pragma unroll
        for (int j = reg; j < steps - Depth; ++j)
            step<true>(q[j % Depth], p, x, first + j, pos + j, lane, acc);
#pragma unroll
        for (int j = steps - Depth; j < steps; ++j)
            step<false>(q[j % Depth], p, x, first + j, pos + j, lane, acc);
    }
    __device__ static __forceinline__ void write(const Problem &p, int stripe, Acc (&acc)[2]) {
        // Keep model indices static: a dynamic p.models[g] in the epilogue
        // can force the whole descriptor into thread-local memory.
        extern __shared__ float reduction[];
        constexpr int count = 16 * H;
        static_assert((Split == 8 || Split == 4) && count <= Split * 32);
        int lane = threadIdx.x % 32, rank = (threadIdx.x / 32) % Split;
        int tid = rank * 32 + lane;
        auto tile_sum = reduction + (threadIdx.x / (32 * Split)) * 2 * count * Split;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            auto buf = tile_sum + (rank * 2 + g) * count;
            if constexpr (H == 1) {
                if (lane % 4 == 0) {
                    buf[lane / 4] = acc[g].v[0];
                    buf[8 + lane / 4] = acc[g].v[2];
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int col = lane % 4 * 2 + j % 2;
                    int row = lane / 4 + (j / 2) * 8;
                    if (col < H)
                        buf[swizzle(col * 16 + row)] = acc[g].v[j];
                }
            }
        }
        __syncthreads();
        if (tid < count && stripe < p.n / 16) {
            int ix = H == 1 ? tid : swizzle(tid);
            float a = 0, b = 0;
#pragma unroll
            for (int k = 0; k < Split; ++k) {
                a += tile_sum[(2 * k) * count + ix];
                b += tile_sum[(2 * k + 1) * count + ix];
            }
            int idx = tid / 16 * p.n + stripe * 16 + tid % 16;
            if (tid / 16 < p.models[0].rows)
                put(p.models[0].y, idx, a);
            if (tid / 16 < p.models[1].rows)
                put(p.models[1].y, idx, b);
        }
    }
    static constexpr bool cycle = cyclic_build && Width == 4096 && Cap == 512 && Stripes == 20;

    __device__ static __forceinline__ void stage_literals(const Problem &p, const U *index,
                                                          int warp, int lane) {
        extern __shared__ float reduction[];
        U group = X::partial ? (blockIdx.x * X::warps + warp) * Split + blockIdx.y : blockIdx.x;
        U begin = __ldg(index + group), end = __ldg(index + group + 1);
        int rel = X::partial ? lane : threadIdx.x;
        constexpr int stride = X::partial ? 32 : X::warps * 32;
        auto slab = reinterpret_cast<uint4 *>(reduction) + (X::partial ? Cap * warp : 0);
#pragma unroll
        for (int j = 0; j < Cap; j += stride) {
            U at = begin + rel + j;
            if (at >= end)
                continue;
            auto src = reinterpret_cast<const uint4 *>(p.root) + at;
            U dst = __cvta_generic_to_shared(slab + (cycle ? rel + j : (at & (Cap - 1))));
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(dst), "l"(src) : "memory");
        }
        if constexpr (Cap > stride)
            asm volatile("cp.async.commit_group;" ::: "memory");
    }

    __device__ static __forceinline__ void finish(const Problem &p, int stripe, int rank, int lane,
                                                  bool valid, Acc (&acc)[2]) {
        if constexpr (X::ranks > 1) {
            if constexpr (H == 1) {
                acc[1].v[0] = acc[1].v[1];
                acc[1].v[2] = acc[1].v[3];
            }
            __syncthreads();
            if constexpr (!cyclic_build || shifted)
                valid_store<2, H, Split, 0, Stripes>(p, stripe, acc);
            else
                write(p, stripe, acc);
        } else if constexpr (cyclic_build && H == 1) {
            if (valid && lane % 4 == 0) {
                int at = stripe * 16 + lane / 4;
                if constexpr (X::partial) {
                    auto ptr = p.partial + rank * 2 * p.n + at;
                    ptr[0] = acc[0].v[0];
                    ptr[8] = acc[0].v[2];
                    ptr[p.n] = acc[1].v[1];
                    ptr[p.n + 8] = acc[1].v[3];
                } else {
                    put(p.models[0].y, at, acc[0].v[0]);
                    put(p.models[0].y, at + 8, acc[0].v[2]);
                    put(p.models[1].y, at, acc[1].v[1]);
                    put(p.models[1].y, at + 8, acc[1].v[3]);
                }
            }
        } else if (valid) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int col = lane % 4 * 2 + j % 2;
                    if (H == 1 ? col != g : col >= p.models[g].rows)
                        continue;
                    int at = (H == 1 ? 0 : col * p.n) + stripe * 16 + lane / 4 + j / 2 * 8;
                    if constexpr (X::partial)
                        p.partial[(rank * 2 + g) * H * p.n + at] = acc[g].v[j];
                    else
                        put(p.models[g].y, at, acc[g].v[j]);
                }
            }
        }
    }
    __device__ static __forceinline__ void body(Arg p, Data root_index) {
        extern __shared__ float reduction[];
        int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        int stripe = cycle ? blockIdx.x + 77 * warp : blockIdx.x * Stripes + warp / X::ranks;
        // Only the 77-CTA Gate/Up grid has enough work to overlap
        // the first 24 packets of the delta with activation staging.
        if constexpr (cycle && H)
            if (stripe < p.n / 16 && lane == 1) {
                auto t = p.models[1].delta + 128 + stripe * 65536;
                asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(t), "r"(24 * 512)
                             : "memory");
            }
        int rank = X::partial ? blockIdx.y : warp % X::ranks;
        bool valid = stripe < p.n / 16;
        int first = stripe * (Width / 32) + rank * steps;

#ifdef GS_CYCLIC_WORDS
        auto index = root_index;
#else
        auto index = reinterpret_cast<const U *>(p.root);
        p.root += X::partial ? 6272 : shifted ? 1280 : 384;
#endif
        U *x = reinterpret_cast<U *>(reduction) + words;
        Word q[Depth];
        if constexpr (H && (F & Prime) && !(F & PrimeLate)) {
#pragma unroll
            for (int j = 0; j < Depth; ++j)
                if (valid)
                    q[j].issue(p, first + j, lane);
        }
        stage_literals(p, index, warp, lane);
        if constexpr (H && !(F & DirectX))
            X::stage_x(p, x, 0);
        if constexpr (H && (F & PrimeLate)) {
#pragma unroll
            for (int j = 0; j < Depth; ++j)
                if (valid)
                    q[j].issue(p, first + j, lane);
        }
        wait_for_input();
        __syncthreads();
        if constexpr (!H) {
            if (!valid)
                return;
#pragma unroll 1
            for (int j = 0; j < steps; ++j) {
                Word t;
                t.issue(p, first + j, lane);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    auto r = k ? t.template base<1>() : t.template base<0>();
                    auto f = k ? t.template apply<1>(p, r) : t.template apply<0>(p, r);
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
            if (valid) {
                if constexpr (!(F & (Prime | PrimeLate))) {
#pragma unroll
                    for (int j = 0; j < Depth; ++j)
                        q[j].issue(p, first + j, lane);
                }
                run(q, p, x, first, (warp % X::ranks) * steps, lane, acc);
            }
            finish(p, stripe, rank, lane, valid, acc);
        }
    }
};
template <int H, int Width, int Split, int Stripes, int Cap, bool Mixed, bool Zip, int Depth, int F>
int launch_words(const Problem &p, cudaStream_t st, int *plan) {
    using T = Words<H, Width, Split, Stripes, Cap, Mixed, Zip, Depth, F>;
    constexpr int Reg = T::X::warps > 24    ? 64
                        : T::X::warps > 20  ? 80
                        : T::X::warps > 16  ? 96
                        : T::X::warps == 16 ? 128
                                            : 96;
    using X = typename T::X;
    static_assert(((X::warps + 3) / 4) * ((Reg + 7) / 8) <= 64);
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
            product<T, Reg>, cudaFuncAttributeMaxDynamicSharedMemorySize, T::bytes);
        if (rc != cudaSuccess)
            return rc;
    }
    int blocks = (p.n / 16 + Stripes - 1) / Stripes;
#ifdef GS_CYCLIC_WORDS
    Problem arg = p;
    arg.root += X::partial ? 6272 : T::shifted ? 1280 : 384;
    product<T, Reg><<<dim3(blocks, X::partial ? Split : 1), X::warps * 32, T::bytes, st>>>(
        arg, reinterpret_cast<const U *>(p.root));
#else
    product<T, Reg><<<dim3(blocks, X::partial ? Split : 1), X::warps * 32, T::bytes, st>>>(p, 0);
#endif
    if constexpr (H && X::partial) {
        if (auto rc = cudaGetLastError())
            return rc;
        reduce<T::K, H, Split><<<dim3(p.n * H / 128, T::K), 128, 0, st>>>(p);
    }
    return cudaGetLastError();
}

#ifdef GS_CYCLIC_WORDS
template <int H> int serve(const Problem &p, int mode, cudaStream_t st, int *plan) {
    if (p.d == 12288 && p.n == 4096) {
        if (mode == 0)
            return launch_words<H, 12288, 6, 20, 32, false, true, 4, NoCache>(p, st, plan);
        if (mode == 1)
            return launch_words<H, 12288, 6, 20, 256, false, true, 4, NoCache>(p, st, plan);
        return -1;
    }
    if (p.d != 4096)
        return -1;
    constexpr int T = H ? 8 : 0;
    if (p.n == 24576) {
        if (mode == 0)
            return launch_words<T, 4096, 1, 20, 512, false, true, 4, NoCache | Next>(p, st, plan);
        if (mode == 1)
            return launch_words<T, 4096, 1, 20, 1024, false, true, 4, NoCache | Next>(p, st, plan);
        if (mode == 2)
            return launch_words<T, 4096, 4, 5, 4096, false, true, 4, NoCache>(p, st, plan);
    }
    if (p.n == 6144) {
        if (mode == 0)
            return launch_words<H, 4096, 4, 5, 128, false, true, (H == 1 ? 4 : 3),
                                NoCache | (H == 1 ? Independent : 0)>(p, st, plan);
        if (mode == 1)
            return launch_words<T, 4096, 4, 5, 256, false, true, 3, NoCache>(p, st, plan);
    }
    if (p.n == 4096 && mode == 0)
        return launch_words<H, 4096, 8, 4, 128, false, true, 2,
                            NoCache | (H == 1 ? (Prime | DirectX) : Independent)>(p, st, plan);
    return -1;
}

#else
// A serving build records the chosen root width and code order once per matrix.
// No scheduling decisions depend on the observed timing, input contents or
// seed.
template <int H, bool Mix, bool Zip>
int reduce_k(const Problem &p, int mode, cudaStream_t st, int *plan) {
    if (mode == 0)
        return launch_words<H, 12288, 6, 20, 32, Mix, Zip, 4, NoCache>(p, st, plan);
    if (mode == 1)
        return launch_words<H, 12288, 6, 20, 256, Mix, Zip, 4, NoCache>(p, st, plan);
    return -1;
}
template <int H, bool Mix, bool Zip>
int inside(const Problem &p, int mode, cudaStream_t st, int *plan) {
    if (p.n == 24576) {
        if (mode == 0)
            return launch_words<H, 4096, 1, 20, 512, Mix, Zip, 4,
                                NoCache | ((Mix || !Zip) ? 0 : Next)>(p, st, plan);
        if (mode == 1)
            return launch_words<H, 4096, 1, 20, 1024, Mix, Zip, 4,
                                NoCache | ((Mix || !Zip) ? 0 : Next)>(p, st, plan);
        if (mode == 2)
            return launch_words<H, 4096, 4, 5, 4096, Mix, Zip, 4, NoCache>(p, st, plan);
    }
    if (p.n == 6144) {
        if (mode == 0)
            return launch_words<H, 4096, 4, 5, 128, Mix, Zip, 4,
                                NoCache | ((Mix || !Zip) ? 0 : Reverse)>(p, st, plan);
        if (mode == 1)
            return launch_words<H, 4096, 4, 5, 256, Mix, Zip, 4,
                                NoCache | ((Mix || !Zip) ? 0 : Reverse)>(p, st, plan);
    }
    if (p.n == 4096 && mode == 0)
        return launch_words<H, 4096, 4, 4, 128, Mix, Zip, ((Mix || !Zip) ? 4 : 3),
                            (NoCache | (Mix || Zip ? Prime : 0))>(p, st, plan);
    return -1;
}
template <bool Mix, bool Zip>
int packed(const Problem &p, int mode, int h, cudaStream_t st, int *plan) {
    if (p.d == 12288 && p.n == 4096) {
        if (!h)
            return reduce_k<0, Mix, Zip>(p, mode, st, plan);
        if (h == 1)
            return reduce_k<1, Mix, Zip>(p, mode, st, plan);
        if (h == 2)
            return reduce_k<2, Mix, Zip>(p, mode, st, plan);
        if (h == 4)
            return reduce_k<4, Mix, Zip>(p, mode, st, plan);
        return reduce_k<8, Mix, Zip>(p, mode, st, plan);
    }
    if (p.d != 4096)
        return -1;
    // Use the H=8 schedule even for a one-token input. stage_x takes row
    // zero for inactive columns and the epilogue writes valid rows only.
    if (!h)
        return inside<0, Mix, Zip>(p, mode, st, plan);
    return inside<8, Mix, Zip>(p, mode, st, plan);
}

#endif
#ifdef GS_COMPACT_WORDS
#include "compact.cuh"
constexpr int max_tag = 21;
#elif defined(GS_CYCLIC_WORDS)
template <int H> int compact_dispatch(const Problem &p, int tag, cudaStream_t st, int *plan) {
    return serve<H>(p, tag & 3, st, plan);
}
constexpr int max_tag = 10;
#else
constexpr int max_tag = 15;
#endif
#ifndef GS_WORDS_LIBRARY
extern "C" int pd_run(const Problem *p, int tag, int h, cudaStream_t st, int *plan) {
    if (!p || p->k != 2 || !p->root || p->models[0].delta || !p->models[1].delta ||
        tag < (cyclic_build ? 8 : 0) || tag > max_tag)
        return -1;
    if ((h != 0 && h != 1 && h != 2 && h != 4 && h != 8) || (!h && plan))
        return -4;
    for (int i = 0; i < 2; ++i) {
        const auto &m = p->models[i];
        if (!plan && (!m.y || (h && !m.x)))
            return -2;
        if (h && (m.rows < 1 || m.rows > h))
            return -2;
    }

#ifdef GS_CYCLIC_WORDS
    switch (h) {
    case 0:
        return compact_dispatch<0>(*p, tag, st, plan);
    case 1:
        return compact_dispatch<1>(*p, tag, st, plan);
    case 2:
        return compact_dispatch<2>(*p, tag, st, plan);
    case 4:
        return compact_dispatch<4>(*p, tag, st, plan);
    case 8:
        return compact_dispatch<8>(*p, tag, st, plan);
    default:
        return -4;
    }

#else
    switch (tag >> 2) {
    case 0:
        return packed<false, false>(*p, tag & 3, h, st, plan);
    case 1:
        return packed<true, false>(*p, tag & 3, h, st, plan);
    case 2:
        return packed<false, true>(*p, tag & 3, h, st, plan);
    case 3:
        return packed<true, true>(*p, tag & 3, h, st, plan);
    }
    return -1;

#endif
}
#endif // GS_WORDS_LIBRARY
} // namespace gs::joint::multi
