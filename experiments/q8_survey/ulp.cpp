// CPU survey of T2, C4 and a fixed primary width with exponent-dependent suffixes.
// Build with -I../../compression for the same ordered BF16 mapping as BFX1.
#include "t2.hpp"
#include <array>
#include <cstring>
#include <numeric>
#include <omp.h>

namespace {
using namespace t2;
using L = uint64_t;
constexpr int contexts = 16, alphabet = 65536, stop = 1024;
constexpr int features = 6, stride = 513;
constexpr U magic = 0x31504c55;

// Identical table fitting and streams for T2 (default), raw modular
// difference + ZigZag (1), and direct XOR (2). Only z and its inverse vary.
#ifndef PREFIX_TRANSFORM
#define PREFIX_TRANSFORM 0
#endif
constexpr int transform = PREFIX_TRANSFORM;
static_assert(transform >= 0 && transform <= 2);
W symbol(W a, W b) {
    if constexpr (transform == 1)
        return zig(W(b - a));
    if constexpr (transform == 2)
        return a ^ b;
    return zig(W(ordered(b) - ordered(a)));
}
W restore(W a, W z) {
    if constexpr (transform == 1)
        return W(a + unzig(z));
    if constexpr (transform == 2)
        return a ^ z;
    return inverse(W(ordered(a) + unzig(z)));
}

int ctx(W x) { return std::clamp(int(x >> 7 & 255) - 110, 0, contexts - 1); }
int align128(int n) { return (n + 127) & ~127; }

struct Hist {
    std::vector<U> by_exp = std::vector<U>(contexts * alphabet);
    std::array<U, alphabet> distances{};
    U tiles[2][features][stride]{};
    U tails[1025]{};
};

int mode(const U *h, int count) {
    L best = ~L(0);
    int result = 0;
    for (int k = 0; k < 4; ++k) {
        auto [u, v] = widths[k];
        int split = 1 << u, limit = split + (1 << v);
        L low = 0, high = 0;
        for (int e = 0; e < contexts; e++) {
            auto p = h + e * alphabet;
            low = std::accumulate(p, p + split, low);
            high = std::accumulate(p + split, p + limit, high);
        }
        L cost = low * u + high * v + (count - low - high) * 24;
        if (cost < best) {
            best = cost;
            result = k;
        }
    }
    return result;
}

// For each context choose at most 2^w - 1 consecutive ranges from zero.
// One primary code is reserved for arbitrary 16-bit values. A range of
// 2^b values needs b suffix bits and saves (16-b) bits on every occurrence.
struct Plan {
    int w = 0;
    L bits = ~L(0);
    std::vector<U> desc;
    std::vector<U> codes = std::vector<U>(contexts * stop);
    U enc(W root, W z) const {
        return z < stop ? codes[ctx(root) * stop + z] : (U(z) << 16) | (16u << 8) | ((1u << w) - 1);
    }
};

Plan optimize(const U *h, int count) {
    constexpr int maxw = 6, maxslots = 1 << maxw;
    constexpr U escape = 16 << 16;
    constexpr int inf = -1000000000;
    L saved[maxw + 1]{};
    std::vector<U> table[maxw + 1];
    for (int w = 1; w <= maxw; ++w)
        table[w].assign(contexts << w, escape);
    for (int e = 0; e < contexts; e++) {
        U c[stop + 1] = {};
        for (int i = 0; i < stop; i++)
            c[i + 1] = c[i] + h[e * alphabet + i];
        if (!c[stop])
            continue;
        int prev[stop + 1], next[stop + 1];
        std::fill_n(prev, stop + 1, inf);
        prev[0] = 0;
        B back[maxslots][stop + 1];
        int best = 0, depth = 0, end = 0;
        for (int used = 1; used < maxslots; ++used) {
            std::fill_n(next, stop + 1, inf);
            for (int b = 0; (1 << b) <= stop; ++b) {
                for (int x = 1 << b; x <= stop; x++) {
                    int y = x - (1 << b);
                    if (prev[y] < 0)
                        continue;
                    int gain = prev[y] + (16 - b) * int(c[x] - c[y]);
                    if (gain > next[x]) {
                        next[x] = gain;
                        back[used][x] = B(b);
                    }
                }
            }
            auto p = std::max_element(next, next + stop + 1);
            if (*p > best) {
                best = *p;
                end = int(p - next);
                depth = used;
            }
            std::copy_n(next, stop + 1, prev);
            if ((used & (used + 1)) != 0)
                continue;
            int w = __builtin_ctz(used + 1);
            saved[w] += best;
            for (int j = depth, x = end; j; j--) {
                int b = back[j][x];
                x -= 1 << b;
                table[w][(e << w) + j - 1] = x | (b << 16);
            }
        }
    }
    Plan p;
    for (int w = 1; w <= maxw; ++w) {
        L bits = (w + 16) * L(count) - saved[w] + table[w].size() * 32;
        if (bits < p.bits) {
            p.w = w;
            p.bits = bits;
            p.desc = table[w];
        }
    }
    int last = (1 << p.w) - 1;
    for (int e = 0; e < contexts; ++e) {
        auto lut = p.codes.data() + e * stop;
        for (int z = 0; z < stop; z++)
            lut[z] = last | (16u << 8) | (U(z) << 16);
        for (int tag = 0; tag < last; tag++) {
            U def = p.desc[(e << p.w) + tag];
            int b = def >> 16;
            if (b < 16)
                for (int f = 0; f < (1 << b); f++)
                    lut[W(def) + f] = tag | (b << 8) | (U(f) << 16);
        }
    }
    return p;
}

struct Layout {
    int primary, index, side;
    Layout(int tiles, int w)
        : primary(128 + (contexts << w) * 4), index(align128(primary + tiles * 64 * w)),
          side(align128(index + 4 * (tiles + 1))) {}
};

// Encode one warp's two 16x16 MMA fragments from the original, strided matrix.
// Each group of eight symbols uses exactly w bytes for the primary tags.
int pack_tile(const W *a, const W *b, int d, const Plan &p, B *main, U *side) {
    int bits = 0;
    for (int g = 0; g < 64; g++) {
        int start = (g / 4 % 8) * d + (g / 32) * 16 + (g % 4) * 2;
        L tags = 0;
        for (int j = 0; j < 8; j++) {
            int x = start + (j / 2 % 2) * 8 * d + (j / 4) * 8 + (j & 1);
            U rec = p.enc(a[x], symbol(a[x], b[x]));
            tags |= L(B(rec)) << (j * p.w);
            int len = B(rec >> 8);
            if (len) {
                U val = rec >> 16;
                side[bits / 32] |= val << (bits % 32);
                if (bits % 32 + len > 32)
                    side[bits / 32 + 1] = val >> (32 - bits % 32);
                bits += len;
            }
        }
        std::memcpy(main + g * p.w, &tags, p.w);
    }
    return bits;
}

// Check against original BF16. Decode from serialized bytes + root alone,
// using the stored table, not the optimizer's code lookup.
bool verify_tile(const W *a, const W *b, int d, int t, const std::vector<U> &buf) {
    if (buf[5] != transform)
        return false;
    int w = buf[3];
    Layout layout(buf[4], w);
    auto primary = reinterpret_cast<const B *>(buf.data()) + layout.primary + 64 * w * t;
    auto index = buf.data() + layout.index / 4;
    auto side = buf.data() + layout.side / 4 + index[t];
    int bits = 0;
    for (int half = 0; half < 2; ++half)
        for (int lane = 0; lane < 32; ++lane) {
            L tags = 0;
            std::memcpy(&tags, primary, w);
            primary += w;
            for (int j = 0; j < 8; j++) {
                int row = lane / 4 + ((j & 2) ? 8 : 0);
                int col = half * 16 + lane % 4 * 2 + ((j & 4) ? 8 : 0) + (j & 1);
                int i = row * d + col;
                U tag = tags & ((1u << w) - 1);
                tags >>= w;
                U def = buf[32 + (ctx(a[i]) << w) + tag];
                int len = def >> 16;
                L window;
                std::memcpy(&window, side + bits / 32, sizeof window);
                U field = (window >> (bits % 32)) & ((1u << len) - 1);
                bits += len;
                W target = restore(a[i], W(W(def) + field));
                if (target != b[i])
                    return false;
            }
        }
    return (bits + 31) / 32 == int(index[t + 1] - index[t]);
}
} // namespace

extern "C" int ulp_measure(const W *a, const W *b, int n, int d, U *hist, U *dist, U *tiles,
                           U *tails, L *stats) {
    if (n <= 0 || d <= 0 || n % 16 || d % 32 || L(n) * d > (1 << 26) * 2 - 1)
        return 1;
    try {
        int count = n * d, packets = count / 512;
        int threads = std::min(8, omp_get_max_threads());
        std::vector<Hist> local(threads);
#pragma omp parallel num_threads(threads)
        {
            auto &h = local[omp_get_thread_num()];
#pragma omp for schedule(static)
            for (int i = 0; i < count; ++i) {
                int diff = int(ordered(b[i])) - int(ordered(a[i]));
                h.by_exp[ctx(a[i]) * alphabet + symbol(a[i], b[i])]++;
                h.distances[std::abs(diff)]++;
            }
#pragma omp for schedule(static)
            for (int i = 0; i < contexts * alphabet; ++i) {
                U s = 0;
                for (const auto &v : local)
                    s += v.by_exp[i];
                hist[i] = s;
            }
        }
        for (int i = 0; i < alphabet; ++i) {
            dist[i] = 0;
            for (const auto &h : local)
                dist[i] += h.distances[i];
        }
        int profile = mode(hist, count);
        auto [u, v] = widths[profile];
        auto plan = optimize(hist, count);
        int split = 1 << u, limit = split + (1 << v);
        L old = 20, plane = 0, extra = 0, raw = 0, slow = 0, suffix = 0, escapes = 0;
        std::vector<U> offsets(packets + 1);
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:old,plane,extra,raw,slow,suffix,escapes)
        for (int t = 0; t < packets; ++t) {
            auto &h = local[omp_get_thread_num()];
            int start = (t / (d / 32)) * 16 * d + (t % (d / 32)) * 32;
            int both[features] = {}, bits = 0;
            for (int half = 0; half < 2; half++) {
                int k[features] = {}, high = 0;
                for (int r = 0; r < 16; r++)
                    for (int c = 0; c < 16; c++) {
                        int i = start + half * 16 + r * d + c;
                        int diff = int(ordered(b[i])) - int(ordered(a[i]));
                        W z = symbol(a[i], b[i]);
                        int len = B(plan.enc(a[i], z) >> 8);
                        bits += len;
                        escapes += len == 16;
                        k[0] += diff == 0;
                        k[1] += std::abs(diff) > 7;
                        k[2] += std::abs(diff) > 31;
                        k[3] += std::abs(diff) > 127;
                        k[4] += (a[i] ^ b[i]) >> 15;
                        k[5] += z >= limit;
                        high += z >= split && z < limit;
                    }
                for (int j = 0; j < features; ++j) {
                    ++h.tiles[0][j][k[j]];
                    both[j] += k[j];
                }
                int nr = k[5];
                raw += nr;
                extra += high;
                slow += nr > 32;
                old += 37 + (nr >= 255) + 3 * nr + ((256 - nr - high) * u + high * v + 7) / 8;
                plane += (3 * nr + (high * (v - u) + 7) / 8 + 3) & ~3;
            }
            for (int j = 0; j < features; ++j)
                ++h.tiles[1][j][both[j]];
            offsets[t + 1] = (bits + 31) / 32;
            suffix += bits;
            h.tails[offsets[t + 1] * 4]++;
        }
        int side = align128(align128(align128(128 + count / 8) + count / 8 * u) + count / 256 * 8);
        plane = align128(side + plane + 256);
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        Layout layout(packets, plan.w);
        int length = align128(layout.side + offsets.back() * 4 + 128);
        std::vector<U> buf(length / 4);
        U header[] = {magic, U(n), U(d), U(plan.w), U(packets), transform};
        std::copy_n(header, 6, buf.data());
        std::copy(plan.desc.begin(), plan.desc.end(), buf.begin() + 32);
        std::copy(offsets.begin(), offsets.end(), buf.begin() + layout.index / 4);
        int errors = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:errors)
        for (int t = 0; t < packets; t++) {
            int start = (t / (d / 32)) * 16 * d + (t % (d / 32)) * 32;
            auto tags = reinterpret_cast<B *>(buf.data()) + layout.primary + 64 * plan.w * t;
            auto ext = buf.data() + layout.side / 4 + offsets[t];
            int bits = pack_tile(a + start, b + start, d, plan, tags, ext);
            errors += U((bits + 31) / 32) != offsets[t + 1] - offsets[t];
        }
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:errors)
        for (int t = 0; t < packets; t++) {
            int start = (t / (d / 32)) * 16 * d + (t % (d / 32)) * 32;
            errors += !verify_tile(a + start, b + start, d, t, buf);
        }
        if (errors || plan.bits != suffix + count * L(plan.w) + plan.desc.size() * 32)
            return 2;
        for (int s = 0; s < 2; ++s)
            for (int j = 0; j < features; ++j)
                for (int z = 0; z < stride; ++z) {
                    U total = 0;
                    for (const auto &h : local)
                        total += h.tiles[s][j][z];
                    tiles[(s * features + j) * stride + z] = total;
                }
        for (int z = 0; z <= 1024; z++) {
            tails[z] = 0;
            for (const auto &h : local)
                tails[z] += h.tails[z];
        }
        L data[] = {L(profile), u, v, extra, raw, slow, old, plane, L(plan.w), suffix, escapes,
                    L(layout.side), 4ULL * offsets.back(), L(length)};
        std::copy_n(data, 14, stats);
        return 0;
    } catch (...) {
        return 3;
    }
}
