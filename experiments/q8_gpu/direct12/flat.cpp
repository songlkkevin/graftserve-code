// Experimental alternative to C. One width per matrix, one table per warp.
// The prefix of the table contains frequent deltas shared by all packets.
// Its suffix is filled from a private packet pivot, with shorts before it
// and full modular 32-bit differences after it. No per-pair context lookup.
#include "flat_base.hpp"
#include <algorithm>
#include <vector>
#include <cstring>
#include <new>
#include <cstdlib>
using namespace pair_lut;

namespace {
constexpr U flat_magic = 0x31464641u;
constexpr U paired_magic = 0x31545a46u;
using namespace flat_detail;
bool pack(const W *a, const W *b, int n, int d, const Palette &p, int s, int cap, int raw,
          std::vector<B> &z, L *stats, bool paired) {
    int base = 2 * s - raw, K = base - cap;
    // Retain C's aligned stream sections. Include table padding and guard
    // bytes in every size measurement, even for a sparse matrix.
    int body = 128 + 16 * s, high = body + n * d / 2, dir = high + (s == 256 ? n * d / 16 : 0);
    int t = n * d / 512, side = dir + 4 * t + 256;
    z.clear();
    z.reserve(side + n * d / 2);
    z.resize(side, 0);
    std::memcpy(z.data() + 128, p.tab, K * 4);
    int marks[8][512] = {};
    L nshort = 0, nraw = 0;
    int maxs = 0, maxr = 0;
    for (int i = 0; i < t; i++) {
        U ids[256], shorts[256], raws[256];
        Banks busy[8];
        int sq[256], rq[256], ns = 0, nr = 0;
        for (int k = 0; k < 8; k++)
            for (int l = 0; l < 32; l++) {
                int q = 32 * k + l, j = pos(i, l, k, d);
                int v = key(a[j], a[j + 1], b[j], b[j + 1]);
                int id = v < 0 ? 65536 : p.id[v];
                if (id < K) {
                    if (marks[k][id] != i + 1) {
                        busy[k].mark(id);
                        marks[k][id] = i + 1;
                    }
                    ids[q] = id;
                } else if (v >= 0 && ns < cap) {
                    shorts[ns] = U(v);
                    sq[ns++] = q;
                } else {
                    raws[nr] = read<U>(b + j) - read<U>(a + j);
                    rq[nr++] = q;
                }
            }
        if (nr > raw)
            return false;
        U pivot = z.size() + 4 * ((ns + 1) / 2);
        z.resize(pivot + 4 * nr);
        put(z.data() + dir + i * 4, pivot / 4);
        arrange(ids, busy, rq, nr, base, raws, 4, z.data() + pivot);
        arrange(ids, busy, sq, ns, base - ns, shorts, 2, z.data() + pivot - 2 * ns);
        for (int l = 0; l < 32; l++) {
            U top = 0;
            for (int j = 0; j < 2; j++) {
                int sh = s == 256 ? 9 : 8;
                L bits = 0;
                for (int k = 0; k < 4; k++)
                    bits |= L(ids[128 * j + 32 * k + l]) << (k * sh);
                // Rotate once offline to save the first address shift on the GPU.
                U low = bits;
                put(z.data() + body + i * 256 + 4 * (paired ? 2 * l + j : j * 32 + l),
                    (low << 2) | (low >> 30));
                top |= U(bits >> 32) << (j * 4);
            }
            if (s == 256)
                z[high + i * 32 + l] = B(top);
        }
        nraw += nr;
        nshort += ns;
        maxs = std::max(maxs, ns);
        maxr = std::max(maxr, nr);
    }
    U head[] = {
        paired ? paired_magic : flat_magic, U(n), U(d), U(s), U(z.size()), U(K), U(cap), U(raw)};
    std::memcpy(z.data(), head, sizeof(head));
    z.resize((z.size() + 512 + 127) / 128 * 128);
    L report[] = {s == 256 ? 9ull : 8ull, nshort, nraw, L(maxr), L(maxs), L(cap), L(raw), L(K)};
    std::copy_n(report, 8, stats);
    return true;
}
} // namespace

extern "C" int encode_abc(const W *a, const W *b, int n, int d, int width, L *stats, B **buf,
                          size_t *size) {
    if (!a || !b || !buf || !size || !stats || !valid_shape(n, d) ||
        (width != 0 && width != 8 && width != 9))
        return 1;
    *buf = nullptr;
    *size = 0;
    try {
        // Width zero is the paired layout. Keep the same patch capacity
        // for both widths, then let the caller choose a fallback on overflow.
        std::vector<B> z;
        Palette p(a, b, n * d);
        for (int s : {128, 256})
            for (int raw : {32, 64})
                for (int cap : {64, 96, 128}) {
                    if (width ? (s != (1 << (width - 1))) : (raw != 32 || cap != 64))
                        continue;
                    if (s == 128 && (raw != 32 || cap == 128))
                        continue;
                    if (pack(a, b, n, d, p, s, cap, raw, z, stats, width == 0)) {
                        *buf = static_cast<B *>(std::malloc(z.size()));
                        if (!*buf)
                            return 2;
                        *size = z.size();
                        std::memcpy(*buf, z.data(), *size);
                        return 0;
                    }
                }
    } catch (const std::bad_alloc &) {
        return 2;
    }
    return 3; // No bounded table fits. Keep C for the *entire* matrix.
}
extern "C" int decode_abc(const W *a, const B *data, size_t len, W *out, int n, int d) {
    if (!a || !out || !data || !valid_shape(n, d) || len < 128 ||
        (read<U>(data) != flat_magic && read<U>(data) != paired_magic) ||
        read<U>(data + 4) != U(n) || read<U>(data + 8) != U(d))
        return 1;
    U s = read<U>(data + 12), used = read<U>(data + 16), K = read<U>(data + 20);
    U cap = read<U>(data + 24), raw = read<U>(data + 28);
    bool paired = read<U>(data) == paired_magic;
    if ((paired && (cap != 64 || raw != 32)) || (s != 128 && s != 256) ||
        (cap != 64 && cap != 96 && cap != 128) || (raw != 32 && raw != 64) ||
        (s == 128 && (raw != 32 || cap == 128)) || K != 2 * s - raw - cap ||
        Layout::align(std::size_t(used) + 512) != len)
        return 1;
    const int base = int(2 * s - raw);
    int body = 128 + 16 * s, high = body + n * d / 2, dir = high + (s == 256 ? n * d / 16 : 0);
    std::size_t end = dir + 4 * (n * d / 512) + 256;
    if (used < end || used % 4)
        return 1;
    for (int i = 0; i < n * d / 512; i++) {
        std::size_t pivot = std::size_t(read<U>(data + dir + 4 * i)) * 4;
        if (pivot < end || pivot > end + 2 * cap || pivot > used)
            return 1;
        std::size_t prior = end;
        end = pivot;
        for (int l = 0; l < 32; l++)
            for (int j = 0; j < 2; j++) {
                U z = read<U>(data + body + i * 256 + 4 * (paired ? 2 * l + j : 32 * j + l));
                L bits = (z >> 2) | (z << 30);
                if (s == 256)
                    bits |= L((data[high + i * 32 + l] >> (4 * j)) & 15) << 32;
                for (int k = 0; k < 4; k++) {
                    int x = bits & (2 * s - 1);
                    bits >>= s == 128 ? 8 : 9;
                    if (x >= base) {
                        std::size_t next = pivot + 4 * (x - base + 1);
                        if (next > used)
                            return 1;
                        end = std::max(end, next);
                    } else if (U(x) >= K && pivot - prior < 2 * std::size_t(base - x))
                        return 1;
                    U v = U(x) < K   ? read<U>(data + 128 + 4 * x)
                          : x < base ? expand(read<W>(data + pivot - 2 * (base - x)))
                                     : read<U>(data + pivot + 4 * (x - base));
                    int q = pos(i, l, 4 * j + k, d);
                    put(out + q, v + read<U>(a + q));
                }
            }
    }
    return end == used ? 0 : 1;
}
extern "C" void free_abc(B *p) { free(p); }
