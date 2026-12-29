#include "c4plane.hpp"
#include "pair_io.hpp"
#include "t2.hpp"
#include <cstdlib>
#include <vector>
#include <array>
#include <cstring>
#include <algorithm>
#include <stdexcept>
namespace c4plane {
using namespace std;
static int pos16(int t, int j, int d) {
    return pos(t >> 1, j >> 3, (j >> 1 & 3) + ((t & 1) << 2), d) + (j & 1);
}
static W code(W a, W b) {
    return t2::zig(W(t2::ordered(b) - t2::ordered(a)));
}
static int profile(const W *a, const W *b, int count) {
    // Match BFX1 including its tie-break and its cost before tile padding.
    L hist[273] = {};
    for (int i = 0; i < count; i++)
        hist[min(272, int(code(a[i], b[i])))]++;
    for (int i = 1; i <= 272; i++)
        hist[i] += hist[i - 1];
    L best = ~L(0);
    int mode = 0;
    for (int k = 0; k < 4; k++) {
        auto [u, v] = t2::widths[k];
        L lo = hist[(1u << u) - 1], both = hist[(1u << u) + (1u << v) - 1];
        L cost = lo * u + (both - lo) * v + (count - both) * 24;
        if (cost < best) {
            best = cost;
            mode = k;
        }
    }
    return mode;
}
static U head(int count, int s1, int s2, int s3) {
    return count == 256 ? 0xff0000ffu : U(count) | (U(s1) << 8) | (U(s2) << 16) | (U(s3) << 24);
}
static vector<B> encode(const W *a, const W *b, int n, int d, L *stats, int forced) {
    int count = n * d, tiles = count / 256;
    int mode = forced < 0 ? profile(a, b, count) : forced;
    auto [u, v] = t2::widths[mode];
    int w = v - u, split = 1 << u, limit = split + (1 << v);
    Layout l(count, u);
    vector<B> out(l.side);
    out.reserve(l.side + size_t(count) * 3 / 4);
    L n_hi = 0, n_raw = 0, peak_hi = 0, peak_raw = 0, slow = 0, odd = 0, old = 20 + 4 * tiles,
      alignment = 0;
    for (int t = 0; t < tiles; t++) {
        W except[256];
        B loc[256], digits[256] = {};
        int ranks[4] = {};
        int nh = 0, nr = 0;
        auto tags = out.data() + l.masks + 32 * t;
        auto low = out.data() + l.low + 32 * t * u;
        for (int j = 0; j < 256; j++) {
            if (!(j & 63))
                ranks[j >> 6] = nh;
            int i = pos16(t, j, d);
            int z = code(a[i], b[i]);
            if (z >= limit) {
                // The ordinary code of a raw slot is zero, so restoring it
                // yields the root. XOR supplies the exact BF16, including NaNs.
                loc[nr] = B(j);
                except[nr++] = a[i] ^ b[i];
                continue;
            }
            if (z >= split) {
                tags[j >> 3] |= 1u << (j & 7);
                z -= split;
                digits[nh * w / 8] |= B((z >> u) << ((nh * w) % 8));
                nh++;
            }
            if (u)
                low[j * u / 8] |= B((z & (split - 1)) << ((j * u) % 8));
        }
        size_t start = out.size();
        int nbyte = (nh * w + 7) / 8;
        int payload = 3 * nr + nbyte;
        int pad = (-payload) & 3;
        put(out.data() + l.index + 8 * t, U((start - l.side) / 4));
        put(out.data() + l.index + 8 * t + 4, head(nr, ranks[1], ranks[2], ranks[3]));
        out.resize(start + payload + pad);
        B *ptr = out.data() + start;
        memcpy(ptr, except, 2 * nr);
        memcpy(ptr + 2 * nr, loc, nr);
        memcpy(ptr + 3 * nr, digits, nbyte);
        peak_hi = max<L>(peak_hi, nh);
        peak_raw = max<L>(peak_raw, nr);
        n_raw += nr;
        n_hi += nh;
        slow += nr > 32;
        odd += nh % 2;
        alignment += pad;
        old += 33 + (nr >= 255) + 3 * nr + ((256 - nr - nh) * u + nh * v + 7) / 8;
    }
    U h[] = {magic, U(n), U(d), U(mode), U(n_hi), U(n_raw), U(peak_raw), U(slow), U(out.size())};
    memcpy(out.data(), h, sizeof h);
    L info[] = {L(mode),  u,         v,   L(tiles), n_hi,   n_raw,      peak_hi,
                peak_raw, alignment, odd, slow,     l.side, out.size(), old};
    copy_n(info, 14, stats);
    out.resize(pair_lut::Layout::align(out.size() + 256));
    return out;
}
static bool decode(const W *a, const B *src, size_t length, W *out, int n, int d) {
    if (length < header || length % 128)
        return false;
    U h[9];
    memcpy(h, src, sizeof h);
    if (h[0] != magic || h[1] != U(n) || h[2] != U(d) || h[3] >= 4)
        return false;
    auto [u, v] = t2::widths[h[3]];
    int count = n * d, tiles = count / 256, w = v - u;
    Layout l(count, u);
    size_t cur = l.side, end = h[8];
    if (end < cur || length != pair_lut::Layout::align(end + 256))
        return false;
    U n_hi = 0, n_raw = 0, peak = 0, slow = 0;
    for (int t = 0; t < tiles; t++) {
        U start = read<U>(src + l.index + 8 * t), tag = read<U>(src + l.index + 8 * t + 4);
        if (l.side + 4ull * start != cur)
            return false;
        int nr = tag == 0xff0000ffu ? 256 : B(tag);
        if (cur + nr * 3 > end)
            return false;
        const B *mask = src + l.masks + 32 * t;
        const B *low = src + l.low + 32 * t * u;
        const B *raw = src + cur, *positions = raw + 2 * nr, *digits = positions + nr;
        int nh = 0, ri = 0;
        for (int j = 0; j < 256; j++) {
            if (nr != 256 && j && !(j & 63) && B(tag >> (j / 8)) != nh)
                return false;
            int z = u ? ((low[j * u / 8] >> ((j * u) % 8)) & ((1u << u) - 1)) : 0;
            int i = pos16(t, j, d);
            bool high = (mask[j / 8] >> (j % 8)) & 1;
            if (ri < nr && positions[ri] == j) {
                if (high || z)
                    return false;
                out[i] = W(a[i] ^ read<W>(raw + 2 * ri++));
                if (code(a[i], out[i]) < (1 << u) + (1 << v))
                    return false;
                continue;
            }
            if (high) {
                if (cur + nr * 3 + nh * w / 8 >= end)
                    return false;
                U hi = (digits[nh * w / 8] >> ((nh * w) % 8)) & ((1u << w) - 1);
                z += int((hi + 1) << u);
                nh++;
            }
            out[i] = t2::inverse(W(t2::ordered(a[i]) + t2::unzig(W(z))));
        }
        if (ri != nr)
            return false;
        if (w == 4 && (nh & 1) && digits[nh / 2] >= 16)
            return false;
        cur += 3 * nr + (nh * w + 7) / 8;
        while (cur & 3) {
            if (cur >= end || src[cur++])
                return false;
        }
        peak = max<U>(peak, nr);
        slow += nr > 32;
        n_hi += nh;
        n_raw += nr;
    }
    return cur == end && n_hi == h[4] && n_raw == h[5] && peak == h[6] && slow == h[7];
}
} // namespace c4plane
using namespace pair_lut;
extern "C" int encode_c4plane(const W *a, const W *b, int n, int d, int mode, L *stats, B **encoded,
                              size_t *length) {
    if (!a || !b || !stats || !encoded || !length || !valid_shape(n, d) || mode < -1 || mode > 3)
        return 1;
    try {
        auto data = c4plane::encode(a, b, n, d, stats, mode);
        *length = data.size();
        *encoded = static_cast<B *>(malloc(*length));
        if (!*encoded)
            return 2;
        memcpy(*encoded, data.data(), *length);
        return 0;
    } catch (...) {
        return 3;
    }
}
extern "C" int decode_c4plane(const W *a, const B *src, size_t len, W *out, int n, int d) {
    if (!a || !src || !out || !valid_shape(n, d))
        return 1;
    return c4plane::decode(a, src, len, out, n, d) ? 0 : 2;
}
extern "C" void free_c4plane(B *p) {
    free(p);
}
