#include "grades.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <vector>

namespace graded {
using namespace std;
template <class T> T read(const void *src) {
    T v;
    memcpy(&v, src, sizeof v);
    return v;
}
template <class T> void put(void *dst, T v) {
    memcpy(dst, &v, sizeof v);
}
bool valid_shape(int n, int d) {
    return n > 0 && d > 0 && !(n % 16 || d % 32) && size_t(n) * d <= 1 << 29;
}
inline int pos(int p, int lane, int j, int d) {
    return (p / (d / 32) * 16 + lane / 4 + (j & 1) * 8) * d + (p % (d / 32)) * 32 + lane % 4 * 2 +
           (j / 4) * 16 + (j % 4 / 2) * 8;
}
constexpr U signed_code(W x) {
    return U(x) ^ ((0u - (x >> 15)) & 0xffff0000u);
}
inline int diff(W v) {
    return int(v) - int(v >> 15) * 65536;
}

Plan select_plan(const W *a, const W *b, int count, int width) {
    // Estimate only. The exact encoding also fixes carries between halfwords.
    array<U, 4097> t{};
    for (int i = 0; i < count; i++) {
        int k = abs(diff(W(b[i] - a[i])));
        ++t[min(k * 2, 4096)];
    }
    for (int i = 4096; i > 0; i--)
        t[i - 1] += t[i];
    Plan best{};
    L cost = ~L(0);
    for (int w = 2; w <= 6; w++)
        if (!width || width == w)
            for (int m = 0; m < (1 << w) - 1; m += 2)
                for (int z = 0; z < (1 << w) - m - 1; z += 2) {
                    Plan plan{w, m, z};
                    if (!plan.valid())
                        continue;
                    int cut = plan.direct(), wide = cut + 16 * m, stop = wide + 256 * z;
                    L c = L(w) * count + 4ULL * t[cut] + 4ULL * t[wide] + 8ULL * t[stop];
                    if (c < cost) {
                        cost = c;
                        best = plan;
                    }
                }
    return best;
}

struct Writer {
    U blob[257] = {};
    unsigned bits = 0;
    inline void add(U v, int w) {
        if (!w)
            return;
        int i = bits / 32, shift = bits % 32;
        blob[i] |= v << shift;
        if (shift + w > 32)
            blob[i + 1] = v >> (32 - shift);
        bits += w;
    }
};
struct Symbol {
    W residual;
    B tag, width;
};
array<Symbol, 65536> table(Plan plan) {
    array<Symbol, 65536> lut{};
    for (int tag = plan.escape(); tag >= 0; tag--) {
        int w = plan.extra(tag), start = plan.start(tag);
        for (int i = 0; i < (1 << w); i++)
            lut[W(start + i)] = {W(i), B(tag), B(w)};
    }
    return lut;
}

vector<B> encode(const W *a, const W *b, int n, int d, int width, L *stats) {
    int count = n * d, packets = count / 512;
    Plan plan = select_plan(a, b, count, width);
    auto lut = table(plan);
    int w = plan.w;
    Layout l(count, w);
    vector<B> dst(l.side);
    dst.reserve(l.side + size_t(count) * 3 / 4);
    U h[] = {magic, U(n), U(d), U(w), U(plan.mid), U(plan.wide)};
    memcpy(dst.data(), h, sizeof h);
    U raw = 0, short4 = 0, short8 = 0, max_extra = 0, carry = 0;
    for (int p = 0; p < packets; p++) {
        put(dst.data() + l.offsets + 4 * p, U((dst.size() - l.side) / 4));
        Writer side;
        B *main = dst.data() + l.primary + 64 * p * w;
        for (int lane = 0; lane < 32; lane++) {
            U low = 0, high = 0, suffix = 0;
            for (int j = 0; j < 8; j++) {
                int i = pos(p, lane, j, d);
                // The low field adds a signed difference unless it is a
                // literal. Adjust the high field for the carry/borrow here
                // so that the online decoder only needs a packed u32 add.
                U pair = read<U>(b + i) - read<U>(a + i);
                auto x = lut[W(pair)];
                U delta = x.width == 16 ? U(x.residual) : signed_code(W(pair));
                auto y = lut[W((pair - delta) >> 16)];
                carry += x.width == 16 && (pair & 0x8000) != 0;
                side.add(x.residual, x.width);
                side.add(y.residual, y.width);
                raw += (x.width == 16) + (y.width == 16);
                short4 += (x.width == 4) + (y.width == 4);
                short8 += (x.width == 8) + (y.width == 8);
                U key = x.tag | (U(y.tag) << w);
                // Primary stripe in MMA lane order. At widths 5 and 6,
                // store the high bits separately, after the 256-byte stripe.
                int k = min(4, w);
                U first = key & ((1u << (k * 2)) - 1);
                if (j < 4)
                    low |= first << (j * 2 * k);
                else
                    high |= first << ((j - 4) * 2 * k);
                if (w > 4)
                    suffix |= (key >> 8) << (j * (2 * w - 8));
            }
            if (w == 2)
                put(main + lane * 4, low | (high << 16));
            else if (w == 3) {
                put(main + lane * 4, low | (high << 24));
                put(main + 128 + lane * 2, W(high >> 8));
            } else {
                put(main + lane * 8, low);
                put(main + lane * 8 + 4, high);
                if (w == 5)
                    put(main + 256 + lane * 2, W(suffix));
                if (w == 6)
                    put(main + 256 + lane * 4, suffix);
            }
        }
        max_extra = max(max_extra, side.bits);
        size_t bytes = ((side.bits + 31) / 32) * 4;
        auto at = dst.size();
        dst.resize(at + bytes);
        memcpy(dst.data() + at, side.blob, bytes);
    }
    put(dst.data() + l.offsets + 4 * packets, U((dst.size() - l.side) / 4));
    stats[0] = w;
    stats[1] = plan.mid;
    stats[2] = plan.wide;
    stats[3] = short4;
    stats[4] = short8;
    stats[5] = raw;
    stats[6] = max_extra;
    stats[7] = carry;
    stats[8] = l.side;
    stats[9] = dst.size();
    // A complete aligned lookahead word is always legal.
    dst.resize(Layout::align(dst.size() + 4));
    return dst;
}

bool decode(const W *a, const B *src, size_t length, W *out, int n, int d) {
    if (length < header || length % 128)
        return false;
    U h[6];
    memcpy(h, src, sizeof h);
    Plan plan{int(h[3]), int(h[4]), int(h[5])};
    if (h[0] != magic || h[1] != U(n) || h[2] != U(d) || !plan.valid())
        return false;
    int w = plan.w, packets = n * d / 512;
    Layout l(n * d, w);
    if (length < l.side + 4)
        return false;
    size_t cursor = 0;
    for (int p = 0; p < packets; p++) {
        auto main = src + l.primary + 64 * p * w;
        U first = read<U>(src + l.offsets + p * 4), last = read<U>(src + l.offsets + p * 4 + 4);
        if (first != cursor || last < first || last - first > 256 ||
            l.side + size_t(last) * 4 + 4 > length)
            return false;
        const B *data = src + l.side + first * 4;
        U offset = 0;
        for (int lane = 0; lane < 32; lane++) {
            L head = 0;
            U extra = 0;
            if (w == 2)
                head = read<U>(main + 4 * lane);
            else if (w == 3)
                head = L(read<U>(main + 4 * lane)) | (L(read<W>(main + 128 + lane * 2)) << 32);
            else {
                head = read<L>(main + lane * 8);
                if (w == 5)
                    extra = read<W>(main + 256 + lane * 2);
                if (w == 6)
                    extra = read<U>(main + 256 + lane * 4);
            }
            int step = min(8, 2 * w);
            for (int j = 0; j < 8; j++) {
                U key = (head >> (step * j)) & ((1u << step) - 1u);
                if (w > 4)
                    key |= ((extra >> (j * (2 * w - 8))) & ((1u << (2 * w - 8)) - 1)) << 8;
                U sum = 0;
                for (int k = 0; k < 2; k++) {
                    int tag = key & plan.escape();
                    key >>= w;
                    int size = plan.extra(tag);
                    U field = 0;
                    if (size) {
                        if (offset + size > 32 * (last - first))
                            return false;
                        field = (read<L>(data + offset / 32 * 4) >> (offset % 32)) & ((1u << size) - 1);
                        offset += size;
                    }
                    sum += (U(plan.start(tag)) + field) << (16 * k);
                }
                int row = p / (d / 32) * 16 + lane / 4 + (j % 2) * 8,
                    col = p % (d / 32) * 32 + 2 * (lane % 4) + j / 2 * 8;
                int at = row * d + col;
                put(out + at, read<U>(a + at) + sum);
            }
        }
        if ((offset + 31) / 32 != last - first)
            return false;
        cursor = last;
    }
    return Layout::align(l.side + cursor * 4 + 4) == length;
}
} // namespace graded

using namespace graded;
extern "C" int encode_grades(const W *a, const W *b, int n, int d, int w, L *stats, B **dst,
                             size_t *len) {
    if (!a || !b || !valid_shape(n, d) || !(w == 0 || (w >= 2 && w <= 6)) || !stats || !dst || !len)
        return 1;
    try {
        auto bytes = encode(a, b, n, d, w, stats);
        *dst = static_cast<B *>(std::malloc(bytes.size()));
        if (!*dst)
            return 2;
        *len = bytes.size();
        std::memcpy(*dst, bytes.data(), *len);
        return 0;
    } catch (...) {
        return 3;
    }
}
extern "C" int decode_grades(const W *a, const B *stream, size_t length, W *out, int n, int d) {
    if (!a || !stream || !out || !valid_shape(n, d))
        return 1;
    return decode(a, stream, length, out, n, d) ? 0 : 2;
}
extern "C" void free_grades(B *p) {
    std::free(p);
}
