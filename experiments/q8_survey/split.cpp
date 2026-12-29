#include "split.hpp"
#include "pair_io.hpp"
#include <algorithm>
#include <array>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <stdexcept>

namespace split {
using namespace std;
struct Rule {
    U bias, mask, m;
    int r;
};
static Rule rule(int w, int r) {
    int y = w - r;
    return {(1u << (r - 1)) | (1u << (y + 15)), ~(((1u << r) - 1) | (((1u << y) - 1) << 16)),
            (1u << (16 - r)) - 1, r};
}
static int index_of(U a) {
    return ((a >> 7) & 15u) | ((a >> 19) & 240u);
}
static U restore(U a, U packed, U correction, U center, U multiplier) {
    return a + correction + center + packed + ((packed & (center << 1)) * multiplier);
}
struct Plan {
    int w;
    Rule rules[256];
    array<U, capacity> entries{};
    unordered_map<U, B> ids;
    L score;
};
// Sample one pair out of 32 to fit a fixed width and the 256 splits. Cost
// includes a 16-bit locator per exceptional pair and 32 bits per missed key.
static Plan choose(const W *a, const W *b, int n, int forced) {
    size_t pairs = size_t(n) / 2;
    int stride = pairs >= 65536 ? 32 : 1;
    struct Sample {
        int idx;
        U delta;
    };
    vector<Sample> samples;
    samples.reserve((pairs + stride - 1) / stride);
    for (size_t i = 0; i < pairs; i += stride) {
        size_t j = i + ((U(i) * 2654435769u >> 27) & (stride - 1));
        U x = read<U>(a + 2 * j);
        samples.push_back({index_of(x), read<U>(b + 2 * j) - x});
    }
    Plan best{};
    best.score = ~L(0);
    for (int w = 8; w <= 16; ++w) {
        if (forced >= 8 && w != forced)
            continue;
        if (forced == 1 && w != 8 && w != 10 && w != 12 && w != 14 && w != 16)
            continue;
        if (forced == 2 && w != 8 && w != 12 && w != 14)
            continue;
        int lo = w / 2 - 3;
        Rule rs[7];
        for (int j = 0; j < 7; j++)
            rs[j] = rule(w, lo + j);
        int loss[256][7] = {};
        for (auto [i, v] : samples)
            for (int j = 0; j < 7; j++)
                loss[i][j] += bool((v + rs[j].bias) & rs[j].mask);
        Plan p{};
        p.w = w;
        L events = 0;
        for (int e = 0; e < 256; e++) {
            int opt = 3;
            for (int j : {2, 4, 1, 5, 0, 6})
                if (loss[e][j] < loss[e][opt])
                    opt = j;
            p.rules[e] = rs[opt];
            events += loss[e][opt];
        }
        p.score = w * samples.size() + 16 * events;
        if (p.score >= best.score)
            continue;
        unordered_map<U, U> hist;
        hist.reserve(4096);
        for (auto [i, v] : samples) {
            auto &x = p.rules[i];
            U z = (v + x.bias) & x.mask;
            if (z)
                hist[z]++;
        }
        vector<pair<U, U>> freq;
        freq.reserve(hist.size());
        for (auto [key, count] : hist)
            freq.emplace_back(~count, key);
        int k = min<size_t>(freq.size(), capacity);
        partial_sort(freq.begin(), freq.begin() + k, freq.end());
        L raw = events;
        for (int j = 0; j < k; j++) {
            raw -= ~freq[j].first;
            p.entries[j] = freq[j].second;
            p.ids[p.entries[j]] = B(j);
        }
        p.score += 32 * raw;
        if (p.score < best.score)
            best = std::move(p);
    }
    return best;
}
template <bool Store> static L stripe(B *start, int height, int lane, L hi) {
    L out = 0;
    int bit = 0;
    if (height == 8) {
        if constexpr (Store)
            put(start + lane * 8, hi);
        else
            out = read<L>(start + lane * 8);
        return out;
    }
    if (height & 4) {
        if constexpr (Store)
            put(start + lane * 4, U(hi));
        else
            out = read<U>(start + lane * 4);
        bit += 32;
        start += 128;
    }
    if (height & 2) {
        if constexpr (Store)
            put(start + lane * 2, W(hi >> bit));
        else
            out |= L(read<W>(start + lane * 2)) << bit;
        bit += 16;
        start += 64;
    }
    if (height & 1) {
        if constexpr (Store)
            start[lane] = B(hi >> bit);
        else
            out |= L(start[lane]) << bit;
    }
    return out;
}
static vector<B> encode(const W *a, const W *b, int n, int d, int forced, L *stats) {
    int size = n * d, blocks = size / 512;
    Plan p = choose(a, b, size, forced);
    int w = p.w, h = w - 8;
    Layout l(size, w);
    vector<B> dst(l.side);
    dst.reserve(l.side + size / 6);
    for (int t = 0; t < 256; t++) {
        auto z = p.rules[t];
        put(dst.data() + l.choices + 8 * t, 0u - z.bias);
        put(dst.data() + l.choices + 8 * t + 4, z.m);
    }
    memcpy(dst.data() + l.common, p.entries.data(), capacity * 4);
    L events = 0, raw = 0, peak = 0, peak_raw = 0, extra = 0, plain = 0, pad = 0, over32 = 0, over64 = 0,
      over96 = 0;
    for (int t = 0; t < blocks; t++) {
        W active[256];
        U tail[256], patch[256];
        int ne = 0, nr = 0;
        for (int lane = 0; lane < 32; lane++) {
            L low = 0, high = 0;
            for (int j = 0; j < 8; j++) {
                int i = pos(t, lane, j, d);
                U root = read<U>(a + i);
                auto &r = p.rules[index_of(root)];
                U x = read<U>(b + i) - root + r.bias;
                U z = x & r.mask;
                U packed = (x & ((1u << r.r) - 1)) | ((x & ~r.mask & 0xffff0000u) >> (16 - r.r));
                low |= L(packed & 255u) << (j * 8);
                high |= L(packed >> 8) << (j * h);
                int id = lane * 8 + j;
                patch[id] = z;
                if (!z)
                    continue;
                auto f = p.ids.find(z);
                int ix;
                if (f == p.ids.end()) {
                    ix = capacity + nr;
                    tail[nr++] = z;
                } else
                    ix = f->second;
                active[ne++] = W(id | (ix << 8));
            }
            put(dst.data() + l.low + t * 256 + lane * 8, low);
            stripe<true>(dst.data() + l.high + t * 32 * h, h, lane, high);
        }
        events += ne;
        raw += nr;
        peak = max<L>(peak, ne);
        peak_raw = max<L>(peak_raw, nr);
        over32 += ne > 32;
        over64 += ne > 64;
        over96 += ne > 96;
        bool flat = nr > 32;
        bool large = ne >= int(wide) || nr > 8;
        int pre = flat ? 0 : nr;
        int words = flat ? 256 : (ne + 1) / 2;
        size_t at = dst.size() + 4 * pre;
        size_t offset = (at - l.side) / 4;
        if (offset >= (1u << 26))
            throw length_error("split tail");
        put(dst.data() + l.index + t * 4, U(offset << 6) | (large ? wide : U(ne)));
        dst.resize(at + 4 * words + 4 * large);
        auto pivot = dst.data() + at;
        for (int j = 0; j < pre; j++)
            put(pivot - 4 * (j + 1), tail[j]);
        if (large) {
            ++extra;
            put(pivot, flat ? literal : U(ne | (nr << 9)));
            pivot += 4;
        }
        if (flat) {
            ++plain;
            memcpy(pivot, patch, sizeof patch);
        } else {
            pad += ne & 1;
            memcpy(pivot, active, 2 * ne);
        }
    }
    U hdr[] = {magic, U(n), U(d), U(w), U(extra), U(plain), U(events), U(raw), U(dst.size())};
    memcpy(dst.data(), hdr, sizeof hdr);
    L vals[] = {L(w),      256,   32,     l.low - header, peak, peak_raw, over32, over64, events,
                L(blocks), extra, l.side, dst.size(),     raw,  plain,    pad,    over96, p.score};
    copy_n(vals, 18, stats);
    dst.resize(pair_lut::Layout::align(dst.size() + guard_bytes));
    return dst;
}
static bool decode(const W *a, const B *src, size_t len, W *out, int n, int d) {
    if (len < header || len % 128)
        return false;
    U hdr[9];
    memcpy(hdr, src, sizeof hdr);
    if (hdr[0] != magic || hdr[1] != U(n) || hdr[2] != U(d) || hdr[3] < 8 || hdr[3] > 16)
        return false;
    int size = n * d, w = hdr[3], h = w - 8, blocks = size / 512;
    Layout l(size, w);
    size_t cur = l.side, end = hdr[8];
    if (end < cur || len != pair_lut::Layout::align(end + guard_bytes))
        return false;
    U extra = 0, plain = 0, events = 0, raw = 0;
    U center[256], mul[256], mask[256];
    for (int i = 0; i < 256; i++) {
        center[i] = read<U>(src + l.choices + 8 * i);
        mul[i] = read<U>(src + l.choices + 8 * i + 4);
        int r = 1;
        while (r < w && rule(w, r).bias != 0u - center[i])
            r++;
        if (r == w || rule(w, r).m != mul[i])
            return false;
        mask[i] = rule(w, r).mask;
    }
    for (int t = 0; t < blocks; t++) {
        U ctl = read<U>(src + l.index + 4 * t);
        size_t at = l.side + 4ull * (ctl >> 6);
        if (at < cur || at > end || at - cur > 128)
            return false;
        U count = ctl & 63, tail = (at - cur) / 4;
        bool flat = false;
        cur = at;
        if (count == wide) {
            ++extra;
            if (cur + 4 > end)
                return false;
            U ext = read<U>(src + cur);
            cur += 4;
            if (ext == literal) {
                if (tail)
                    return false;
                flat = true;
                ++plain;
            } else {
                count = ext & 511;
                if (count > 256 || tail != (ext >> 9) || (count < wide && tail <= 8))
                    return false;
            }
        } else if (tail > 8)
            return false;
        U patch[256] = {};
        if (flat) {
            if (cur + sizeof patch > end)
                return false;
            memcpy(patch, src + cur, sizeof patch);
            cur += sizeof patch;
        } else {
            if (cur + 4 * ((count + 1) / 2) > end)
                return false;
            U nl = 0;
            int last = -1;
            for (U j = 0; j < count; j++) {
                W op = read<W>(src + cur + j * 2);
                U k = op >> 8;
                int q = op & 255;
                if (q <= last)
                    return false;
                last = q;
                if (k < capacity)
                    patch[q] = read<U>(src + l.common + k * 4);
                else {
                    if (k != capacity + nl || nl >= tail)
                        return false;
                    patch[q] = read<U>(src + at - 4 * (++nl));
                }
                if (!patch[q])
                    return false;
            }
            if (nl != tail || ((count & 1) && read<W>(src + cur + 2 * count)))
                return false;
            events += count;
            raw += tail;
            cur += 4 * ((count + 1) / 2);
        }
        for (int lane = 0; lane < 32; lane++) {
            L low = read<L>(src + l.low + 256 * t + 8 * lane);
            L high = stripe<false>(const_cast<B *>(src + l.high + 32 * h * t), h, lane, 0);
            for (int j = 0; j < 8; j++) {
                int i = pos(t, lane, j, d);
                U root = read<U>(a + i);
                int e = index_of(root);
                U packed = U((low >> (8 * j)) & 255u) | U(((high >> (h * j)) & ((1 << h) - 1)) << 8);
                U z = patch[lane * 8 + j];
                if (z & ~mask[e])
                    return false;
                if (flat && z) {
                    events++;
                    bool seen = false;
                    for (int v = 0; v < capacity; v++)
                        if (read<U>(src + l.common + v * 4) == z) {
                            seen = true;
                            break;
                        }
                    raw += !seen;
                }
                put(reinterpret_cast<B *>(out + i), restore(root, packed, z, center[e], mul[e]));
            }
        }
    }
    return cur == end && extra == hdr[4] && plain == hdr[5] && events == hdr[6] && raw == hdr[7];
}
} // namespace split
using namespace pair_lut;
extern "C" int encode_split(const W *a, const W *b, int n, int d, int mode, L *stats, B **encoded,
                            size_t *length) {
    if (!a || !b || !stats || !encoded || !length || !valid_shape(n, d) ||
        (mode < 0 || (mode > 2 && mode < 8) || mode > 16))
        return 1;
    try {
        auto data = split::encode(a, b, n, d, mode, stats);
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
extern "C" int decode_split(const W *a, const B *src, size_t len, W *out, int n, int d) {
    if (!a || !src || !out || !valid_shape(n, d))
        return 1;
    return split::decode(a, src, len, out, n, d) ? 0 : 2;
}
extern "C" void free_split(B *p) {
    free(p);
}
