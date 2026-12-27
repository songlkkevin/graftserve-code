// Row-major BF16 bits. The packer and CPU decoder do not use CUDA.
#include "format.hpp"
#include "codec/u8s.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace pair_delta {
using std::size_t;
using U64 = std::uint64_t;
using Bytes = std::vector<Byte>;

template <class T> T read(const void *src) {
    T x;
    std::memcpy(&x, src, sizeof x);
    return x;
}
template <class T> void write(void *dst, T value) {
    std::memcpy(dst, &value, sizeof value);
}
template <class T> void append(Bytes &dst, T value) {
    auto i = dst.size();
    dst.resize(i + sizeof value);
    write(dst.data() + i, value);
}
bool shape(int n, int d) {
    return n > 0 && d > 0 && n % 16 == 0 && d % 32 == 0 && size_t(n) * d <= (1u << 29);
}

// Packet = two consecutive A operands of m16n8k16. q enumerates 256
// adjacent BF16 pairs in fragment order. Each pair contributes one add.
inline int position(int packet, int q, int d) {
    int row = packet / (d / 32) * 16, col = packet % (d / 32) * 32;
    int lane = (q / 4) % 32;
    return (row + lane / 4 + 8 * (q & 1)) * d + col + (q / 128) * 16 + (q & 2) * 4 + 2 * (lane % 4);
}

struct Dictionary {
    static constexpr int range = 1024;
    std::vector<int> index;
    std::vector<U32> values;
    // This cutoff limits histogram memory only. All other bit patterns
    // remain representable by a full uint32 addition in the packet.
    static int bin(int lo, int hi) {
        lo += range / 2;
        hi += range / 2;
        if ((unsigned(lo) | unsigned(hi)) >= range)
            return -1;
        return hi * range + lo;
    }
    Dictionary(const Word *a, const Word *b, int count) : index(range * range, -1) {
        std::vector<U32> freq(index.size());
        for (int i = 0; i < count; i += 2) {
            int z = bin(b[i] - a[i], b[i + 1] - a[i + 1]);
            if (z >= 0)
                ++freq[z];
        }
        std::vector<int> sorted;
        for (int i = 0; i < int(freq.size()); i++)
            if (freq[i])
                sorted.push_back(i);
        auto less = [&](int x, int y) { return freq[x] != freq[y] ? freq[x] > freq[y] : x < y; };
        const int limit = std::min(common(Wide9), int(sorted.size()));
        std::partial_sort(sorted.begin(), sorted.begin() + limit, sorted.end(), less);
        values.resize(common(Wide9));
        for (int j = 0; j < limit; j++) {
            int k = sorted[j];
            index[k] = j;
            // Unsigned arithmetic includes the low half's carry or borrow.
            values[j] = U32(k % range - range / 2) + (U32(k / range - range / 2) << 16);
        }
    }
};

struct Packet {
    U32 id[256], raw[64], small[64];
    int ns = 0, nr = 0;
    bool fill(const Word *a, const Word *b, int p, int d, const Dictionary &dict, int f, int aliases) {
        int n = common(f);
        for (int q = 0; q < 256; q++) {
            int i = position(p, q, d);
            int x = b[i] - a[i], y = b[i + 1] - a[i + 1];
            int k = Dictionary::bin(x, y);
            int j = k < 0 ? -1 : dict.index[k];
            if (j >= 0 && j < n - aliases)
                id[q] = j;
            else if ((unsigned(x + 128) | unsigned(y + 128)) < 256 && ns < 64) {
                small[ns] = unsigned(x + 128) | (unsigned(y + 128) << 8);
                id[q] = n + 63 - ns++;
            } else {
                if (nr == raws(f))
                    return false;
                raw[nr] = read<U32>(b + i) - read<U32>(a + i);
                id[q] = n + 64 + nr++;
            }
        }
        return true;
    }
    static int alias(int n, int copies, int k) { return n - copies + (7 * k + 11) % copies; }

    // Each group of 32 lanes performs one shared-memory lookup. Prefer
    // unoccupied banks, then the next free slot. No online rank or mask.
    void assign(int n, int copies) {
        U32 r[64], s[64];
        U64 free_r = nr == 64 ? ~U64(0) : (U64(1) << nr) - 1;
        U64 free_s = ns == 64 ? ~U64(0) : (U64(1) << ns) - 1;
        for (int j = 0; j < 8; j++) {
            auto at = [&](int l) -> U32 & { return id[j / 4 * 128 + l * 4 + j % 4]; };
            U32 used = 0, busy = 0, seen = 0, change = 0;
            for (int l = 0; l < 32; l++) {
                U32 k = at(l);
                if (k >= unsigned(n))
                    continue;
                U32 bit = 1u << (k % 32);
                if (k < unsigned(copies))
                    seen |= bit;
                else {
                    busy |= used & bit;
                    used |= bit;
                }
            }
            while (seen) {
                int k = __builtin_ctz(seen);
                seen &= seen - 1;
                U32 bit = 1u << k, other = 1u << (alias(n, copies, k) % 32);
                if ((used & bit) && (!(used & other) || ((busy & bit) && !(busy & other)))) {
                    change |= bit;
                    bit = other;
                }
                busy |= used & bit;
                used |= bit;
            }
            for (int l = 0; l < 32; l++) {
                U32 &k = at(l);
                if (k < unsigned(copies) && (change & (1u << k)))
                    k = alias(n, copies, k);
                if (k < unsigned(n + 64))
                    continue;
                U64 avail = free_r & ~(U64(used) | (U64(used) << 32));
                int b = __builtin_ctzll(avail ? avail : free_r);
                r[b] = raw[k - n - 64];
                used |= 1u << (b & 31);
                free_r ^= U64(1) << b;
                k = n + 64 + b;
            }
            for (int l = 0; l < 32; l++) {
                U32 &k = at(l);
                if (k < unsigned(n) || k >= unsigned(n + 64))
                    continue;
                U64 avail = free_s;
                while (avail && (used & (1u << (31 - (__builtin_ctzll(avail) & 31)))))
                    avail &= avail - 1;
                int b = __builtin_ctzll(avail ? avail : free_s);
                s[b] = small[n + 63 - k];
                used |= 1u << (31 - (b & 31));
                free_s ^= U64(1) << b;
                k = n + 63 - b;
            }
        }
        std::memcpy(raw, r, nr * 4);
        std::memcpy(small, s, ns * 4);
    }

    void store(Bytes &dst, int p, int f, Layout l) const {
        for (int lane = 0; lane < 32; lane++)
            for (int j = 0; j < 2; j++) {
                const U32 *v = id + j * 128 + lane * 4;
                U32 code;
                if (bits(f) == 8) {
                    U32 x = v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24);
                    code = (x << 2) | (x >> 30);
                } else {
                    code = (v[0] << 5) | (v[1] << 14) | (v[2] << 23) | (v[3] >> 4);
                    dst[l.high + p * 32 + lane] |= Byte((v[3] & 15) << (4 * j));
                }
                write(dst.data() + start_size + p * 256 + 8 * lane + 4 * j, code);
            }
        if (raws(f) == 64 && (dst.size() / 4 + (ns + 1) / 2) % 2)
            append<U32>(dst, 0);
        if (f == Fixed8) {
            for (int j = 0; j < ns; j++)
                write(dst.data() + l.high + 128 * p + 2 * (63 - j), Word(small[j]));
        } else {
            if (ns & 1)
                append<Word>(dst, 0);
            for (int j = ns - 1; j >= 0; j--)
                append<Word>(dst, small[j]);
        }
        U32 offset = U32((dst.size() - l.tail) / 4);
        write(dst.data() + l.tail + 4 * p, offset);
        for (int j = 0; j < nr; j++)
            append(dst, raw[j]);
    }
};

constexpr U32 magic = 0x02445047; // GPD, version 2
constexpr size_t padded(size_t x) {
    return (x + 127) & ~size_t(127);
}

template <bool reverse> void order(Word *out, const Word *in, int count, int d) {
    for (int i = 0; i < count; i += 2) {
        int src = position(i / 512, (i / 2) % 256, d);
        std::memcpy(out + (reverse ? src : i), in + (reverse ? i : src), 4);
    }
}

bool encode(Bytes &dst, int n, int d, const Word *a, const Word *b, int f, int copies) {
    const int count = n * d;
    dst.resize(start_size);
    if (f == U8S) {
        std::vector<Word> root(count), target(count);
        order<false>(root.data(), a, count, d);
        order<false>(target.data(), b, count, d);
        auto payload = u8s::encode(root.data(), target.data(), count);
        dst.insert(dst.end(), payload.begin(), payload.end());
    } else {
        Layout l(f, count);
        l.table += start_size;
        l.high += start_size;
        l.tail += start_size;
        dst.reserve(l.tail + count / 3);
        dst.resize(l.tail + count / 512 * 4 + 128);
        Dictionary dict(a, b, count);
        const auto entries = common(f);
        for (int j = 0; j < copies; j++)
            dict.values[Packet::alias(entries, copies, j)] = dict.values[j];
        std::memcpy(dst.data() + l.table, dict.values.data(), entries * 4);
        for (int p = 0; p < count / 512; p++) {
            Packet packet;
            if (!packet.fill(a, b, p, d, dict, f, copies))
                return false;
            packet.assign(entries, copies);
            packet.store(dst, p, f, l);
        }
        dst.resize(dst.size() + 4 * raws(f));
    }
    U32 header[] = {magic, U32(n), U32(d), U32(f), U32(copies), U32(dst.size())};
    std::memcpy(dst.data(), header, sizeof header);
    dst.resize(padded(dst.size()));
    return true;
}

// Independent scalar expansion. Decode in row-major order so a mismatch in
// the encoder's MMA lane permutation is visible in round-trip tests.
bool decode(Word *out, int n, int d, const Word *a, const Byte *src, size_t length) {
    if (length < start_size)
        return false;
    U32 h[6];
    std::memcpy(h, src, sizeof h);
    if (h[0] != magic || h[1] != U32(n) || h[2] != U32(d) || h[3] > Wide9 ||
        (h[4] != 0 && h[4] != 16 && h[4] != 24 && h[4] != 32) || (!h[3] && h[4]) || h[5] <= start_size ||
        length != padded(h[5]))
        return false;
    const size_t bytes = h[5] - start_size;
    int f = h[3], count = n * d;
    src += start_size;
    if (f == U8S) {
        std::vector<Word> root(count), target(count);
        order<false>(root.data(), a, count, d);
        if (!u8s::decode(src, bytes, root.data(), target.data(), count))
            return false;
        order<true>(out, target.data(), count, d);
        return true;
    }
    Layout l(f, count);
    const int base = common(f);
    if (bytes < l.tail + count / 512 * 4 + 128 + 4 * raws(f))
        return false;
    const Byte *side = src + l.tail;
    const size_t words = (bytes - l.tail) / 4;
    if ((bytes - l.tail) % 4)
        return false;
    U32 table[512];
    std::memcpy(table, src + l.table, 4 * base);
    size_t last = count / 512 + 32;
    for (int p = 0; p < count / 512; p++) {
        size_t off = read<U32>(side + p * 4);
        if (off < last || off + raws(f) > words || (raws(f) == 64 && off % 2))
            return false;
        const Byte *end = side + off * 4;
        for (int j = 0; j < 64; j++) {
            const Byte *v = (f == Fixed8 ? src + l.high + 128 * p : end - 128) + 2 * j;
            table[base + j] = U32(v[0] - 128) + (U32(v[1] - 128) << 16);
        }
        std::memcpy(table + base + 64, end, 4 * raws(f));
        unsigned ns = 0, nr = 0;
        for (int row = 0; row < 16; row++)
            for (int col = 0; col < 32; col += 2) {
                int lane = 4 * (row % 8) + (col % 8) / 2, part = col / 16;
                int k = (col / 8 % 2) * 2 + row / 8;
                U32 v = read<U32>(src + p * 256 + lane * 8 + part * 4);
                int code;
                if (bits(f) == 8)
                    code = (((v >> 2) | (v << 30)) >> (8 * k)) & 255;
                else if (k < 3)
                    code = (v >> (5 + 9 * k)) & 511;
                else
                    code = ((v & 31) << 4) | ((src[l.high + p * 32 + lane] >> (4 * part)) & 15);
                if (code >= base + 64)
                    nr = std::max(nr, unsigned(code - base - 63));
                else if (code >= base)
                    ns = std::max(ns, unsigned(base + 64 - code));
                int pos = (p / (d / 32) * 16 + row) * d + p % (d / 32) * 32 + col;
                write(out + pos, read<U32>(a + pos) + table[code]);
            }
        size_t expected = last + (f == Fixed8 ? 0 : (ns + 1) / 2);
        if (raws(f) == 64)
            expected += expected % 2;
        if (off != expected)
            return false;
        last = off + nr;
    }
    return last + raws(f) == words;
}

// Direct12 stores low bytes and complementary high nibbles separately.
// The GPU consumes two x16 fragments at once and uses lane-relative escapes.
void reorder(Byte *dst, const Byte *src, int count, size_t size) {
    std::memcpy(dst + 3 * count / 2, src + 3 * count / 2, size - 3 * count / 2);
    for (int i = 0; i < count; i += 512)
        for (int j = 0; j < 2; j++)
            for (int lane = 0; lane < 32; lane++) {
                int t = i + j * 256 + lane * 8;
                Byte *packet = dst + 3 * i / 2;
                Byte *low = packet + lane * 16 + j * 8;
                std::memcpy(low, src + t, 8);
                std::memcpy(packet + 512 + lane * 8 + j * 4, src + count + t / 2, 4);
                if (!read<U32>(low))
                    write(low + 4, read<U32>(low + 4) - lane);
            }
}
} // namespace pair_delta

using namespace pair_delta;

extern "C" int pd_reorder(Byte *out, const Byte *src, int count, size_t size) {
    if (!out || !src || out == src || count <= 0 || count % 512 || count > (1 << 29) ||
        size < 3 * size_t(count) / 2 || size % 16)
        return 1;
    reorder(out, src, count, size);
    return 0;
}
extern "C" int pd_pack(int n, int d, const Word *root, const Word *target, int f, int copies,
                       Byte **data, size_t *size) {
    if (!shape(n, d) || !root || !target || !data || !size || f < 0 || f > Wide9 ||
        (copies != 0 && copies != 16 && copies != 24 && copies != 32) || (!f && copies))
        return 1;
    *data = nullptr;
    *size = 0;
    try {
        Bytes dst;
        if (!encode(dst, n, d, root, target, f, copies))
            return 2;
        *data = static_cast<Byte *>(std::malloc(dst.size()));
        if (!*data)
            return 3;
        *size = dst.size();
        std::memcpy(*data, dst.data(), *size);
        return 0;
    } catch (...) {
        return 3;
    }
}
extern "C" int pd_unpack(int n, int d, const Word *root, const Byte *data, size_t size, Word *out) {
    if (!shape(n, d) || !root || !out || !data)
        return 1;
    try {
        return decode(out, n, d, root, data, size) ? 0 : 2;
    } catch (...) {
        return 3;
    }
}
extern "C" void pd_free(void *data) {
    std::free(data);
}
