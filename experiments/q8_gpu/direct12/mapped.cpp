// Paired C with multiple bank choices for frequent values. The four words
// in each MMA fragment retain their original order. IDs refer to a single
// 256/512-entry shared table per warp, with a bounded private suffix.
#include "mapped_banks.hpp"
#include <cassert>
#include <cstdlib>
#include <new>
using namespace pair_lut;
namespace {
using namespace flat_detail;
// With no extension selected the encoder emits precisely the original profiles.
#ifdef GS_MAPPED_EXTRA
constexpr int extra_pairs = GS_MAPPED_EXTRA;
static_assert(extra_pairs >= 0 && extra_pairs <= 160);
#else
constexpr int extra_pairs = 0;
#endif
#ifdef GS_MAPPED_BALANCED
constexpr bool balance = true;
#else
constexpr bool balance = false;
#endif
constexpr U mapped_magic = 0x43501020u;

// The common prefix is independent of packet contents. A hot pair can be
// assigned to multiple banks. Identical requests in a warp use one slot.
struct Aliases {
    const int slots;
    int idx[512][5] = {};
    int links[512] = {};
    U table[512] = {};
    Aliases(const Palette &p, int k, int repeat) : slots(k - repeat) {
        assert(slots >= 32 && repeat <= 128 && k <= 416 && (repeat & 15) == 0);
        for (int j = 0; j < slots; ++j) {
            idx[j][links[j]++] = j;
            table[j] = p.tab[j];
        }
        for (int x = 0; x < repeat; ++x) {
            int j = x % 32;
            int offset = repeat == 16 ? x : (x & ~31) + ((x + 11 + 9 * (x >> 5)) & 31);
            idx[j][links[j]++] = slots + offset;
            table[slots + offset] = p.tab[j];
        }
    }
    // Find an augmenting path from this value to an unused bank.
    bool occupy(int key, int *owner, int *value, U &used) const {
        for (int pass = 0; pass < 2; pass++)
            for (int j = 0; j < links[key]; j++) {
                int x = idx[key][j], bank = x & 31;
                if (used & (1u << bank))
                    continue;
                int orig = owner[bank];
                if (pass == 0 && orig != -1)
                    continue;
                used |= 1u << bank;
                if (orig < 0 || occupy(orig, owner, value, used)) {
                    owner[bank] = key;
                    value[key] = x;
                    return true;
                }
            }
        return false;
    }
    int pick(Banks &b, int key) const {
        int v = key, score = 3;
        for (int i = 0; i < links[key]; i++) {
            const int x = idx[key][i];
            const U bit = 1u << (x & 31);
            if (!(b.lo & bit))
                return x;
            int y = 1 + !!(b.hi & bit);
            if (y < score) {
                v = x;
                score = y;
            }
        }
        return v;
    }
};

// The low signed byte borrows from the high half on a negative delta.
// Fold that borrow into the stored byte so the device needs just one PRMT.
// If the high byte would become -129, take the full 32-bit correction.
bool fits_short(int v) { return v >= 0 && !((v & 255) < 128 && v < 256); }
U signed_pair(int v) { return U(v ^ 0x8080) - ((v & 255) < 128 ? 256 : 0); }
U decode_pair(const B *p) { return U(W(int8_t(p[0]))) | (U(W(int8_t(p[1]))) << 16); }

bool pack(const W *a, const W *b, int n, int d, const Palette &p, int s, int cap, std::vector<B> &z,
          L *stats, int copies, int raw) {
    int base = 2 * s - raw, K = base - cap;
    // Retain C's aligned stream sections. Include table padding and guard
    // bytes in every size measurement, even for a sparse matrix.
    int body = 128 + 16 * s, high = body + n * d / 2, dir = high + (s == 256 ? n * d / 16 : 0);
    int t = n * d / 512, side = dir + 4 * t + (raw == 32 ? 256 : 384);
    z.clear();
    z.reserve(side + n * d / 2);
    z.resize(side, 0);
    Aliases map(p, K, copies);
    std::memcpy(z.data() + 128, map.table, K * 4);
    int link[8][512];
    int marks[8][512] = {};
    L nshort = 0, nraw = 0;
    int maxs = 0, maxr = 0;
    for (int i = 0; i < t; i++) {
        U ids[256], shorts[256], raws[256];
        Banks busy[8];
        int sq[256], rq[256], ns = 0, nr = 0;
        int duplicate[256], ndup = 0, provisional[256], needs[256], ne = 0;
        for (int k = 0; k < 8; k++) {
            int flex[32], nf = 0, value[512], owner[32];
            std::fill_n(owner, 32, -1);
            for (int l = 0; l < 32; l++) {
                int q = 32 * k + l, j = pos(i, l, k, d);
                int v = key(a[j], a[j + 1], b[j], b[j + 1]);
                int id = v < 0 ? 65536 : p.id[v];
                if (id < map.slots) {
                    if (marks[k][id] == i + 1) {
                        duplicate[ndup++] = q;
                        ids[q] = link[k][id];
                        continue;
                    }
                    marks[k][id] = i + 1;
                    link[k][id] = q;
                    ids[q] = id;
                    provisional[q] = v;
                    if (map.links[id] > 1)
                        flex[nf++] = q;
                    else if (owner[id & 31] < 0) {
                        owner[id & 31] = id;
                        busy[k].mark(id);
                    } else
                        needs[ne++] = q;
                } else if (ns < cap && fits_short(v)) {
                    shorts[ns] = signed_pair(v);
                    sq[ns++] = q;
                } else {
                    raws[nr] = read<U>(b + j) - read<U>(a + j);
                    rq[nr++] = q;
                }
            }
            for (int x = 0; x < nf; x++) {
                int q = flex[x], id = ids[q];
                U used = 0;
                if (!map.occupy(id, owner, value, used)) {
                    needs[ne++] = q;
                    flex[x] = -1;
                }
            }
            for (int x = 0; x < nf; x++)
                if (flex[x] >= 0) {
                    int q = flex[x];
                    ids[q] = value[ids[q]];
                    busy[k].mark(ids[q]);
                }
        }
        // Use remaining short slots for collisions only after placing
        // required corrections. These optional copies cannot cause overflow.
        const int budget = raw == 32 ? 48 : extra_pairs;
        const int credit = std::min(cap - ns, budget);
        const bool constrained = balance && ne > credit && credit != 0;
        bool keep[256];
        if (constrained)
            mark_copies(map, busy, needs, ne, ids, provisional, credit, keep, fits_short);
        for (int k = 0; k < ne; k++) {
            int q = needs[k], v = provisional[q];
            bool take = constrained ? keep[k] : (k < budget && ns < cap && fits_short(v));
            if (take) {
                shorts[ns] = signed_pair(v);
                sq[ns++] = q;
            } else {
                if (!constrained)
                    ids[q] = map.pick(busy[q / 32], ids[q]);
                busy[q / 32].mark(ids[q]);
            }
        }
        if (nr > raw)
            return false;
        U pivot = z.size() + 4 * ((ns + 1) / 2);
        z.resize(pivot + 4 * nr);
        // Directory entries contain word offsets. An extended packet
        // sets one high bit for each extra group of 32 raw corrections.
        put(z.data() + dir + i * 4,
            pivot / 4 | (nr > 32 ? 0x80000000u : 0u) | (nr > 64 ? 0x40000000u : 0u));
        auto place = [&](int *order, int count, int first, U *data, int stride, B *out) {
            if constexpr (balance)
                arrange_balanced(ids, busy, order, count, first, data, stride, out);
            else
                arrange(ids, busy, order, count, first, data, stride, out);
        };
        place(rq, nr, base, raws, 4, z.data() + pivot);
        place(sq, ns, base - ns, shorts, 2, z.data() + pivot - 2 * ns);
        for (int x = 0; x < ndup; x++) {
            int q = duplicate[x];
            ids[q] = ids[ids[q]];
        }
        for (int l = 0; l < 32; l++) {
            U top = 0;
            for (int j = 0; j < 2; j++) {
                int sh = s == 256 ? 9 : 8;
                L bits = 0;
                for (int k = 0; k < 4; k++)
                    bits |= L(ids[128 * j + 32 * k + l]) << (k * sh);
                // Rotate once offline to save the first address shift on the GPU.
                U low = bits;
                put(z.data() + body + i * 256 + 4 * (2 * l + j), (low << 2) | (low >> 30));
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
    U head[] = {mapped_magic, U(n), U(d), U(s), U(z.size()), U(K), U(cap), U(raw)};
    std::memcpy(z.data(), head, sizeof(head));
    z.resize((z.size() + 512 + 127) / 128 * 128);
    L report[] = {s == 256 ? 9ull : 8ull, nshort, nraw, L(maxr), L(maxs), L(cap), L(raw), L(K)};
    std::copy_n(report, 8, stats);
    return true;
}
} // namespace

extern "C" int encode_mapped(const W *a, const W *b, int n, int d, int width, L *stats, B **buf,
                             size_t *size) {
    if (!a || !b || !buf || !size || !stats || !valid_shape(n, d) || width != 0)
        return 1;
    *buf = nullptr;
    *size = 0;
    try {
        std::vector<B> z;
        Palette p(a, b, n * d);
        struct Option {
            int slots, limit, copies, raw;
        };
        // Try a narrower packet before growing the repair area. Additional
        // profiles are opt-in because the device must support codes 213/215.
        constexpr Option options[] = {
            {128, 64, 16, 32}, {128, 64, 0, 32},  {256, 64, 96, 32}, {256, 64, 64, 32},
            {256, 64, 32, 32}, {256, 96, 32, 32}, {256, 96, 16, 32}, {256, 96, 0, 32},
#ifdef GS_MAPPED_EXTRA
            {256, 128, 0, 64}, {256, 160, 0, 96},
#endif
        };
        for (auto t : options) {
            if (!pack(a, b, n, d, p, t.slots, t.limit, z, stats, t.copies, t.raw))
                continue;
            *buf = static_cast<B *>(std::malloc(z.size()));
            if (!*buf)
                return 2;
            *size = z.size();
            std::memcpy(*buf, z.data(), *size);
            return 0;
        }
    } catch (const std::bad_alloc &) {
        return 2;
    }
    return 3; // No bounded table fits. Keep C for the *entire* matrix.
}
extern "C" int decode_mapped(const W *a, const B *data, size_t len, W *out, int n, int d) {
    if (!a || !out || !data || !valid_shape(n, d) || len < 128 || read<U>(data) != mapped_magic ||
        read<U>(data + 4) != U(n) || read<U>(data + 8) != U(d))
        return 1;
    U s = read<U>(data + 12), used = read<U>(data + 16), K = read<U>(data + 20);
    U cap = read<U>(data + 24), raw = read<U>(data + 28);
    if ((s != 128 && s != 256) ||
        !((raw == 32 && (cap == 64 || (cap == 96 && s == 256))) ||
          (s == 256 && ((cap == 128 && raw == 64) || (cap == 160 && raw == 96)))) ||
        K != 2 * s - raw - cap || Layout::align(std::size_t(used) + 512) != len)
        return 1;
    const int base = int(2 * s - raw);
    int body = 128 + 16 * s, high = body + n * d / 2, dir = high + (s == 256 ? n * d / 16 : 0);
    std::size_t end = dir + 4 * (n * d / 512) + (raw == 32 ? 256 : 384);
    if (used < end || used % 4)
        return 1;
    if (std::any_of(data + 32, data + 128, [](B v) { return v; }) ||
        std::any_of(data + used, data + len, [](B v) { return v; }))
        return 1;
    for (int i = 0; i < n * d / 512; i++) {
        U entry = read<U>(data + dir + 4 * i);
        std::size_t pivot = std::size_t(entry & 0x3fffffffu) * 4;
        if (pivot < end || pivot > end + 2 * cap || pivot > used)
            return 1;
        std::size_t prior = end;
        end = pivot;
        for (int l = 0; l < 32; l++)
            for (int j = 0; j < 2; j++) {
                U z = read<U>(data + body + i * 256 + 4 * (2 * l + j));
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
                          : x < base ? decode_pair(data + pivot - 2 * (base - x))
                                     : read<U>(data + pivot + 4 * (x - base));
                    int q = pos(i, l, 4 * j + k, d);
                    put(out + q, v + read<U>(a + q));
                }
            }
        const auto nr = (end - pivot) / 4;
        if (bool(entry & 0x80000000u) != (nr > 32) || bool(entry & 0x40000000u) != (nr > 64))
            return 1;
    }
    return end == used ? 0 : 1;
}
extern "C" void free_mapped(B *p) { free(p); }
