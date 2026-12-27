#pragma once
#include "pair_io.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

// Deterministic dictionary and private slot placement for the single-table C layouts.
namespace flat_detail {
using namespace pair_lut;
inline int key(W u, W v, W x, W y) {
    int a = int(x) - u + 128, b = int(y) - v + 128;
    if (((U)a | (U)b) >= 256)
        return -1;
    return a + 256 * b;
}
inline U expand(int k) { return U((k & 255) - 128) + (U((k >> 8) - 128) << 16); }
// Assign the rare pairs to free banks first. Repeated common values are
// shared-memory broadcasts and count only once.
struct Banks {
    U lo = 0, hi = 0;
    void mark(int ix) {
        U m = 1u << (ix & 31);
        hi |= lo & m;
        lo |= m;
    }
    int pick(int lane, U avail) {
        U ok = avail & ~lo;
        if (!ok)
            ok = avail & ~hi;
        if (!ok)
            ok = avail;
        auto t = ok & (~0u << lane);
        return __builtin_ctz(t ? t : ok);
    }
};
struct Palette {
    int id[65536];
    U tab[512]{};
    Palette(const W *a, const W *b, int n) {
        int cnt[65536] = {};
        std::vector<int> top;
        std::fill_n(id, 65536, 65536);
        for (int i = 0; i < n; i += 2) {
            int k = key(a[i], a[i + 1], b[i], b[i + 1]);
            if (k >= 0 && !cnt[k]++)
                top.push_back(k);
        }
        int e = std::min(512, int(top.size()));
        std::partial_sort(top.begin(), top.begin() + e, top.end(),
                          [&](int i, int j) { return cnt[i] != cnt[j] ? cnt[i] > cnt[j] : i < j; });
        for (int i = 0; i < e; i++) {
            id[top[i]] = i;
            tab[i] = expand(top[i]);
        }
    }
};
inline void arrange(U *ids, Banks *busy, int *order, int n, int first, U *data, int stride,
                    B *out) {
    if (!n)
        return;
    U avail = 0;
    U cnt[32] = {};
    for (int i = first; i < first + n; i++) {
        cnt[i & 31]++;
        avail |= 1u << (i & 31);
    }
    for (int i = 0; i < n; i++) {
        int q = order[i], col = q / 32, lane = q & 31;
        int bank = busy[col].pick(lane, avail);
        int ix = ((bank - first) & 31) + 32 * (--cnt[bank]);
        if (!cnt[bank])
            avail ^= 1u << bank;
        busy[col].mark(bank);
        ids[q] = first + ix;
        std::memcpy(out + stride * ix, data + i, stride);
    }
}

} // namespace flat_detail
