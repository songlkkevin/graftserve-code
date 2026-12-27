#pragma once
#include "flat_base.hpp"

// Optional, entirely offline. Table addresses, capacity and device code
// are unchanged. Each set of 32 lanes performs one lookup at a time.
namespace flat_detail {

// Choose injective slots for each group of 32 simultaneous lookups.
// A bank can contribute once per group and in total as often as there
// are suffix entries in the bank. An augmenting path displaces a prior
// group's choice only after an alternate free slot has been found.
struct Assignment {
    U chosen[8]{}, exclude[8]{};
    // Bit b in spare[t] indicates at least t remaining slots in bank b.
    U spare[10]{};
    int capacity[32]{};
    bool find(int col, U &seen) {
        seen |= 1u << col;
        U allowed = ~(exclude[col] | chosen[col]);
        U free = allowed & spare[1];
        if (free) {
            int t = 1;
            while (free & spare[t + 1])
                free &= spare[++t];
            U bit = free & -free;
            spare[t] ^= bit;
            chosen[col] |= bit;
            return true;
        }
        for (int h = 0; h < 8; h++) {
            U swap = allowed & chosen[h];
            if (swap && !(seen & (1u << h)) && find(h, seen)) {
                U bit = swap & -swap;
                chosen[h] ^= bit;
                chosen[col] |= bit;
                return true;
            }
        }
        return false;
    }
};
inline void arrange_balanced(U *ids, Banks *busy, const int *order, int n, int first, const U *data,
                             int stride, B *out) {
    if (!n)
        return;
    Assignment a;
    int demand[8]{};
    for (int i = 0; i < n; i++) {
        int b = (first + i) & 31;
        a.spare[++a.capacity[b]] |= 1u << b;
        demand[order[i] / 32]++;
    }
    U avail = a.spare[1];
    int assigned[8]{};
    // Try to complete low-demand instructions first. 32*32-32 is
    // the largest feasible score, so the last rank can be skipped.
    constexpr int blocked = 1024;
    int sorted[8], rank[8];
    for (int j = 0; j < 8; j++) {
        a.exclude[j] = busy[j].lo;
        int f = __builtin_popcount(avail & ~busy[j].lo);
        rank[j] = (busy[j].hi != 0 || f < demand[j]) ? blocked : (demand[j] * 32 - f);
        sorted[j] = j;
        for (int i = j; i > 0 && rank[sorted[i - 1]] > rank[sorted[i]]; i--)
            std::swap(sorted[i - 1], sorted[i]);
    }
    for (int h : sorted) {
        if (rank[h] == blocked)
            continue;
        while (assigned[h] < demand[h]) {
            U seen = 0;
            if (!a.find(h, seen)) {
                while (a.chosen[h]) {
                    U bit = a.chosen[h] & -a.chosen[h];
                    int t = 1;
                    while (a.spare[t] & bit)
                        t++;
                    a.spare[t] |= bit;
                    a.chosen[h] ^= bit;
                }
                assigned[h] = 0;
                break;
            }
            ++assigned[h];
        }
    }
    // For the remaining instructions try to finish in two waves.
    for (int h : sorted)
        if (assigned[h] < demand[h]) {
            a.exclude[h] = busy[h].hi;
            while (assigned[h] < demand[h]) {
                U seen = 0;
                if (!a.find(h, seen))
                    break;
                ++assigned[h];
            }
        }
    // Write the matched positions before greedy placement of leftovers.
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < n; i++) {
            int q = order[i], col = q / 32;
            int bank;
            if (!pass) {
                if (!a.chosen[col])
                    continue;
                bank = __builtin_ctz(a.chosen[col]);
                a.chosen[col] &= a.chosen[col] - 1;
            } else {
                if (assigned[col]) {
                    --assigned[col];
                    continue;
                }
                U ok = avail & ~busy[col].hi;
                if (!ok)
                    ok = avail;
                else if (ok & ~busy[col].lo)
                    ok &= ~busy[col].lo;
                int t = 1;
                while (ok & a.spare[t + 1])
                    ok &= a.spare[++t];
                bank = busy[col].pick(q & 31, ok);
                a.spare[t] ^= 1u << bank;
            }
            int ix = ((bank - first) & 31) + 32 * (--a.capacity[bank]);
            if (!a.capacity[bank])
                avail ^= 1u << bank;
            busy[col].mark(bank);
            ids[q] = first + ix;
            std::memcpy(out + stride * ix, data + i, stride);
        }
    }
}

// Assign private copies to the cheapest reductions in the maximum bank
// occupancy. Broadcasts have already been removed by the caller.
template <class Map, class Short>
inline void mark_copies(const Map &map, const Banks *busy, const int *needs, int ne, U *ids,
                        const int *provisional, int credit, bool *keep, Short fits_short) {
    // Decide how many spare entries to spend per warp instruction.
    // A bank hit by one common value needs one level. For a group
    // with a max of three values per bank, remove triples first.
    Banks trial[8];
    std::copy_n(busy, 8, trial);
    unsigned char hits[8][32]{}, cost[8][17]{}, level[256];
    int actions[256], na = 0;
    for (int k = 0; k < ne; k++) {
        int q = needs[k], g = q / 32, b = map.pick(trial[g], ids[q]);
        ids[q] = b;
        trial[g].mark(b);
        int r = ++hits[g][b & 31];
        level[k] = r;
        if (!cost[g][r]++)
            actions[na++] = (r << 3) | g;
    }
    unsigned mask[8]{};
    auto order = [&](int a, int b) {
        int x = cost[a & 7][a >> 3], y = cost[b & 7][b >> 3];
        if (x != y)
            return x < y;
        if ((a >> 3) != (b >> 3))
            return (a >> 3) > (b >> 3);
        return a < b;
    };
    std::sort(actions, actions + na, order);
    int left = credit;
    for (int a = 0; a < na; a++) {
        int c = actions[a], g = c & 7, r = c >> 3;
        if (cost[g][r] > left)
            break;
        left -= cost[g][r];
        mask[g] |= 1u << r;
    }
    for (int k = 0; k < ne; k++) {
        int q = needs[k], g = q / 32;
        bool insert = mask[g] & (1u << level[k]);
        if ((insert || left) && fits_short(provisional[q])) {
            keep[k] = true;
            if (!insert)
                --left;
        } else
            keep[k] = false;
    }
}
} // namespace flat_detail
