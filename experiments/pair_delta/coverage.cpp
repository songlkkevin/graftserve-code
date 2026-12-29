// Exact capacity accounting. Keep diagnostic full scans out of the hot packer.
#include "codec.cpp"

extern "C" int pd_coverage(int n, int d, const Word *a, const Word *b, std::uint64_t *stats) {
    if (!shape(n, d) || !a || !b || !stats)
        return 1;
    try {
        Dictionary dict(a, b, n * d);
        // Results repeat for Pair8, Wide9, and both with no duplicate common slots.
        constexpr int limits[] = {common(Pair8) - 16, common(Wide9) - 24, common(Pair8), common(Wide9)};
        static_assert(limits[0] == 144 && limits[1] == 360);
        std::uint64_t counts[4][8] = {};
        std::uint64_t optimistic[5] = {};
        for (int r = 0; r < n; r += 16)
            for (int c = 0; c < d; c += 32) {
                unsigned misses[4] = {}, raw[4] = {};
                for (int i = r; i < r + 16; i++)
                    for (int j = c; j < c + 32; j += 2) {
                        int pos = i * d + j;
                        int x = b[pos] - a[pos], y = b[pos + 1] - a[pos + 1];
                        int k = Dictionary::bin(x, y);
                        unsigned rank = k < 0 ? ~0u : unsigned(dict.index[k]);
                        bool full = (unsigned(x + 128) | unsigned(y + 128)) >= 256;
                        for (int h = 0; h < 4; h++) {
                            misses[h] += rank >= unsigned(limits[h]);
                            raw[h] += full && rank >= unsigned(limits[h]);
                        }
                    }
                // Cost of the cheaper raw payload per packet, with free selection,
                // no dictionary, no padding, no offset table or guard charges.
                int original = 512;
                for (int y = r; y < r + 8; y++)
                    for (int x = c; x < c + 32; x += 2) {
                        int i = y * d + x, k = i + 8 * d;
                        auto bad = [&](int pos, int cutoff) {
                            return ((a[pos] ^ b[pos]) & 0x8000) ||
                                   unsigned(int(b[pos]) - a[pos] + 128 - cutoff) >=
                                       unsigned(256 - cutoff);
                        };
                        if (bad(i, 0) || bad(i + 1, 0) || bad(k, 0) || bad(k + 1, 16))
                            original += 8;
                    }
                optimistic[0] += original;
                unsigned best = unsigned(original), winner = 2;
                for (int h = 0; h < 4; h++) {
                    unsigned cap = h % 2 ? 64 : 32;
                    auto &z = counts[h];
                    // Only the first 64 small additions use a short slot.
                    // All remaining misses, including large ones, require raw slots.
                    unsigned small = std::min(64u, misses[h] - raw[h]);
                    bool fail = misses[h] - small > cap;
                    z[0] += fail;
                    z[1] += raw[h] > cap;
                    z[2] += misses[h] > 64 + cap;
                    z[3] = std::max(z[3], std::uint64_t(misses[h]));
                    z[4] = std::max(z[4], std::uint64_t(raw[h]));
                    z[5] += misses[h];
                    z[6] += raw[h];
                    if (!fail) {
                        unsigned cost = (h % 2 ? 288 : 256) + small * 2 + (misses[h] - small) * 4;
                        if (h < 2 && cost < best) {
                            best = cost;
                            winner = h;
                        }
                        if (h % 2)
                            z[7] = (z[7] + (small + 1) / 2 + 1) & ~std::uint64_t(1);
                        else
                            z[7] += (small + 1) / 2;
                        z[7] += misses[h] - small;
                    }
                }
                optimistic[1] += best;
                optimistic[2 + winner]++;
            }
        for (int h = 0; h < 4; h++) {
            int f = h % 2 ? Wide9 : Pair8;
            auto &z = counts[h];
            size_t count = n * d;
            z[7] = z[0] ? 0
                        : padded(start_size + Layout(f, count).tail +
                                 4 * (count / 512 + 32 + z[7] + raws(f)));
        }
        std::memcpy(stats, counts, sizeof counts);
        std::memcpy(stats + 32, optimistic, sizeof optimistic);
        return 0;
    } catch (...) {
        return 3;
    }
}
