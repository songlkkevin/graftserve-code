// CPU accounting for lossless XOR remaps. No compressed weights are written.
// Build: c++ -O3 -march=native -std=c++17 -fopenmp -shared -fPIC xor.cpp -o xor.so
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>
#include <omp.h>

namespace {
using Word = uint16_t;
using Count = uint32_t;
using Total = uint64_t;
constexpr int alphabet = 65536, contexts = 16, slots = 272;
constexpr int widths[4][2] = {{0, 4}, {0, 8}, {2, 6}, {4, 8}};

int context(Word base) {
    return std::clamp((base >> 7) & 255, 110, 125) - 110;
}

// The first 272 entries cover *all* normal symbols of any C4 profile.
// Codes outside the dictionary always use an exception with the raw BF16.
void rank_table(const Count *freq, Word *ranks, Count *hist) {
    std::vector<Word> order(alphabet);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + slots, order.end(), [&](Word x, Word y) {
        return freq[x] == freq[y] ? x < y : freq[x] > freq[y];
    });
    for (int i = 0; i < slots; ++i) {
        ranks[order[i]] = i;
        hist[i] += freq[order[i]];
    }
}

struct Plan {
    int u = 0, v = 0, split = 0, limit = 0;
    // Match compression/codec.cpp: choose one profile per matrix before padding.
    void choose(const Count *hist, Total count) {
        Total best = UINT64_MAX;
        for (auto [lo, hi] : widths) {
            int s = 1 << lo, l = s + (1 << hi);
            Total small = std::accumulate(hist, hist + s, Total(0));
            Total big = std::accumulate(hist + s, hist + l, Total(0));
            Total bits = small * lo + big * hi + (count - small - big) * 24;
            if (bits < best) {
                best = bits;
                *this = {lo, hi, s, l};
            }
        }
    }

    Total tile_bytes(int small, int raw) const {
        int ordinary_bits = u * small + v * (256 - small - raw);
        // 4 B directory, 32 B bitmap, 1 or 2 B exception count,
        // raw (position, BF16) and one byte-rounded ordinary stream.
        return 37 + (raw >= 255) + 3 * raw + (ordinary_bits + 7) / 8;
    }
};

enum Metric { Sign, Exponent, HighByte, DirectRaw, RankRaw, ContextRaw, Metrics };
struct Stats {
    Total bytes[3] = {};
    Total tiles[2][Metrics][513] = {};
};
} // namespace

// a,b: raw row-major BF16, dimensions divisible by 16x32.
// hist[65536], tiles[2,6,513], coding[3,3] are zero-initialized uint64 arrays.
extern "C" int xor_stats(const Word *a, const Word *b, int n, int d, Total *hist,
                         Total *tiles, Total *coding) {
    if (n <= 0 || d <= 0 || n % 16 || d % 32 || Total(n) * d > INT32_MAX) return 1;
    int count = n * d, threads = std::min(omp_get_max_threads(), 8);
    constexpr int entries = contexts * alphabet;
    std::vector<Count> freq(entries * threads), pooled(alphabet);
#pragma omp parallel num_threads(threads)
    {
        Count *local = freq.data() + omp_get_thread_num() * entries;
#pragma omp for schedule(static)
        for (int i = 0; i < count; ++i) {
            int x = a[i] ^ b[i];
            ++local[context(a[i]) * alphabet + x];
        }
    }

    std::vector<Word> rank(entries, slots), global(alphabet, slots);
    Count conditional[contexts][slots] = {}, by_rank[slots] = {};
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int c = 0; c < contexts; ++c) {
        Count *f = freq.data() + c * alphabet;
        for (int t = 1; t < threads; ++t)
            for (int x = 0; x < alphabet; ++x)
                f[x] += f[t * entries + x];
        rank_table(f, rank.data() + c * alphabet, conditional[c]);
    }
    for (int c = 0; c < contexts; ++c)
        for (int x = 0; x < alphabet; ++x)
            pooled[x] += freq[c * alphabet + x];
    std::copy(pooled.begin(), pooled.end(), hist);
    rank_table(pooled.data(), global.data(), by_rank);
    for (int c = 1; c < contexts; ++c)
        for (int x = 0; x < slots; ++x)
            conditional[0][x] += conditional[c][x];
    Plan plan[3];
    plan[0].choose(pooled.data(), count);
    plan[1].choose(by_rank, count);
    plan[2].choose(conditional[0], count);

    std::vector<Stats> stats(threads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int row = 0; row < n; row += 16) {
        auto &out = stats[omp_get_thread_num()];
        for (int col = 0; col < d; col += 32) {
            int both[Metrics] = {};
            for (int half = 0; half < 2; ++half) {
                int small[3] = {}, events[Metrics] = {};
                for (int j = 0; j < 16; ++j) {
                    int start = (row + j) * d + col + 16 * half;
                    for (int i = start; i < start + 16; ++i) {
                        Word x = a[i] ^ b[i];
                        events[Sign] += x >> 15;
                        events[Exponent] += (x & 0x7f80) != 0;
                        events[HighByte] += x >= 256;
                        int z[] = {x, global[x], rank[context(a[i]) * alphabet + x]};
                        for (int k = 0; k < 3; ++k) {
                            small[k] += z[k] < plan[k].split;
                            events[DirectRaw + k] += z[k] >= plan[k].limit;
                        }
                    }
                }
                for (int k = 0; k < 3; ++k)
                    out.bytes[k] += plan[k].tile_bytes(small[k], events[DirectRaw + k]);
                for (int m = 0; m < Metrics; ++m) {
                    ++out.tiles[0][m][events[m]];
                    both[m] += events[m];
                }
            }
            for (int m = 0; m < Metrics; ++m)
                ++out.tiles[1][m][both[m]];
        }
    }
    for (int k = 0; k < 3; ++k) {
        int tables[] = {0, 1, contexts};
        coding[3 * k] = plan[k].u;
        coding[3 * k + 1] = plan[k].v;
        // Header including variant/mode IDs, final directory offset, inverse dictionaries.
        coding[3 * k + 2] = 16 + 4 + tables[k] * slots * sizeof(Word);
        for (const auto &s : stats)
            coding[3 * k + 2] += s.bytes[k];
    }
    for (const auto &s : stats)
        for (int r = 0; r < 2; ++r)
            for (int m = 0; m < Metrics; ++m)
                for (int i = 0; i <= 512; ++i)
                    tiles[(r * Metrics + m) * 513 + i] += s.tiles[r][m][i];
    return 0;
}
