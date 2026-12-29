// Exact ordered BF16 distances, using the same order as t2::ordered.
// This is a diagnostic. C itself still uses its original pair-addition codes.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace {
inline int ordered(uint16_t bits) {
    return (bits & 0x8000) ? (bits ^ 0xffff) : (bits ^ 0x8000);
}
} // namespace

// Index by the exact unsigned magnitude of the reference, sign change, and
// bit length of the absolute distance. Store both frequency and total distance.
extern "C" int magnitude(const uint16_t *base, const uint16_t *target, size_t n,
                         int64_t *out) {
    if (!base || !target || !out || !n || n > UINT32_MAX)
        return 1;
    std::fill_n(out, 32768 * 2 * 17 * 2, int64_t{0});
    for (size_t i = 0; i < n; ++i) {
        const unsigned a = base[i], b = target[i];
        if ((a & 0x7f80) == 0x7f80 || (b & 0x7f80) == 0x7f80)
            continue;
        const unsigned d = std::abs(ordered(a) - ordered(b));
        const unsigned width = d ? std::numeric_limits<unsigned>::digits - __builtin_clz(d) : 0;
        const unsigned sign_flip = (a ^ b) >> 15;
        auto *bin = out + (((a & 0x7fff) * 2 + sign_flip) * 17 + width) * 2;
        ++bin[0];
        bin[1] += d;
    }
    return 0;
}

// Per-projection counts. Each row has bins for target - base from -65535
// through +65535. Keep non-finite pairs separate for the old scan audit.
extern "C" int histogram(const uint16_t *base, const uint16_t *target, size_t n,
                         uint32_t *counts) {
    if (!base || !target || !counts || !n || n > UINT32_MAX)
        return 1;
    constexpr int offset = 65535, bins = 2 * offset + 1;
    std::fill_n(counts, 3 * bins, 0u);
    for (size_t i = 0; i < n; ++i) {
        const auto a = base[i], b = target[i];
        const bool invalid = (a & 0x7f80) == 0x7f80 || (b & 0x7f80) == 0x7f80;
        const int row = invalid ? 2 : ((a ^ b) >> 15);
        ++counts[row * bins + offset + ordered(b) - ordered(a)];
    }
    return 0;
}

// The six output words are changed, p50, p90, p99, p99.9 and max.
// Include zero distances. Signed zeros are adjacent and count as different.
extern "C" int measure(const uint16_t *a, const uint16_t *b, size_t n, uint64_t *out) {
    if (!a || !b || !n || !out)
        return 1;
    constexpr size_t bins = 65536;
    auto *hist = static_cast<uint64_t *>(std::calloc(bins, sizeof(uint64_t)));
    if (!hist)
        return 2;
    for (size_t i = 0; i < n; ++i)
        ++hist[std::abs(ordered(a[i]) - ordered(b[i]))];

    out[0] = n - hist[0];
    size_t q = 1, i = 0;
    uint64_t cumulative = hist[0];
    // Nearest-rank percentiles, without overflowing n * p.
    constexpr size_t levels[] = {500, 900, 990, 999, 1000};
    for (size_t p : levels) {
        const size_t rank = n / 1000 * p + (n % 1000 * p + 999) / 1000;
        while (cumulative < rank)
            cumulative += hist[++i];
        out[q++] = i;
    }
    std::free(hist);
    return 0;
}
