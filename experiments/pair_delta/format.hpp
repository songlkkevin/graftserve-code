#pragma once
#include <cstdint>
#include <cstddef>

namespace pair_delta {
using Byte = std::uint8_t;
using Word = std::uint16_t;
using U32 = std::uint32_t;

// One matrix has one format. Codes address a warp-local table of packed
// uint32 additions. The last 64 + raw slots are rewritten for each packet.
enum Format : int { U8S = 0, Pair8 = 1, Fixed8 = 2, Wide9 = 3 };

constexpr int bits(int f) {
    return f == Pair8 || f == Fixed8 ? 8 : 9;
}
constexpr int raws(int f) {
    return f == Wide9 ? 64 : 32;
}
constexpr int common(int f) {
    return (1 << bits(f)) - raws(f) - 64;
}
constexpr std::size_t start_size = 128;

// Fixed8 uses the same codes and dictionary as Pair8, with 128 B
// at a fixed address for every 64 packed short additions.
// All segment starts are aligned to 128 B for the Qwen3 dimensions.
// The tail has a 32-word left guard and a raw-sized right guard. Each
// lane can issue both loads, even in packets that need neither segment.
struct Layout {
    std::size_t high, table, tail;
    constexpr Layout(int f, std::size_t count)
        : high(count / 2), table(high + (bits(f) == 9  ? count / 16
                                         : f == Fixed8 ? count / 4
                                                       : 0)),
          tail(table + 4 * common(f)) {}
};
} // namespace pair_delta
