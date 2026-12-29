#pragma once
#include "pair_lut.hpp"

namespace split {
using namespace pair_lut;
constexpr U magic = 0x31504c53;
constexpr int capacity = 224;
constexpr int bias_entries = 256;
constexpr int guard_bytes = 256;
constexpr int reverse_guard = 128;
constexpr U wide = 63, literal = ~U(0);

struct Layout {
    size_t choices, common, low, high, index, side;
    Layout(int n, int w)
        : choices(header), common(choices + bias_entries * 8), low(common + capacity * 4),
          high(pair_lut::Layout::align(low + size_t(n) / 2)),
          index(pair_lut::Layout::align(high + size_t(n) * (w - 8) / 16)),
          side(pair_lut::Layout::align(index + size_t(n) / 128) + reverse_guard) {}
};
} // namespace split
