#pragma once
#include "pair_lut.hpp"
namespace c4plane {
using namespace pair_lut;
constexpr U magic = 0x31503443u;
struct Layout {
    size_t masks, low, index, side;
    constexpr Layout(int count, int u)
        : masks(header), low(pair_lut::Layout::align(masks + size_t(count) / 8)),
          index(pair_lut::Layout::align(low + size_t(count) * u / 8)),
          side(pair_lut::Layout::align(index + size_t(count / 256) * 8)) {}
};
} // namespace c4plane
