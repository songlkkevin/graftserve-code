#pragma once
#include "pair_lut.hpp"
#include <cstring>

// CPU accessors for unaligned pair fields in all byte-oriented streams.
namespace pair_lut {
template <class T> T read(const void *src) {
    T v;
    std::memcpy(&v, src, sizeof v);
    return v;
}
template <class T> void put(void *dst, T v) {
    std::memcpy(dst, &v, sizeof v);
}
inline bool valid_shape(int n, int d) {
    return n > 0 && d > 0 && !(n % 16 || d % 64) && std::size_t(n) * d <= 1 << 29;
}
inline int pos(int p, int lane, int j, int d) {
    return (p / (d / 32) * 16 + lane / 4 + (j & 1) * 8) * d + (p % (d / 32)) * 32 + lane % 4 * 2 +
           (j / 4) * 16 + (j % 4 / 2) * 8;
}
} // namespace pair_lut
