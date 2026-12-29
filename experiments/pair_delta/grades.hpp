#pragma once
#include <cstddef>
#include <cstdint>

namespace graded {
using U = std::uint32_t;
using W = std::uint16_t;
using B = std::uint8_t;
using L = std::uint64_t;
constexpr U magic = 0x01344750;
constexpr int header = 128;

#ifdef __CUDACC__
#define GRADES __host__ __device__ __forceinline__
#else
#define GRADES inline
#endif

// Two symmetric ranges on each side of the direct signed differences.
// A literal stores the entire unsigned addend, including wraparound.
struct Plan {
    int w, mid, wide;
    GRADES int escape() const { return (1 << w) - 1; }
    GRADES int direct() const { return escape() - mid - wide; }
    GRADES int extra(int tag) const {
        return tag < direct() ? 0 : tag < direct() + mid ? 4 : tag < escape() ? 8 : 16;
    }
    GRADES int start(int tag) const {
        int k = direct() / 2;
        if (tag < direct())
            return tag - k;
        if (tag == escape())
            return 0;
        int i = tag - direct(), width = 16, size = mid;
        if (i >= mid) {
            k += mid * 8;
            i -= mid;
            width = 256;
            size = wide;
        }
        return (i < size / 2 ? -k : k + 1) + (i - size / 2) * width;
    }
    bool valid() const {
        return w >= 2 && w <= 6 && mid >= 0 && wide >= 0 && mid < 64 && wide < 64 &&
               !(mid % 2 || wide % 2) && direct() > 0 && direct() + mid * 16 + wide * 256 <= 4096;
    }
};

struct Layout {
    std::size_t primary, offsets, side;
    static constexpr std::size_t align(std::size_t n) { return (n + 127) & ~std::size_t(127); }
    constexpr Layout(int count, int bits)
        : primary(header), offsets(align(header + std::size_t(count) * bits / 8)),
          side(align(offsets + std::size_t(count / 512 + 1) * 4)) {}
};
#undef GRADES
} // namespace graded
