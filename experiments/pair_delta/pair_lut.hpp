#pragma once
#include <cstddef>
#include <cstdint>

namespace pair_lut {
using U = std::uint32_t;
using W = std::uint16_t;
using B = std::uint8_t;
using L = std::uint64_t;
constexpr U plain_magic = 0x05474250;
constexpr U context_magic = 0x76474250;
constexpr U palette_magic = 0x73474250;
constexpr U palette_context_magic = 0x75474250;
constexpr U stream_magic(bool ctx, bool palette) {
    return palette ? (ctx ? palette_context_magic : palette_magic) : (ctx ? context_magic : plain_magic);
}
// One bit for every PRMT selector pointing to an unsigned input byte.
#ifdef __CUDACC__
__host__ __device__
#endif
    constexpr U literal_selectors(U op) {
    return ~((op >> 2) | (op >> 3)) & 0x1111u;
}
constexpr U bias = 0x00100010;
constexpr int correction_bits = 7;
constexpr int header = 128;
constexpr int guard = 512;

struct Layout {
    std::size_t table, primary, low, index, side;
    static constexpr std::size_t align(std::size_t n) { return (n + 127) & ~std::size_t(127); }
    constexpr Layout(int count, int w, bool context)
        : table(header), primary(align(header + ((context ? 16u : 4u) << w))),
          low(align(primary + std::size_t(count) * w / 16)),
          index(align(low + std::size_t(count / 1024) * (context ? 4 * correction_bits : 32))),
          side(align(index + std::size_t(count / 1024) * 4)) {}
};

// A mask bit per pair replaces the fixed-width primary stripes. The
// second 256 table words expand a mask to two byte-permute selectors.
constexpr U sparse_magic = 0x73475331;
struct SparseLayout {
    std::size_t table, primary, low, index, side;
    explicit constexpr SparseLayout(int count)
        : table(header), primary(header + 2048), low(Layout::align(primary + std::size_t(count) / 16)),
          index(Layout::align(low + std::size_t(count) / 32)),
          side(Layout::align(index + std::size_t(count) / 256)) {}
};
} // namespace pair_lut
