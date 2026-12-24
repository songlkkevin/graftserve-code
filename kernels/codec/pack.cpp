// Row-major BF16 bits at the API boundary, one MMA fragment per lane on disk.
#include "u8s.hpp"
#include "direct12.hpp"
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using B = std::uint8_t;
using W = std::uint16_t;
using std::size_t;

// Keep these ABI numbers in sync with packing.py.
constexpr int U8S = 8, Direct12 = 32;

bool valid(int method, int n, int d) {
    return (method == U8S || method == Direct12) && n > 0 && d > 0
        && n % 16 == 0 && d % 16 == 0 && size_t(n)*d <= (1u << 29);
}

// Lane order of the A operand of mma.m16n8k16.row.col.
template<bool reverse>
void permute(W *out, const W *in, int n, int d) {
    for (int r=0; r<n; r+=16) for (int c=0; c<d; c+=16) {
        const size_t begin = size_t(r)*d + 16*c;
        for (int lane=0; lane<32; lane++) for (int pair=0; pair<4; pair++) {
            const size_t natural = size_t(r+lane/4+(pair%2)*8)*d + c + (lane%4)*2 + (pair/2)*8;
            const size_t packed = begin + 8*lane + 2*pair;
            if (reverse) std::memcpy(out+natural, in+packed, 4);
            else std::memcpy(out+packed, in+natural, 4);
        }
    }
}
} // namespace

extern "C" int gs_pack(int method, int n, int d, const W *root, const W *target,
                        B **data, size_t *size) {
    if (!valid(method, n, d) || !root || !data || !size || (method == U8S) != (target != nullptr))
        return 1;
    try {
        const size_t count = size_t(n)*d;
        std::vector<W> a(count);
        permute<false>(a.data(), root, n, d);
        std::vector<B> bytes;
        if (method == Direct12) {
            bytes = direct12::encode(a.data(), count);
        } else {
            std::vector<W> b(count);
            permute<false>(b.data(), target, n, d);
            bytes = u8s::encode(a.data(), b.data(), count);
        }
        *size = bytes.size();
        *data = static_cast<B*>(std::malloc(*size));
        if (!*data) return 2;
        std::memcpy(*data, bytes.data(), *size);
        return 0;
    } catch (...) { return 3; }
}

extern "C" void gs_free(void* data) { std::free(data); }

extern "C" int gs_unpack(int method, int n, int d, const W *root, const B *data,
                          size_t size, W *out) {
    if (!valid(method, n, d) || !root || !data || !out) return 1;
    try {
        const size_t count = size_t(n)*d;
        std::vector<W> b(count);
        if (method == Direct12) {
            if (!direct12::decode(data, size, b.data(), count)) return 2;
        } else {
            std::vector<W> a(count);
            permute<false>(a.data(), root, n, d);
            if (!u8s::decode(data, size, a.data(), b.data(), count)) return 2;
        }
        permute<true>(out, b.data(), n, d);
        return 0;
    } catch (...) { return 3; }
}
