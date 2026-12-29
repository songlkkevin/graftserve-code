// Reuse the same C4 packer and private dual-byte rANS verifier as T2.
#include "../../compression/codec.cpp"

extern "C" int raw_sub(const uint16_t *a, const uint16_t *b, size_t n,
                       uint64_t *freq, uint64_t *sizes) {
    using namespace t2;
    if (!a || !b || !freq || !sizes || !n || n > (1u << 29))
        return 1;
    try {
        std::vector<B> hi(n), lo(n);
        {
            // The existing C4 reader applies ordered() to the reference.
            // Relabel both inputs bijectively so ordered(inverse(x)) == x.
            // Exceptions use the relabeled value too, with no size change.
            std::vector<W> root(n), target(n), z(n);
            for (size_t i = 0; i < n; ++i) {
                W d = W(b[i] - a[i]);
                ++freq[d];
                root[i] = inverse(a[i]);
                target[i] = inverse(b[i]);
                z[i] = zig(d);
                hi[i] = B(z[i] >> 8);
                lo[i] = B(z[i]);
            }
            // pack_c4 independently decodes each tile, checking every word.
            sizes[0] = pack_c4(root.data(), target.data(), z).size();
            for (size_t i = 0; i < n; ++i)
                if (ordered(target[i]) != b[i] || ordered(root[i]) != a[i])
                    return 2;
        }
        sizes[1] = rans(hi) + rans(lo);
        for (size_t i = 0; i < n; ++i)
            if (W(a[i] + unzig(W(hi[i] << 8 | lo[i]))) != b[i])
                return 3;
        return 0;
    } catch (...) {
        return 4;
    }
}
