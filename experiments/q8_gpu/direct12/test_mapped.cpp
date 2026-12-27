// CPU-only checks for mapped C. Exercise real packets as well as all
// signed byte combinations, including the borrow crossing a halfword.
#include "mapped.cpp"
#include <cstdio>
#include <random>
#include <vector>

int main() {
    for (int lo = -128; lo < 128; ++lo)
        for (int hi = -128; hi < 128; ++hi) {
            int v = key(2048, 2048, W(2048 + lo), W(2048 + hi));
            assert(fits_short(v) == !(lo < 0 && hi == -128));
            U a = 2048u + (2048u << 16), b = (2048u + lo) + (U(2048 + hi) << 16);
            assert(a + expand(v) == b);
            if (!fits_short(v))
                continue;
            W val = signed_pair(v);
            assert(decode_pair(reinterpret_cast<B *>(&val)) == b - a);
        }
    assert(!fits_short(-1));
    assert(key(1, 1, 129, 1) == -1 && key(65535, 0, 0, 0) == -1);
    std::mt19937 rand(181209);
    constexpr int n = 64, d = 512;
    std::vector<W> a(n * d), b(n * d), c(n * d);
    for (W &w : a)
        w = W(16384 + rand() % 32768);
    int passed = 0, rejected = 0;
#ifdef GS_MAPPED_EXTRA
    constexpr int max_raw = 96, profiles = 5;
#else
    constexpr int max_raw = 32, profiles = 3;
#endif
    bool masks[profiles] = {};
    for (int variety : {1, 6, 15, 19, 21, 22, 23, 24, 25, 26, 28, 29, 32, 36, 48, 72, 128})
        for (int literals : {0, 5, 24, 32, 33, 63, 64, 65, 95, 96, 97, 128, 255}) {
            if (literals > max_raw + 1 && profiles == 3)
                continue;
            for (int i = 0; i < n * d / 512; ++i)
                for (int q = 0; q < 256; ++q) {
                    int j = pos(i, q % 32, q / 32, d);
                    b[j] = W(a[j] + int(rand() % variety) - variety / 2);
                    b[j + 1] = W(a[j + 1] + int(rand() % variety) - variety / 2);
                    if (q < literals) {
                        b[j] = a[j] ^ 32768;
                        b[j + 1] = W(rand());
                    }
                }
            B *ptr = nullptr;
            std::size_t len = 0;
            L stats[8] = {};
            auto encode = [&](int bits, L *output) {
                return encode_mapped(a.data(), b.data(), n, d, bits, output, &ptr, &len);
            };
            assert(encode(1, stats) == 1 && encode(0, nullptr) == 1);
            int rc = encode(0, stats);
            if (rc == 3) {
                assert(!ptr && !len);
                rejected++;
                continue;
            }
            assert(rc == 0 && ptr && len % 128 == 0 && literals <= max_raw);
            assert(stats[0] == 8 || stats[0] == 9);
            assert(stats[6] <= max_raw && stats[3] <= stats[6] && stats[4] <= stats[5]);
            assert(stats[5] + stats[6] + stats[7] == (1u << stats[0]));
            masks[stats[0] == 8 ? 0 : stats[5] / 32 - 1] = true;
            auto decode = [&](size_t z) { return decode_mapped(a.data(), ptr, z, c.data(), n, d); };
            assert(!decode(len) && b == c);
            for (std::size_t z : {std::size_t(0), std::size_t(127), std::size_t(128), len - 1})
                assert(decode(z) != 0);
            auto invalid = [&](int offset) {
                U old = read<U>(ptr + offset);
                for (U bad : {0u, 0xffffffffu}) {
                    put(ptr + offset, bad);
                    assert(decode(len) != 0);
                }
                put(ptr + offset, old);
            };
            for (int z = 0; z < 32; z += 4)
                invalid(z);
            int dir = 128 + (16 << (stats[0] - 1)) + n * d * stats[0] / 16;
            for (U flag : {0x80000000u, 0x40000000u}) {
                U q = read<U>(ptr + dir);
                put(ptr + dir, q ^ flag);
                assert(decode(len) != 0);
                put(ptr + dir, q);
            }
            invalid(dir);
            invalid(dir + 4 * (n * d / 512 - 1));
            ptr[32] = 1;
            assert(decode(len));
            ptr[32] = 0;
            ptr[len - 1] = 1;
            assert(decode(len));
            ptr[len - 1] = 0;
            assert(!decode(len) && b == c);
            free_mapped(ptr);
            ++passed;
        }
    std::printf("%d round trips, %d overflows, %d profiles\n", passed, rejected, profiles);
    assert(passed && rejected);
    for (bool covered : masks)
        assert(covered);
}
