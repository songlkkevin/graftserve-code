// Independent, CPU-only tests for flat.cpp. Run with ASan and UBSan.
#include "pair_io.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace pair_lut;
extern "C" int encode_abc(const W *, const W *, int, int, int, L *, B **, std::size_t *);
extern "C" int decode_abc(const W *, const B *, std::size_t, W *, int, int);
extern "C" void free_abc(B *);

int main() {
    int checked = 0, skipped = 0;
    std::mt19937 gen(40933);
    const int n = 64, d = 512;
    std::vector<W> a(n * d), b(n * d), c(n * d);
    for (W &x : a)
        x = W(gen());
    for (int requested : {8, 9, 0})
        for (int round = 0; round < 16; round++) {
            b = a;
            // Eight-byte raw differences include sign flips and modular carry.
            // Rare pairs are placed in the first and last packet as well.
            const int packets = n * d / 512;
            for (int i = 0; i < packets; i++)
                for (int q = 0; q < 256; q++) {
                    int j = pos(i, q % 32, q / 32, d);
                    int delta = (q * 3 + round) % 7;
                    b[j] = W(a[j] + delta - 3);
                    b[j + 1] = W(a[j + 1] + 3 - delta);
                    if (q < round * 3) {
                        b[j] = a[j] ^ 32768;
                        b[j + 1] = W(gen());
                    } else if (q < round * 3 + round * 4) {
                        b[j] = W(int(a[j]) + int(gen() % 256) - 128);
                        b[j + 1] = W(int(a[j + 1]) + int(gen() % 256) - 128);
                    }
                }
            L stats[8] = {};
            B *ptr = nullptr;
            size_t len = 0;
            assert(encode_abc(a.data(), b.data(), n, d, 7, stats, &ptr, &len) == 1);
            assert(encode_abc(a.data(), b.data(), n, d, 8, nullptr, &ptr, &len) == 1);
            int rc = encode_abc(a.data(), b.data(), n, d, requested, stats, &ptr, &len);
            if (rc == 3) {
                assert(!ptr && !len);
                skipped++;
                continue;
            }
            checked++;
            assert(!rc && ptr && len % 128 == 0);
            int width = int(stats[0]);
            assert((width == 8 || width == 9) && (!requested || width == requested));
            assert(stats[3] <= stats[6] && stats[4] <= stats[5]);
            if (!requested) {
                assert(read<U>(ptr) == 0x31545a46 && stats[5] == 64 && stats[6] == 32);
                // The independently encoded planar stream must match when
                // the ID pairs are deinterleaved and the format tag is restored.
                B *alt = nullptr;
                size_t bytes = 0;
                L aux[8] = {};
                assert(!encode_abc(a.data(), b.data(), n, d, width, aux, &alt, &bytes));
                assert(bytes == len && !std::memcmp(aux, stats, sizeof(aux)));
                put(alt, read<U>(ptr));
                const int body = 128 + (16 << (width - 1));
                for (int i = 0; i < packets; ++i) {
                    U word[64];
                    auto at = alt + body + 256 * i;
                    std::memcpy(word, at, sizeof(word));
                    for (int l = 0; l < 32; ++l)
                        for (int k = 0; k < 2; ++k)
                            put(at + 4 * (2 * l + k), word[32 * k + l]);
                }
                assert(!std::memcmp(alt, ptr, len));
                free_abc(alt);
            }
            assert(stats[5] + stats[6] + stats[7] == (1u << width));
            auto decode = [&](size_t size) {
                return decode_abc(a.data(), ptr, size, c.data(), n, d);
            };
            assert(!decode(len) && b == c);
            for (std::size_t short_len :
                 {std::size_t(0), std::size_t(127), std::size_t(128), len - 1})
                assert(decode(short_len) != 0);
            auto fail = [&](size_t pos) {
                U old = read<U>(ptr + pos);
                for (U bad : {0u, 0xffffffffu}) {
                    put(ptr + pos, bad);
                    assert(decode(len) != 0);
                }
                put(ptr + pos, old);
            };
            for (int i = 0; i < 8; i++)
                fail(i * 4);
            size_t dir = 128 + 16 * (1 << (width - 1)) + n * d / 2 + (width == 9 ? n * d / 16 : 0);
            fail(dir);
            fail(dir + 4 * (packets - 1));
            assert(!decode(len) && b == c);
            free_abc(ptr);
        }
    assert(checked >= 20 && skipped >= 1);
    std::printf("Flat CPU round trips %d, explicit no-fit %d\n", checked, skipped);
}
