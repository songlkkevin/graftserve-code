// Distinguish long ULP tails near zero from large changes in real values.
#include <cstdint>
#include <cstring>
#include <cmath>
#include "t2.hpp"

static double value(uint16_t word) {
    uint32_t bits = uint32_t(word) << 16;
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

extern "C" void reference_check(const uint16_t* a, const uint16_t* b, const uint16_t* alt,
                                size_t n, double* stats) {
    for (size_t i = 0; i < n; ++i) {
        int d = std::abs(int(t2::ordered(a[i])) - int(t2::ordered(b[i])));
        int k = ((a[i] ^ b[i]) & 32768) ? 6 :
                (d > 0) + (d > 7) + (d > 31) + (d > 127) + (d > 1023);
        double* row = stats + 10 * k;
        double x = value(a[i]), y = value(b[i]), z = value(alt[i]);
        double e = std::abs(x-y), f = std::abs(z-y);
        row[0]++;
        row[1] += std::abs(x);
        row[2] += e;
        row[3] += e*e;
        row[4] += f;
        row[5] += f*f;
        row[6] += e<f;
        row[7] += e>f;
        row[8] += alt[i]==b[i];
        row[9] += x*x;
    }
}
