// Exact joint frequencies. Keep ULP distances, integer XOR magnitudes,
// and the split by BF16 base exponent in the same pass over each projection.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include "t2.hpp"

extern "C" void joint_counts(const uint16_t* base, const uint16_t* ft, size_t count, uint64_t* out) {
    for (size_t i=0;i<count;i++) {
        unsigned a=base[i], b=ft[i], x=a^b;
        int distance=std::abs(int(t2::ordered(a))-int(t2::ordered(b)));
        uint64_t* r=out+16*((a>>7)&255);
        ++r[0];
        r[1]+=a==b;
        r[2]+=distance>31;
        r[3]+=distance>127;
        r[4]+=distance>1023;
        r[5]+=x>=32768;
        r[6]+=(x&0x7f80)!=0;
        r[7]+=x>=256;
        r[8]+=distance==1;
        r[9]+=distance==1 && x>=16;
        r[10]+=distance==1 && x>=128;
        r[11]+=distance>127 && x<256;
        r[12]+=distance<=127 && x>=256;
        r[13]+=((b>>7)&255)==255;
        r[14]+=distance>127 && x>=32768;
        r[15]+=distance>127 && x<32768;
    }
}
