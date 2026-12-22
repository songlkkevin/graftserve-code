#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace t2 {
using B = uint8_t;
using W = uint16_t;
using U = uint32_t;
constexpr unsigned widths[][2]={{0,4},{0,8},{2,6},{4,8}};
constexpr size_t tile=256;
constexpr unsigned header=16;

inline W ordered(W b) { return b&0x8000 ? W(~b) : W(b^0x8000); }
inline W inverse(W u) { return u&0x8000 ? W(u^0x8000) : W(~u); }
inline W zig(W d) { return W((d<<1) ^ (0u-(d>>15))); }
inline W unzig(W z) { return W((z>>1) ^ (0u-(z&1))); }

constexpr U bits=11, scale=1u<<bits, initial=1u<<16;
constexpr size_t states=64, chunk=512*states;

struct Table {
    U freq[256]={}, cdf[256]={}, lut[scale]={};
    explicit Table(const std::vector<B> &src) {
        uint64_t h[256]={};
        for(B s:src) ++h[s];
        U total=0, present=0, last=0;
        for(U s=0;s<256;s++) if(h[s]) {
            ++present;
            last=s;
            freq[s]=std::clamp(U(std::llround(double(h[s])*scale/src.size())),1u,scale-1);
            total+=freq[s];
        }
        if(present==1) { freq[(last+1)&255]=1; ++total; }
        while(total!=scale) {
            bool add=total<scale;
            double best=-1e30;
            U index=0;
            for(U s=0;s<256;s++) {
                U f=freq[s];
                if(!h[s] || (add ? f==scale-1 : f<=1)) continue;
                double gain=add ? std::log2(double(f+1)/f) : -std::log2(double(f)/(f-1));
                if(gain*h[s]>best) { best=gain*h[s]; index=s; }
            }
            if(add) { ++freq[index]; ++total; }
            else { --freq[index]; --total; }
        }
        U start=0;
        for(U s=0;s<256;s++) {
            cdf[s]=start;
            std::fill_n(lut+start,freq[s],s|(freq[s]<<8)|(start<<19));
            start+=freq[s];
        }
    }
};

// BFX1 is the CPU C4 format. Indices refer to the supplied element order.
std::vector<B> pack_c4(const W* root, const W* target, const std::vector<W>& codes);
bool unpack_c4(const W* root, size_t n, const B* bytes, size_t size, W* out);
} // namespace t2
