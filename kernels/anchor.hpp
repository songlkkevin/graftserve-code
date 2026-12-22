#pragma once
#include "../compression/t2.hpp"
#include <cstring>

// Split the root into a one-byte predictor and an exact correction.
// Targets are ULP deltas from the predictor, never from a rounded target.
// An active root reads both components. Leaves need only the first n bytes.
namespace anchor {
using namespace t2;

inline B prefix(W x) {
    int mag=std::clamp(x&32767,0x3800,0x3fff);
    return B(((x>>8)&128)|((mag>>4)&127));
}
inline W expand(B x) {
    return W(0x3808|((x&128)<<8)|((x&127)<<4));
}
inline void predict(W* a,size_t n) {
    for(size_t i=0;i<n;i++) a[i]=expand(prefix(a[i]));
}

inline std::vector<B> encode(const W *a,size_t n) {
    std::vector<B> data(n+n/2);
    for(size_t i=0;i<n;i+=8) {
        U side=0;
        bool ok=true;
        for(int j=0;j<8;j++) {
            W v=a[i+j];
            data[i+j]=prefix(v);
            ok&=(v&0x7800)==0x3800;
            side|=U(v&15)<<(8*(j%4)+4*(j/4));
        }
        // Reserve exactly enough tag values to address a fully raw sidecar.
        if(!ok || side<n/8) {
            side=U((data.size()-n-n/2)/16);
            const B *p=reinterpret_cast<const B*>(a+i);
            data.insert(data.end(),p,p+16);
        }
        std::memcpy(data.data()+n+i/2,&side,4);
    }
    return data;
}

inline bool decode(const B* data,size_t size,W* out,size_t n) {
    const size_t first=n+n/2;
    size_t used=first;
    if(size<first) return false;
    for(size_t i=0;i<n;i+=8) {
        U side;
        std::memcpy(&side,data+n+i/2,4);
        if(side<n/8) {
            if(used+16>size || side!=(used-first)/16) return false;
            std::memcpy(out+i,data+used,16);
            for(int j=0;j<8;j++)
                if(prefix(out[i+j])!=data[i+j]) return false;
            used+=16;
        } else {
            for(int j=0;j<8;j++) {
                U low=(side>>(8*(j%4)+4*(j/4)))&15;
                out[i+j]=W(expand(data[i+j])-8+low);
            }
        }
    }
    return used==size;
}
} // namespace anchor
