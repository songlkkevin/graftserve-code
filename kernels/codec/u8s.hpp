#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// U8S uses one byte per weight, with a four-value BF16 literal on escape.
// Crossing zero is an escape, including the two different encodings of zero.
namespace u8s {
using B = std::uint8_t;
using W = std::uint16_t;
using U = std::uint32_t;
using std::size_t;

inline bool code(W a, W b, B& v) {
    if((a^b)&0x8000) return false;
    // On the same sign interval, oriented ordered(b)-ordered(a) == b-a.
    const int d=int(b)-a+128;
    v=B(d);
    return unsigned(d)<256;
}

// At most 2^29 input words: a 28-bit offset in uint2 units suffices
// even when every four-value group takes its full-precision escape.
constexpr U pointer_limit=1u<<28;
inline std::vector<B> encode(const W *a,const W *b,size_t n) {
    std::vector<B> data(n);
    data.reserve(n+n/4);
    // The warp issues one predicated uint2 load for each half. Keep all
    // addresses in that instruction consecutive even when only a few hit.
    for(size_t base=0;base<n;base+=256) for(size_t h=0;h<2;h++) for(size_t lane=0;lane<32;lane++) {
        size_t i=base+h*4+lane*8;
        bool ok=true;
        for(int j=0;j<4;j++) ok &= code(a[i+j],b[i+j],data[i+j]);
        U tag;
        std::memcpy(&tag,data.data()+i,4);
        if(ok && tag>=pointer_limit) continue;
        tag=U(data.size()/8);
        std::memcpy(data.data()+i,&tag,4);
        const B *raw=reinterpret_cast<const B*>(b+i);
        data.insert(data.end(),raw,raw+8);
    }
    return data;
}

inline bool decode(const B* data,size_t size,const W *a,W *b,size_t n) {
    if(size<n) return false;
    size_t used=n;
    // The warp issues one predicated uint2 load for each half. Keep all
    // addresses in that instruction consecutive even when only a few hit.
    for(size_t base=0;base<n;base+=256) for(size_t h=0;h<2;h++) for(size_t lane=0;lane<32;lane++) {
        size_t i=base+h*4+lane*8;
        U tag;
        std::memcpy(&tag,data+i,4);
        if(tag<pointer_limit) {
            if(tag!=used/8 || used+8>size) return false;
            std::memcpy(b+i,data+used,8);
            used+=8;
        } else {
            for(int j=0;j<4;j++) b[i+j]=W(a[i+j]+data[i+j]-128);
        }
    }
    return used==size;
}
} // namespace u8s
