#pragma once
#include "../compression/t2.hpp"
#include <cstring>

// Two ways to pay for an escape in an otherwise fixed 8-byte lane. The
// ordinary byte is unzig(T2), oriented by the sign of the root, plus 128.
// Crossing zero is an escape, including the two different encodings of zero.
namespace byte_stream {
using namespace t2;
inline bool code(W a, W b, B& v) {
    if((a^b)&0x8000) return false;
    // On the same sign interval, oriented ordered(b)-ordered(a) == b-a.
    const int d=int(b)-a+128;
    v=B(d);
    return unsigned(d)<256;
}

inline size_t slot(size_t i,size_t n,bool paired) {
    size_t block=i/512*512;
    if(!paired || block+512>n) return i;
    return block+16*((i/8)%32)+8*((i/256)%2);
}

inline std::vector<B> encode(const W* a, const W* b, size_t n, bool pointer,bool paired) {
    const size_t header=pointer?0:n/32;
    std::vector<B> data(n+header);
    data.reserve(n+header+n/5);
    for(size_t start=0;start<n;start+=tile) {
        U mask=0, first=U(data.size()/8);
        for(size_t lane=0;lane<32;lane++) {
            size_t i=start+8*lane;
            B *dst=data.data()+slot(i,n,paired);
            bool ok=true;
            for(int j=0;j<8;++j) ok &= code(a[i+j],b[i+j],dst[j]);
            U tag;
            std::memcpy(&tag,dst,4);
            if(ok && (!pointer || tag)) continue;
            mask|=1u<<lane;
            if(pointer) {
                U id=U(data.size()/16);
                std::memset(dst,0,4);
                std::memcpy(dst+4,&id,4);
            } else std::memcpy(dst,b+i,8);
            const B* raw=reinterpret_cast<const B*>(b+i);
            data.insert(data.end(),raw+(pointer?0:8),raw+16);
        }
        if(!pointer) {
            B *p=data.data()+n+start/32;
            std::memcpy(p,&first,4);
            std::memcpy(p+4,&mask,4);
        }
    }
    return data;
}

inline bool decode(const B* data,size_t size,const W* a,W* b,size_t n,bool pointer,bool paired) {
    size_t cur=n+(pointer?0:n/32);
    if(size<cur) return false;
    for(size_t start=0;start<n;start+=tile) {
        U mask=0;
        if(!pointer) {
            U first;
            std::memcpy(&first,data+n+start/32,4);
            std::memcpy(&mask,data+n+start/32+4,4);
            if(first!=cur/8) return false;
        }
        for(size_t lane=0;lane<32;lane++) {
            size_t i=start+8*lane;
            U tag;
            const B *src=data+slot(i,n,paired);
            std::memcpy(&tag,src,4);
            if(pointer && !tag) {
                U id;
                std::memcpy(&id,src+4,4);
                if(cur+16>size || id!=cur/16) return false;
                std::memcpy(b+i,data+cur,16);
                cur+=16;
            } else if((mask>>lane)&1u) {
                if(cur+8>size) return false;
                std::memcpy(b+i,src,8);
                std::memcpy(b+i+4,data+cur,8);
                cur+=8;
            } else {
                for(int j=0;j<8;j++) b[i+j]=W(a[i+j]+src[j]-128);
            }
        }
    }
    return cur==size;
}
// At most 2^29 input words: a 28-bit offset in uint2 units suffices
// even when every four-value group takes its full-precision escape.
constexpr U pointer_limit=1u<<28;
inline std::vector<B> half_encode(const W *a,const W *b,size_t n) {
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

inline bool half_decode(const B* data,size_t size,const W *a,W *b,size_t n) {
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
} // namespace byte_stream
