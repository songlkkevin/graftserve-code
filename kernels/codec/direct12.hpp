#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// Direct12 base stream. For raw BF16 exponents in [112,127] bits
// 11..14 are always 0111. Store eight low bytes and eight complementary
// nibbles. A lane outside that interval escapes to its raw eight BF16s.
namespace direct12 {
using B = std::uint8_t;
using W = std::uint16_t;
using U = std::uint32_t;
using std::size_t;

inline std::vector<B> encode(const W* a,size_t n) {
    std::vector<B> data(n+n/2);
    data.reserve(n+n/2+n/16);
    for(size_t i=0;i<n;i+=8) {
        U h[2]={},test=0;
        bool ok=true;
        for(int j=0;j<8;j++) {
            U w=a[i+j];
            ok&=(w&0x7800)==0x3800;
            data[i+j]=B(w);
            h[j/4]|=((w>>8)&0x87)<<(8*(j%4));
            if(j<4) test|=B(w);
        }
        U combined=h[0]|(h[1]<<4)|(h[1]>>28);
        std::memcpy(data.data()+n+i/2,&combined,4);
        if(!ok || !test) {
            U id=U(data.size()/16);
            std::memset(data.data()+i,0,4);
            std::memcpy(data.data()+i+4,&id,4);
            const B *ptr=reinterpret_cast<const B*>(a+i);
            data.insert(data.end(),ptr,ptr+16);
        }
    }
    return data;
}
inline bool decode(const B* data,size_t size,W* out,size_t n) {
    size_t used=n+n/2;
    if(size<used) return false;
    for(size_t i=0;i<n;i+=8) {
        U test;
        std::memcpy(&test,data+i,4);
        if(!test) {
            U id;
            std::memcpy(&id,data+i+4,4);
            if(id!=used/16 || used+16>size) return false;
            std::memcpy(out+i,data+used,16);
            used+=16;
        } else {
            U field;
            std::memcpy(&field,data+n+i/2,4);
            for(int j=0;j<8;j++) {
                if(j==4) field=(field>>4)|(field<<28);
                out[i+j]=W(0x3800|data[i+j]|(((field>>(8*(j%4)))&0x87)<<8));
            }
        }
    }
    return used==size;
}
} // namespace direct12
