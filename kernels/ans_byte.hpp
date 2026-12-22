// Single-table rANS over sign-oriented ULP bytes. Symbol 0 escapes to an
// exact BF16. At each symbol step the warp consumes two compact arrays:
// normalisation words, then raw BF16s. The two sets may overlap.
#pragma once
#include "byte.hpp"

namespace ans_byte {
using namespace t2;
constexpr size_t restart=4096;
constexpr size_t lanes=32;
inline U read(const B* p,size_t i) {
    U value;
    std::memcpy(&value,p+4*i,4);
    return value;
}
inline void write(B* p,size_t i,U value) {
    std::memcpy(p+4*i,&value,4);
}
inline std::vector<B> encode(const W* a,const W* b,size_t n) {
    std::vector<B> symbols(n);
    for(size_t i=0;i<n;i++)
        if(!byte_stream::code(a[i],b[i],symbols[i])) symbols[i]=0;
    Table table(symbols);
    const size_t chunks=(n+restart-1)/restart;
    std::vector<B> buf(4*(scale+chunks+1));
    buf.reserve(buf.size()+n);
    for(U i=0;i<scale;i++) {
        U sym=table.lut[i]&255;
        write(buf.data(),i,(sym<<24)|(table.freq[sym]<<11)|(i-table.cdf[sym]));
    }
    for(size_t k=0;k<chunks;k++) {
        W tmp[2*restart], *p=tmp+2*restart;
        U x[lanes];
        std::fill_n(x,lanes,initial);
        for(size_t end=std::min((k+1)*restart,n);end>k*restart;end-=tile) {
            for(int j=7;j>=0;j--) {
                for(int l=31;l>=0;l--) {
                    size_t i=end-tile+l*8+j;
                    if(!symbols[i]) *--p=b[i];
                }
                for(int l=31;l>=0;l--) {
                    U sym=symbols[end-tile+l*8+j], f=table.freq[sym], v=x[l];
                    if(v>=(f<<(32-bits))) { *--p=W(v); v>>=16; }
                    x[l]=((v/f)<<bits)+v%f+table.cdf[sym];
                }
            }
        }
        size_t start=buf.size(), payload=(tmp+2*restart-p)*2;
        write(buf.data(),scale+k,start);
        buf.resize(start+sizeof(x)+((payload+3)&~size_t(3)));
        std::memcpy(buf.data()+start,x,sizeof(x));
        std::memcpy(buf.data()+start+sizeof(x),p,payload);
    }
    write(buf.data(),scale+chunks,buf.size());
    return buf;
}
inline bool decode(const B *buf,size_t size,const W *a,W *out,size_t n) {
    size_t chunks=(n+restart-1)/restart, header=4*(scale+chunks+1);
    if(size<header || read(buf,scale)!=header || read(buf,scale+chunks)!=size) return false;
    for(size_t k=0;k<chunks;k++) {
        U x[lanes],sym[lanes];
        size_t start=read(buf,scale+k), end=read(buf,scale+k+1);
        if(start+sizeof(x)>end || end>size || end%4) return false;
        std::memcpy(x,buf+start,sizeof(x));
        size_t pos=start+sizeof(x);
        for(size_t i=k*restart;i<std::min(n,(k+1)*restart);i+=tile) {
            for(int j=0;j<8;j++) {
                for(size_t l=0;l<lanes;l++) {
                    U e=read(buf,x[l]&(scale-1)), f=(e>>11)&(scale-1), r=e&(scale-1);
                    if(r>=f) return false;
                    sym[l]=e>>24;
                    x[l]=f*(x[l]>>bits)+r;
                    if(x[l]<initial) {
                        if(pos+2>end) return false;
                        x[l]=(x[l]<<16)|buf[pos]|(U(buf[pos+1])<<8);
                        pos+=2;
                    }
                }
                for(size_t l=0;l<lanes;l++) {
                    size_t id=i+l*8+j;
                    if(sym[l]) out[id]=W(a[id]+sym[l]-128);
                    else {
                        if(pos+2>end) return false;
                        out[id]=W(buf[pos]|(U(buf[pos+1])<<8));
                        pos+=2;
                    }
                }
            }
        }
        for(U v:x) if(v!=initial) return false;
        if(end-pos>2 || (end>pos && (buf[pos] || buf[pos+1]))) return false;
    }
    return true;
}
} // namespace ans_byte
