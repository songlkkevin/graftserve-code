// Offline physical layouts. Each group of eight BF16 words belongs to one
// lane of the A operand of mma.m16n8k16.row.col. Each projection has its own LUT.
#include "../compression/t2.hpp"
#include "byte.hpp"
#include "root12.hpp"
#include "anchor.hpp"
#include "width.hpp"
#include "ans_byte.hpp"
#include "ans_register.hpp"
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {
using namespace t2;

template<bool reverse>
void permute(W *out, const W *in, int n, int d) {
    for(int r=0;r<n;r+=16) for(int c=0;c<d;c+=16) {
        size_t begin=size_t(r)*d+16*c;
        for(int lane=0;lane<32;lane++) for(int pair=0;pair<4;pair++) {
            const size_t natural=size_t(r+lane/4+(pair%2)*8)*d+c+(lane%4)*2+(pair/2)*8;
            const size_t packed=begin+8*lane+2*pair;
            if(reverse) std::memcpy(out+natural,in+packed,4);
            else std::memcpy(out+packed,in+natural,4);
        }
    }
}

constexpr size_t restart=4096, lanes=32;
constexpr size_t tables=2*scale;
void write32(std::vector<B>& data, size_t u, U v) {
    std::memcpy(data.data()+4*u,&v,4);
}
U read32(const B *data, size_t u) {
    U v;
    std::memcpy(&v,data+4*u,4);
    return v;
}

// A warp can start from either stream without decoding another warp's data.
// [two LUTs][2*chunks+1 byte offsets][lo states+words, hi states+words ...]
std::vector<B> encode_ans(const std::vector<W>& z) {
    size_t n=z.size(), chunks=(n+restart-1)/restart;
    std::vector<B> src(n);
    for(size_t i=0;i<n;++i) src[i]=B(z[i]);
    Table low(src);
    for(size_t i=0;i<n;++i) src[i]=B(z[i]>>8);
    Table high(src);
    std::vector<B> buf(4*(tables+2*chunks+1));
    buf.reserve(buf.size()+n);
    std::memcpy(buf.data(),low.lut,sizeof(low.lut));
    std::memcpy(buf.data()+sizeof(low.lut),high.lut,sizeof(high.lut));
    for(size_t k=0;k<chunks;k++) for(int s=0;s<2;++s) {
        const Table& t=s?high:low;
        U x[lanes];
        std::fill_n(x,lanes,initial);
        W words[restart], *p=words+restart;
        size_t first=k*restart;
        for(size_t end=std::min(first+restart,n);end>first;end-=tile) {
            for(int j=7;j>=0;--j) for(int lane=31;lane>=0;--lane) {
                B sym=B(z[end-tile+lane*8+j]>>(s*8));
                U f=t.freq[sym], v=x[lane];
                if(v>=(f<<(32-bits))) { *--p=W(v); v>>=16; }
                x[lane]=((v/f)<<bits)+v%f+t.cdf[sym];
            }
        }
        size_t start=buf.size(), payload=(words+restart-p)*2;
        write32(buf,tables+2*k+s,start);
        buf.resize(start+sizeof(x)+((payload+3)&~size_t(3)));
        std::memcpy(buf.data()+start,x,sizeof(x));
        std::memcpy(buf.data()+start+sizeof(x),p,payload);
    }
    write32(buf,tables+2*chunks,buf.size());
    return buf;
}

bool decode_ans(const B *buf,size_t size,const W* base,W* out,size_t n) {
    size_t chunks=(n+restart-1)/restart, header_size=4*(tables+2*chunks+1);
    if(size<header_size || read32(buf,tables)!=header_size || read32(buf,tables+2*chunks)!=size)
        return false;
    for(size_t k=0;k<chunks;k++) for(int s=0;s<2;++s) {
        size_t start=read32(buf,tables+2*k+s), end=read32(buf,tables+2*k+s+1);
        U x[lanes];
        if(end>size || start+sizeof(x)>end || (end%4)) return false;
        std::memcpy(x,buf+start,sizeof(x));
        size_t p=start+sizeof(x);
        for(size_t tile0=k*restart;tile0<std::min(n,(k+1)*restart);tile0+=tile)
            for(int j=0;j<8;++j) for(size_t lane=0;lane<lanes;++lane) {
                U v=x[lane], slot=v&(scale-1), entry=read32(buf,s*scale+slot);
                U f=(entry>>8)&(scale-1), cdf=entry>>19;
                if(slot<cdf || slot>=cdf+f) return false;
                v=f*(v>>bits)+slot-cdf;
                if(v<initial) {
                    if(p+2>end) return false;
                    v=(v<<16)|buf[p]|(U(buf[p+1])<<8);
                    p+=2;
                }
                x[lane]=v;
                size_t i=tile0+lane*8+j;
                if(!s) out[i]=B(entry);
                else out[i]=inverse(W(ordered(base[i])+unzig(W(out[i]|(B(entry)<<8)))));
            }
        for(U a:x) if(a!=initial) return false;
        if(end-p>2 || (end>p && (buf[p] || buf[p+1]))) return false;
    }
    return true;
}
} // namespace

// Input, base and output are ordinary row-major BF16 *bits* at the public boundary.
extern "C" int gs_pack(int method,int n,int d,const W *root,const W *target,B **data,size_t *size) {
    if(n<=0 || d<=0 || n%16 || d%16 || size_t(n)*d>(1u<<29) || !root ||
       !data || !size || (method && method!=32 && method!=64 && !target)) return 1;
    try {
        size_t count=size_t(n)*d;
        std::vector<W> a(count);
        permute<false>(a.data(),root,n,d);
        std::vector<B> bytes;
        if(!method) {
            bytes.resize(count*2);
            std::memcpy(bytes.data(),a.data(),bytes.size());
        } else if(method==32) {
            bytes=root12::encode(a.data(),count);
        } else if(method==64) {
            bytes=anchor::encode(a.data(),count);
        } else if(width_stream::valid(method)) {
            std::vector<W> b(count);
            permute<false>(b.data(),target,n,d);
            bytes=width_stream::encode(method,a.data(),b.data(),count);
        } else if((method>=3 && method<=10) || method==12 || method==13) {
            std::vector<W> b(count);
            permute<false>(b.data(),target,n,d);
            if(method==13) {
                anchor::predict(a.data(),count);
                bytes=byte_stream::half_encode(a.data(),b.data(),count);
            }
            else if(method==12) bytes=ans_register::encode(a.data(),b.data(),count);
            else if(method==5) bytes=ans_byte::encode(a.data(),b.data(),count);
            else if(method==7) bytes=ans_pair::encode<2>(a.data(),b.data(),count);
            else if(method==8) bytes=byte_stream::half_encode(a.data(),b.data(),count);
            else if(method==9) bytes=ans_pair::encode<4>(a.data(),b.data(),count);
            else if(method==10) bytes=ans_pair::encode<8>(a.data(),b.data(),count);
            else bytes=byte_stream::encode(a.data(),b.data(),count,method!=3,method==6);
        } else {
            std::vector<W> b(count),z(count);
            permute<false>(b.data(),target,n,d);
            for(size_t i=0;i<count;i++) z[i]=zig(W(ordered(b[i])-ordered(a[i])));
            if(method==1) bytes=pack_c4(a.data(),b.data(),z);
            else if(method==2) bytes=encode_ans(z);
            else return 1;
        }
        *size=bytes.size();
        *data=static_cast<B*>(std::malloc(bytes.size()));
        if(!*data) return 2;
        std::memcpy(*data,bytes.data(),bytes.size());
        return 0;
    } catch(...) { return 3; }
}

extern "C" void gs_free(void* data) { std::free(data); }

extern "C" int gs_unpack(int method,int n,int d,const W *root,const B *data,size_t size,W *out) {
    if(n<=0 || d<=0 || n%16 || d%16 || size_t(n)*d>(1u<<29) || !root || !data || !out) return 1;
    try {
        size_t count=size_t(n)*d;
        std::vector<W> a(count),b(count);
        if(method && method!=32 && method!=64) permute<false>(a.data(),root,n,d);
        bool ok=false;
        if(!method && size==2*count) {
            std::memcpy(b.data(),data,size);
            ok=true;
        }
        if(method==1) ok=unpack_c4(a.data(),count,data,size,b.data());
        if(method==2) ok=decode_ans(data,size,a.data(),b.data(),count);
        if(method==3 || method==4 || method==6)
            ok=byte_stream::decode(data,size,a.data(),b.data(),count,method!=3,method==6);
        if(method==5) ok=ans_byte::decode(data,size,a.data(),b.data(),count);
        if(method==7) ok=ans_pair::decode<2>(data,size,a.data(),b.data(),count);
        if(method==8) ok=byte_stream::half_decode(data,size,a.data(),b.data(),count);
        if(method==9) ok=ans_pair::decode<4>(data,size,a.data(),b.data(),count);
        if(method==12) ok=ans_register::decode(data,size,a.data(),b.data(),count);
        if(method==13) {
            anchor::predict(a.data(),count);
            ok=byte_stream::half_decode(data,size,a.data(),b.data(),count);
        }
        if(width_stream::valid(method)) ok=width_stream::decode(method,data,size,a.data(),b.data(),count);
        if(method==64) ok=anchor::decode(data,size,b.data(),count);
        if(method==32) ok=root12::decode(data,size,b.data(),count);
        if(method==10) ok=ans_pair::decode<8>(data,size,a.data(),b.data(),count);
        if(!ok) return 2;
        permute<true>(out,b.data(),n,d);
        return 0;
    } catch(...) { return 3; }
}
