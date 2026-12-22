#pragma once
#include "ans_byte.hpp"
#include <numeric>
#include <array>

// Joint rANS: the hot symbols are adjacent pairs of oriented T2 bytes.
// Each LUT slot includes the whole u32 addend for the two BF16 operands.
// A literal contains both raw BF16 values. No partial or approximate pairs.
namespace ans_pair {
using namespace t2;
using ans_byte::read;
using ans_byte::write;
constexpr size_t restart=4096;
constexpr U prec=12, slots=1u<<prec, header_words=2*slots;
constexpr U escape=65536, alphabet=2048;
template<int group>
inline size_t bypass(size_t n) {
    return group==8 ? 3*n/4 : group==4 ? n/2 : 0;
}

// Four-word mode codes a vector of four upper nibbles jointly. Values
// in [-8,7] all have the same upper nibble. The four low nibbles bypass
// the entropy coder, with two four-word groups in one lane's u32.
template<int group>
inline U symbol(const W* a,const W* b) {
    if constexpr(group==8) {
        U id=0;
        for(int j=0;j<8;j++) {
            U v=U(int(b[j])-a[j]+160);
            if(v>255 || ((a[j]^b[j])&0x8000)) return escape;
            id|=(v>>6)<<(2*j);
        }
        return id;
    }
    if constexpr(group==4) {
        U id=0;
        for(int j=0;j<4;j++) {
            U v=U(int(b[j])-a[j]+136);
            if(v>255 || ((a[j]^b[j])&0x8000)) return escape;
            id|=(v>>4)<<(4*j);
        }
        return id;
    }
    B x,y;
    return byte_stream::code(a[0],b[0],x) && byte_stream::code(a[1],b[1],y)
        ? (U(x)|(U(y)<<8)) : escape;
}

template<int group>
inline size_t prefix(size_t chunks,size_t n) {
    constexpr size_t align=group*2;
    size_t length=4*(header_words+chunks+1)+bypass<group>(n);
    return (length+align-1)&~(align-1);
}

template<int group>
inline std::vector<B> encode(const W *a,const W *b,size_t n) {
    size_t chunks=(n+restart-1)/restart;
    std::vector<B> data(prefix<group>(chunks,n));
    if constexpr(group==4) {
        B *low=data.data()+4*header_words;
        for(size_t i=0;i<n;i+=8) for(int j=0;j<4;j++) {
            U x=b[i+j]-a[i+j]+136;
            U y=b[i+j+4]-a[i+j+4]+136;
            low[i/2+j]=B((x&15)|(y<<4));
        }
    }
    constexpr int states=group==8?32:64;
    const size_t offsets=header_words+bypass<group>(n)/4;
    if constexpr(group==8) {
        // Four bytes carry the first four low six-bit fields and the top
        // two bits of the other four. A fifth and sixth byte hold nibbles.
        B* lo=data.data()+4*header_words;
        for(size_t i=0;i<n;i+=8) {
            W extra=0;
            for(int j=0;j<4;j++) {
                U x=b[i+j]-a[i+j]+160, y=b[i+j+4]-a[i+j+4]+160;
                lo[i/2+j]=B((x&63)|((y&48)<<2));
                extra|=W((y&15)<<(j*4));
            }
            std::memcpy(lo+n/2+i/4,&extra,2);
        }
    }
    data.reserve(data.size()+n);
    std::vector<U> count(escape+1),ids(escape),freq(escape+1),cdf(escape+1);
    for(size_t i=0;i<n;i+=group) ++count[symbol<group>(a+i,b+i)];
    std::iota(ids.begin(),ids.end(),0);
    auto popular=[&](U l,U r) {return count[l]==count[r]?l<r:count[l]>count[r];};
    std::partial_sort(ids.begin(),ids.begin()+alphabet-1,ids.end(),popular);
    ids.resize(alphabet-1);
    while(!ids.empty() && !count[ids.back()]) ids.pop_back();
    U missed=U(n/group);
    for(U id:ids) missed-=count[id];
    count[escape]=missed;
    ids.push_back(escape);
    if(ids.size()==1) ids.push_back(0);
    // Reserve one slot per symbol, then distribute the rest by frequency.
    U total=0;
    for(U id:ids) {
        freq[id]=1+U(uint64_t(slots-ids.size())*count[id]/(n/group));
        total+=freq[id];
    }
    for(U i=0;total<slots;i++,total++) ++freq[ids[i]];
    U cursor=0;
    for(U id:ids) {
        cdf[id]=cursor;
        U diff=(id&255u)+((id>>8)<<16)-0x00800080u;
        if constexpr(group==4) {
            diff=0;
            for(int j=0;j<4;j++) diff|=((id>>(4*j))&15)<<(8*j+4);
        }
        if constexpr(group==8) {
            diff=0;
            for(int j=0;j<4;j++) {
                U h0=(id>>(2*j))&3, h1=(id>>(2*j+8))&3;
                diff|=((h0<<6)|(h1<<4))<<(8*j);
            }
        }
        for(U j=0;j<freq[id];j++,cursor++) {
            write(data.data(),2*cursor,freq[id]|(j<<prec)|(id==escape?1u<<31:0));
            write(data.data(),2*cursor+1,diff);
        }
    }
    for(size_t k=0;k<chunks;k++) {
        U x[states], used=0;
        using Literal=std::array<W,group>;
        Literal literals[restart/group];
        std::fill_n(x,states,initial);
        W tmp[restart/2], *end=tmp+restart/2, *p=end;
        for(size_t last=std::min(n,(k+1)*restart);last>k*restart;last-=tile) {
            for(int j=8/group-1;j>=0;j--) for(int l=31;l>=0;l--) {
                size_t i=last-tile+l*8+j*group;
                U s=symbol<group>(a+i,b+i);
                if(!freq[s]) s=escape;
                if(s==escape) std::memcpy(&literals[used++],b+i,2*group);
                U &v=x[l+32*(j%2)];
                U f=freq[s];
                if(v>=(f<<(32-prec))) { *--p=W(v); v>>=16; }
                v=((v/f)<<prec)+v%f+cdf[s];
            }
        }
        size_t start=data.size(), payload=(end-p)*2;
        write(data.data(),offsets+k,start);
        data.resize(start+sizeof(x)+((payload+2*group-1)&~size_t(2*group-1))+used*2*group);
        std::memcpy(data.data()+start,x,sizeof(x));
        std::memcpy(data.data()+start+sizeof(x),p,payload);
        std::memcpy(data.data()+data.size()-used*2*group,literals,used*2*group);
    }
    write(data.data(),offsets+chunks,data.size());
    return data;
}

template<int group>
inline bool decode(const B* buf,size_t size,const W* a,W *b,size_t n) {
    size_t chunks=(n+restart-1)/restart, header=prefix<group>(chunks,n);
    constexpr int states=group==8?32:64;
    const size_t offsets=header_words+bypass<group>(n)/4;
    if(size<header || read(buf,offsets)!=header || read(buf,offsets+chunks)!=size)
        return false;
    for(size_t k=0;k<chunks;k++) {
        U x[states];
        size_t pos=read(buf,offsets+k), back=read(buf,offsets+k+1);
        if(pos+sizeof(x)>back || back>size || back%(2*group)) return false;
        std::memcpy(x,buf+pos,sizeof(x));
        pos+=sizeof(x);
        for(size_t first=k*restart;first<std::min(n,(k+1)*restart);first+=tile) {
            for(int j=0;j<8/group;j++) for(int l=0;l<32;l++) {
                U& v=x[l+32*(j%2)];
                U offset=2*(v&(slots-1)), entry=read(buf,offset);
                U f=entry&(slots-1), r=(entry>>prec)&(slots-1);
                if(r>=f) return false;
                v=(v>>prec)*f+r;
                if(v<initial) {
                    if(pos+2>back) return false;
                    v=(v<<16)|buf[pos]|(U(buf[pos+1])<<8);
                    pos+=2;
                }
                size_t i=first+l*8+group*j;
                if(entry>>31) {
                    if(pos+2*group>back) return false;
                    back-=2*group;
                    std::memcpy(b+i,buf+back,2*group);
                } else if constexpr(group==8) {
                    U high=read(buf,offset+1);
                    const B* lo=buf+4*header_words;
                    W extra;
                    std::memcpy(&extra,lo+n/2+i/4,2);
                    for(int m=0;m<4;m++) {
                        U h=high>>(8*m),l=lo[i/2+m];
                        b[i+m]=W(a[i+m]+((l&63)|(h&192))-160);
                        b[i+m+4]=W(a[i+m+4]+(((extra>>(4*m))&15)|((l>>2)&48)|((h<<2)&192))-160);
                    }
                } else if constexpr(group==4) {
                    U high=read(buf,offset+1);
                    U low=read(buf,header_words+i/8)>>(4*j);
                    for(int m=0;m<4;m++)
                        b[i+m]=W(a[i+m]+(((high|(low&0x0f0f0f0f))>>(8*m))&255)-136);
                } else {
                    U pair;
                    std::memcpy(&pair,a+i,4);
                    pair+=read(buf,offset+1);
                    std::memcpy(b+i,&pair,4);
                }
            }
        }
        for(U v:x) if(v!=initial) return false;
        if(back-pos>=2*group) return false;
        while(pos<back) if(buf[pos++]) return false;
    }
    return true;
}
} // namespace ans_pair
