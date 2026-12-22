#pragma once
#include <type_traits>
#include "byte.hpp"

// Four signed, oriented ULPs per tag, ordered exactly as in the U8S
// operand. Each warp stores its exceptions in issue order (half, lane).
// Width 8 reuses the historical byte stream and its absolute uint2 indices.
namespace width_stream {
using namespace t2;
using Tag = uint64_t;

inline bool valid(int id) {
    return (id>=132 && id<=139 && id!=136) || id==152;
}

template<class T> inline void store(B *dst, T x) { std::memcpy(dst,&x,sizeof(x)); }
template<class T> inline T load(const B* src) {
    T x;
    std::memcpy(&x,src,sizeof(x));
    return x;
}

// Each lane loads 4 or 8 main bytes, then 0..3 additional bytes from
// coalesced planes. The third additional byte has its own plane.
template<int Bits> struct Fields {
    static constexpr int bytes=Bits<8?4:8;
    static constexpr int extra=Bits-bytes, shift=4*extra;
    static constexpr int low=bytes*4;
    using Main=std::conditional_t<bytes==4,W,U>;
    static void put(B *data, size_t n, size_t lane, Tag x, Tag y) {
        store(data+bytes*lane, Main(x));
        store(data+bytes*lane+bytes/2, Main(y));
        U high=U((x>>low)|((y>>low)<<shift));
        B *plane=data+(n/8)*bytes;
        if constexpr(extra==1) plane[lane]=B(high);
        if constexpr(extra>=2) store(plane+lane*2,W(high));
        if constexpr(extra==3) plane[n/4+lane]=B(high>>16);
    }
    static Tag get(const B *data, size_t n, size_t lane, int half) {
        const B *plane=data+(n/8)*bytes;
        U h=0;
        if constexpr(extra==1) h=plane[lane];
        if constexpr(extra>=2) h=load<W>(plane+lane*2);
        if constexpr(extra==3) h|=U(plane[n/4+lane])<<16;
        h=(h>>(shift*half))&((1u<<shift)-1);
        return load<Main>(data+bytes*lane+bytes/2*half)|(Tag(h)<<low);
    }
};

template<int Bits, bool Compact> struct Layout {
    static constexpr bool local=Bits<8 || Compact;
    static constexpr size_t region=Compact?2048:4096;
    static constexpr U unit=Compact?4:8;
    static constexpr U mask=(1u<<Bits)-1;
    static constexpr U bias=1u<<(Bits-1);
    static constexpr U limit=Compact?(1u<<27):Bits<8?1024:byte_stream::pointer_limit;
    static size_t main_bytes(size_t n) {
        size_t offsets=local?(n+region-1)/region:0;
        return n*Bits/8+8*((offsets+1)/2);
    }

    // Compact U8S: top five bits zero indicate an escape. The next bit
    // selects a full literal, the next ten locate it within a 2048-word
    // region. Otherwise 16 tag bits hold four sign/exponent nibbles.
    static Tag escape(std::vector<B>& data, const W *b, U first) {
        U id=U(data.size()/unit)-first;
        const B *p=reinterpret_cast<const B*>(b);
        if constexpr(Compact) {
            U nib=0, lows=0;
            bool ok=true;
            for(int j=0;j<4;j++) {
                U v=b[j];
                ok&=(v&0x7800)==0x3800;
                nib|=(((v>>12)&8)|((v>>8)&7))<<(4*j);
                lows|=U(B(v))<<(8*j);
            }
            if(ok) {
                data.resize(data.size()+4);
                store(data.data()+data.size()-4,lows);
                return (id<<16)|nib;
            }
            id=(id<<16)|(1u<<26);
        }
        data.insert(data.end(),p,p+8);
        return id;
    }

    static std::vector<B> encode(const W *a, const W *b, size_t n) {
        std::vector<B> data(main_bytes(n));
        data.reserve(data.size()+n/4);
        U first=0;
        for(size_t base=0;base<n;base+=tile) {
            if constexpr(local) if(base%region==0) {
                first=U(data.size()/unit);
                store(data.data()+n*Bits/8+4*(base/region),first);
            }
            Tag tags[2][32];
            for(int h=0;h<2;h++) for(int l=0;l<32;l++) {
                const size_t i=base+8*l+4*h;
                Tag tag=0;
                U invalid=0;
                for(int j=0;j<4;j++) {
                    U delta=U(b[i+j])-a[i+j]+bias;
                    invalid|=(delta>>Bits)|((a[i+j]^b[i+j])>>15);
                    tag|=Tag(delta)<<(Bits*j);
                }
                if(invalid || tag<limit) tag=escape(data,b+i,first);
                tags[h][l]=tag;
            }
            for(int l=0;l<32;l++)
                Fields<Bits>::put(data.data(),n,base/8+l,tags[0][l],tags[1][l]);
        }
        return data;
    }

    static bool decode(const B *data, size_t size, const W *a, W *b, size_t n) {
        size_t cur=main_bytes(n);
        if(cur>size) return false;
        if constexpr(local) {
            size_t end=n*Bits/8+4*((n+region-1)/region);
            if(end!=cur && load<U>(data+end)) return false;
        }
        U first=0;
        for(size_t base=0;base<n;base+=tile) {
            if constexpr(local) if(base%region==0) {
                first=load<U>(data+n*Bits/8+4*(base/region));
                if(first!=cur/unit) return false;
            }
            for(int h=0;h<2;h++) for(int l=0;l<32;l++) {
                const size_t i=base+8*l+4*h;
                Tag tag=Fields<Bits>::get(data,n,base/8+l,h);
                if(tag>=limit) {
                    for(int j=0;j<4;j++) {
                        U v=U(a[i+j])+U((tag>>(Bits*j))&mask)-bias;
                        if(v>65535 || ((v^a[i+j])&0x8000)) return false;
                        b[i+j]=W(v);
                    }
                    continue;
                }
                U id=Compact?U(tag>>16)&1023:U(tag);
                if(id!=cur/unit-first) return false;
                if constexpr(Compact) {
                    if(!(tag&(1u<<26))) {
                        if(cur+4>size) return false;
                        for(int j=0;j<4;j++) {
                            U nib=U(tag>>(4*j))&15;
                            b[i+j]=W(((nib&8)<<12)|0x3800|((nib&7)<<8)|data[cur+j]);
                        }
                        cur+=4;
                        continue;
                    }
                    if(tag&65535) return false;
                }
                if(cur+8>size) return false;
                std::memcpy(b+i,data+cur,8);
                cur+=8;
            }
        }
        return cur==size;
    }
};

template<class F> auto visit(int id, F fn) {
    if(id&16) return fn(Layout<8,true>());
    switch(id&15) {
        case 4: return fn(Layout<4,false>());
        case 5: return fn(Layout<5,false>());
        case 6: return fn(Layout<6,false>());
        case 7: return fn(Layout<7,false>());
        case 9: return fn(Layout<9,false>());
        case 10: return fn(Layout<10,false>());
        default: return fn(Layout<11,false>());
    }
}

inline std::vector<B> encode(int id, const W *a, const W *b, size_t n) {
    return visit(id,[&](auto fmt) { return fmt.encode(a,b,n); });
}

inline bool decode(int id, const B* data, size_t size, const W *a, W *b, size_t n) {
    return visit(id,[&](auto fmt) { return fmt.decode(data,size,a,b,n); });
}
} // namespace width_stream
