#pragma once
#include "ans_pair.hpp"
#include <stdexcept>

// Two interleaved rANS registers per lane, each encoding eight symbols.
// A symbol describes the high two bits of eight oriented ULP bytes. Unlike
// ans8, there is deliberately no refill stream. If an encoded register
// would overflow, replace the least probable remaining symbol by a literal.
// The literal has CDF zero, so even an all-literal group always fits.
namespace ans_register {
using namespace t2;
using ans_byte::read;
using ans_byte::write;
using ans_pair::escape;
constexpr U prec=10, slots=1u<<prec, mask=slots-1;
constexpr size_t header=slots*8, restart=4096, states=64;

struct Model {
    std::vector<U> freq,cdf;
    Model(const W *a,const W *b,size_t n,B *data):freq(escape+1),cdf(escape+1) {
        std::vector<U> counts(escape+1), top(escape);
        for(size_t i=0;i<n;i+=8) ++counts[ans_pair::symbol<8>(a+i,b+i)];
        std::iota(top.begin(),top.end(),0);
        auto popular=[&](U l,U r) {return counts[l]==counts[r]?l<r:counts[l]>counts[r];};
        std::partial_sort(top.begin(),top.begin()+255,top.end(),popular);
        top.resize(255);
        while(!top.empty() && !counts[top.back()]) top.pop_back();
        U missed=n/8;
        for(U id:top) missed-=counts[id];
        if(top.empty()) top.push_back(0);
        // Give literals a count of at least 1/16 of the training symbols.
        counts[escape]=std::max(missed,U(n/128));
        U total=n/8-missed+counts[escape];
        top.insert(top.begin(),escape);
        U mass=0;
        for(U id:top) {
            freq[id]=1+U(uint64_t(slots-top.size())*counts[id]/total);
            mass+=freq[id];
        }
        for(size_t j=0;mass<slots;j++,mass++) ++freq[top[j]];
        U cursor=0;
        for(U id:top) {
            cdf[id]=cursor;
            U high=0;
            for(int j=0;j<4;j++)
                high|=((((id>>(2*j))&3)<<6)|(((id>>(2*j+8))&3)<<4))<<(8*j);
            for(U j=0;j<freq[id];j++,cursor++) {
                write(data,2*cursor,freq[id]|(j<<prec)|(id==escape?1u<<31:0));
                write(data,2*cursor+1,high);
            }
        }
    }
    U encode(U *symbols,int count) const {
        for(;;) {
            uint64_t x=0;
            for(int j=count-1;j>=0;j--) {
                U id=symbols[j], f=freq[id];
                x=((x/f)<<prec)+(x%f)+cdf[id];
                if(x>UINT32_MAX) break;
            }
            if(x<=UINT32_MAX) return U(x);
            int rare=-1;
            for(int j=0;j<count;j++)
                if(symbols[j]!=escape && (rare==-1 || freq[symbols[j]]<freq[symbols[rare]])) rare=j;
            if(rare==-1) throw std::logic_error("all literals must fit");
            symbols[rare]=escape;
        }
    }
};

inline size_t low_start(size_t n) {
    return header+4*states*((n+restart-1)/restart);
}
inline std::vector<B> encode(const W *a,const W *b,size_t n) {
    const size_t low=low_start(n);
    std::vector<B> data(low+3*n/4);
    Model model(a,b,n,data.data());
    // Lay literals out in the same order as the two predicated warp loads.
    for(size_t base=0;base<n;base+=restart) {
        U ids[8][states]={};
        for(size_t lane=0;lane<states;lane++) {
            U sequence[8];
            int count=0;
            for(size_t i=base+lane*8;i<std::min(n,base+restart);i+=8*states) {
                U id=ans_pair::symbol<8>(a+i,b+i);
                sequence[count++]=model.freq[id]?id:escape;
            }
            U x=model.encode(sequence,count);
            write(data.data()+header,base/restart*states+lane,x);
            for(int j=0;j<count;j++) ids[j][lane]=sequence[j];
        }
        for(size_t i=base;i<std::min(n,base+restart);i+=8) {
            size_t k=(i-base)/8;
            if(ids[k/states][k%states]==escape) {
                write(data.data()+low,i/8,U(data.size()/16));
                const auto *q=reinterpret_cast<const B*>(b+i);
                data.insert(data.end(),q,q+16);
            } else {
                W extra=0;
                for(int j=0;j<4;j++) {
                    U x=b[i+j]-a[i+j]+160, y=b[i+j+4]-a[i+j+4]+160;
                    data[low+i/2+j]=B((x&63)|((y&48)<<2));
                    extra|=W((y&15)<<(j*4));
                }
                std::memcpy(data.data()+low+n/2+i/4,&extra,2);
            }
        }
    }
    return data;
}

inline bool decode(const B *data,size_t bytes,const W *a,W *b,size_t n) {
    size_t offset=low_start(n), raw=offset+3*n/4;
    if(bytes<raw || bytes%16) return false;
    const B *low=data+offset;
    for(size_t base=0;base<n;base+=restart) {
        U x[states];
        std::memcpy(x,data+header+4*states*(base/restart),sizeof(x));
        for(size_t i=base;i<std::min(base+restart,n);i+=8) {
            U &v=x[(i/8)%states], idx=v&mask, e=read(data,2*idx);
            U f=e&mask, rank=(e>>prec)&mask;
            if(rank>=f) return false;
            v=(v>>prec)*f+rank;
            if(e>>31) {
                if(raw+16>bytes || read(low,i/8)!=raw/16) return false;
                std::memcpy(b+i,data+raw,16);
                raw+=16;
            } else {
                U high=read(data,2*idx+1);
                W extra;
                std::memcpy(&extra,low+n/2+i/4,2);
                for(int j=0;j<4;j++) {
                    U h=high>>(8*j), l=low[i/2+j];
                    b[i+j]=W(a[i+j]+((h&192)|(l&63))-160);
                    b[i+4+j]=W(a[i+4+j]+(((h<<2)&192)|((l>>2)&48)|((extra>>(4*j))&15))-160);
                }
            }
        }
        for(U v:x) if(v) return false;
    }
    return raw==bytes;
}
} // namespace ans_register
