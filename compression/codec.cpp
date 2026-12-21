// Lossless BF16 deltas. Measure encoded bytes and verify each matrix in memory.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using B = uint8_t;
using W = uint16_t;
using U = uint32_t;
constexpr unsigned widths[][2]={{0,4},{0,8},{2,6},{4,8}};
constexpr size_t tile=256;
constexpr unsigned header=16;

W ordered(W b) { return b&0x8000 ? W(~b) : W(b^0x8000); }
W inverse(W u) { return u&0x8000 ? W(u^0x8000) : W(~u); }
W zig(W d) { return W((d<<1) ^ (0u-(d>>15))); }
W unzig(W z) { return W((z>>1) ^ (0u-(z&1))); }

// A byte count can overflow only at 256. Use an escape for 255 and 256.
void count_put(B *&p, unsigned n) {
    *p++=B(std::min(n,255u));
    if(n>=255) *p++=B(n-255);
}
unsigned count_get(const B *&p) {
    unsigned n=*p++;
    if(n==255) n+=*p++;
    return n;
}
void put32(B *p, uint32_t x) { for(int i=0;i<4;++i) p[i]=B(x>>(8*i)); }
uint32_t get32(const B *p) {
    return p[0] | (p[1]<<8) | (p[2]<<16) | (uint32_t(p[3])<<24);
}
void set(B *bits, unsigned i) { bits[i>>3] |= 1u<<(i&7); }
bool has(const B *bits, unsigned i) { return (bits[i>>3]>>(i&7))&1; }

struct Plan {
    unsigned mode=0;
    uint64_t bits=UINT64_MAX;
    explicit Plan(const std::vector<W>& z) {
        // The largest normal code supported by the four frozen widths is 271.
        uint64_t h[273]={};
        for(auto v:z) ++h[std::min<unsigned>(v,272)];
        for(unsigned i=1;i<=272;i++) h[i]+=h[i-1];
        for(unsigned m=0;m<4;m++) {
            auto [u,v]=widths[m];
            uint64_t lo=h[(1u<<u)-1], ordinary=h[(1u<<u)+(1u<<v)-1];
            uint64_t cost=lo*u+(ordinary-lo)*v+(z.size()-ordinary)*24;
            if(cost<bits) { bits=cost; mode=m; }
        }
    }
};

// One bitmap, a count and (position, raw BF16) exceptions per tile.
// Ordinary values use one of two fixed widths and are padded once per tile.
void encode(const W *var, const W *codes, unsigned n, unsigned mode, B *&p) {
    auto [u,v]=widths[mode];
    unsigned a=1u<<u, b=a+(1u<<v);
    B *tags=p;
    std::memset(tags,0,32);
    p+=32;
    B coo[3*tile], *q=coo;
    B normal[tile], *w=normal;
    unsigned out=0, bits=0, acc=0;
    for(unsigned i=0;i<n;i++) {
        unsigned z=codes[i];
        if(z>=b) {
            *q++=B(i);
            *q++=B(var[i]); *q++=B(var[i]>>8);
            ++out;
            continue;
        }
        bool high=z>=a;
        if(high) { set(tags,i); z-=a; }
        acc|=z<<bits;
        bits+=high?v:u;
        if(bits>=8) { *w++=B(acc); bits-=8; acc>>=8; }
    }
    if(bits) *w++=B(acc);
    count_put(p,out);
    std::memcpy(p,coo,q-coo); p+=q-coo;
    std::memcpy(p,normal,w-normal); p+=w-normal;
}

bool decode(const W *base, const W *var, unsigned n, unsigned mode, const B *p, const B *end) {
    const B *tags=p;
    p+=32;
    unsigned left=count_get(p);
    const B *pos=p;
    p+=left*3;
    auto [u,v]=widths[mode];
    unsigned bits=0, acc=0;
    for(unsigned i=0;i<n;i++) {
        W z;
        if(left && pos[0]==i) {
            --left;
            if(W(pos[1] | (pos[2]<<8))!=var[i]) return false;
            pos+=3;
            continue;
        }
        bool high=has(tags,i);
        unsigned width=high?v:u;
        if(bits<width) { if(p==end) return false; acc|=unsigned(*p++)<<bits; bits+=8; }
        z=W((acc&((1u<<width)-1))+(high?(1u<<u):0));
        acc>>=width; bits-=width;
        if(inverse(W(ordered(base[i])+unzig(z)))!=var[i]) return false;
    }
    return p==end && !left && !acc;
}

uint64_t c4(const W *a, const W *b, const std::vector<W>& z) {
    Plan plan(z);
    const size_t n=z.size(), nt=(n+tile-1)/tile;
    // The bound includes the extended count and up to seven pad bits per tile.
    size_t cap=header+4*(nt+1)+nt*35+(plan.bits+7)/8;
    std::vector<B> buf(cap);
    B *d=buf.data(), *dir=d+header, *p=dir+4*(nt+1);
    put32(d,0x31584642); d[4]=0; d[5]=B(plan.mode);
    put32(d+8,uint32_t(n)); put32(d+12,uint32_t(nt));
    for(size_t i=0;i<nt;i++) {
        put32(dir+i*4,uint32_t(p-d));
        size_t j=i*tile;
        encode(b+j,z.data()+j,std::min(tile,n-j),plan.mode,p);
    }
    put32(dir+nt*4,uint32_t(p-d));
    if(p>d+cap || size_t(p-d)>UINT32_MAX || get32(d+8)!=n ||
       get32(d+12)!=nt || d[4]!=0 || d[5]!=plan.mode) throw std::runtime_error("header");
    for(size_t i=0;i<nt;i++) {
        size_t j=i*tile;
        if(!decode(a+j,b+j,std::min(tile,n-j),d[5],
                      d+get32(dir+4*i), d+get32(dir+4*(i+1)))) throw std::runtime_error("decode");
    }
    return p-d;
}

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

// Serialize the words for each independent chunk in reverse decode order.
// Check every symbol, final state and stream boundary, then reuse the buffer.
uint64_t rans(const std::vector<B> &src) {
    Table t(src);
    size_t blocks=src.size()/chunk;
    uint64_t cost=sizeof(t.lut)+blocks*(states+1)*sizeof(U)+src.size()%chunk;
    W words[chunk];
    for(size_t block=0;block<blocks;block++) {
        const B *p=src.data()+block*chunk;
        U x[states];
        std::fill_n(x,states,initial);
        W *ptr=words+chunk;
        for(int step=511;step>=0;step--) {
            for(int parity=1;parity>=0;parity--) for(int i=62+parity;i>=0;i-=2) {
                B s=p[step*states+i];
                U f=t.freq[s], v=x[i];
                if(v>=(f<<(32-bits))) { *--ptr=W(v); v>>=16; }
                x[i]=((v/f)<<bits)+v%f+t.cdf[s];
            }
        }
        cost+=(words+chunk-ptr)*sizeof(W);
        for(int step=0;step<512;step++) {
            for(int parity=0;parity<2;parity++) for(int i=parity;i<64;i+=2) {
                U v=x[i], low=v&(scale-1), entry=t.lut[low];
                if(B(entry)!=p[step*states+i]) throw std::runtime_error("rANS symbol");
                v=((entry>>8)&(scale-1))*(v>>bits)+low-(entry>>19);
                if(v<initial) {
                    if(ptr==words+chunk) throw std::runtime_error("rANS truncated");
                    v=(v<<16)|*ptr++;
                }
                x[i]=v;
            }
        }
        if(ptr!=words+chunk) throw std::runtime_error("rANS trailing words");
        for(U v:x) if(v!=initial) throw std::runtime_error("rANS state");
    }
    return cost;
}

} // namespace

// Return bytes for T2 + rANS, T2 + C4 and BitX + rANS, in that order.
extern "C" int measure(const W *a, const W *b, size_t n, uint64_t *sizes) {
    if(!a || !b || !sizes || !n || n>UINT32_MAX/6) return -1;
    try {
        std::vector<B> hi(n), lo(n);
        {
            std::vector<W> z(n);
            for(size_t i=0;i<n;i++) {
                z[i]=zig(W(ordered(b[i])-ordered(a[i])));
                hi[i]=B(z[i]>>8);
                lo[i]=B(z[i]);
            }
            sizes[1]=c4(a,b,z);
        }
        sizes[0]=rans(hi)+rans(lo);
        for(size_t i=0;i<n;i++) {
            W z=W(hi[i]<<8 | lo[i]);
            if(inverse(W(ordered(a[i])+unzig(z)))!=b[i]) return -2;
            W x=a[i]^b[i];
            hi[i]=B(x>>7);
            lo[i]=B(((x>>8)&128)|(x&127));
        }
        sizes[2]=rans(hi)+rans(lo);
        for(size_t i=0;i<n;i++) {
            W x=W((hi[i]<<7)|((lo[i]&128)<<8)|(lo[i]&127));
            if((a[i]^x)!=b[i]) return -3;
        }
        return 0;
    } catch(const std::exception&) { return -4; }
}
