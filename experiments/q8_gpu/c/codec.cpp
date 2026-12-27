// One code per adjacent BF16 pair. The class is known from the two base
// exponents. Short and literal corrections are private to a 16x32 packet.
#include "pair_io.hpp"
#include <algorithm>
#include <cstdlib>
#include <vector>

namespace {
using namespace pair_lut;
constexpr U magic = 0x31435045u;
constexpr U dense = 0x80000000u;
int ctx(U a) { return ((a >> 9) & 1) | ((a >> 24) & 2); }
int bin(int x, int y) {
    if ((unsigned(x+128) | unsigned(y+128)) >= 256) return -1;
    return (x+128) | ((y+128) << 8);
}
U expand(U k) { return U((k&255)-128) + (U((k>>8)-128)<<16); }
int at(int t,int q,int d) { return pos(t,(q/4)%32,(q&3)+4*(q/128),d); }
size_t align128(size_t x) { return (x+127) & ~size_t(127); }
struct Plan {
    std::vector<int> id = std::vector<int>(4*65536,-1);
    U tab[4][256]{};
    int slots;
    Plan(const W *a,const W *b,int n,int forced){
        std::vector<U> f(id.size());
        for(int i=0;i<n;i+=2) {
            int k=bin(b[i]-a[i],b[i+1]-a[i+1]);
            if(k>=0) ++f[ctx(read<U>(a+i))*65536+k];
        }
        L hits=0, extra=0;
        for(int c=0;c<4;c++){
            int start=c*65536;
            std::vector<int> idx;
            for(int i=0;i<65536;i++) if(f[start+i]) idx.push_back(start+i);
            int r=std::min(256,int(idx.size()));
            std::partial_sort(idx.begin(),idx.begin()+r,idx.end(),[&](int i,int j){
                return f[i]!=f[j]?f[i]>f[j]:i<j;
            });
            for(int i=0;i<r;i++){
                id[idx[i]]=i;
                tab[c][i]=expand(W(idx[i]));
                (i<128?hits:extra)+=f[idx[i]];
            }
        }
        slots=forced?1<<(forced-1):((extra*16>U(n/2) || hits*5<U(n/2)*3ull)?256:128);
    }
};
} // namespace
extern "C" int encode_abc(const W *a,const W *b,int n,int d,int width,L *stats,B **buf,size_t *sz){
    if(!a || !b || !stats || !buf || !sz || !valid_shape(n,d) ||
        (width && width!=8 && width!=9)) return 1;
    try{
        int count=n*d, blocks=count/512;
        Plan plan(a,b,count,width);
        int s=plan.slots, nsmax=s==128?96:128;
        // 128 B header, 4 tables, 8 bit body, optional high bit, directory, left guard.
        int body=128+16*s, high=body+count/2, index=high+(s==256?count/16:0);
        int side=index+4*blocks+256;
        std::vector<B> out(side,0);
        out.reserve(side+count/2);
        for(int c=0;c<4;c++) std::memcpy(out.data()+128+4*s*c,plan.tab[c],4*s);
        L shorts=0,literals=0,heavy=0,peak=0,more=0,most_short=0;
        for(int t=0;t<blocks;t++){
            U raw[256], ids[256];
            W small[128];
            int ns=0,nr=0;
            for(int q=0;q<256;q++){
                int i=at(t,q,d);
                U A=read<U>(a+i);
                int k=bin(b[i]-a[i],b[i+1]-a[i+1]);
                int j=k<0?-1:plan.id[ctx(A)*65536+k];
                if(unsigned(j)<U(s)) ids[q]=s+j;
                else if(k>=0 && ns<nsmax) {
                    small[ns]=W(k);
                    ids[q]=nsmax-1-ns++;
                } else {
                    raw[nr]=read<U>(b+i)-A;
                    ids[q]=nsmax+nr++;
                }
            }
            peak=std::max<L>(peak,ns+nr);
            if(nr>s-nsmax){
                // Store all 256 additions for this packet, without changing
                // any other packet's table. The tag stream holds direct IDs.
                ns=0;nr=256;heavy++;
                for(int q=0;q<256;q++){
                    int i=at(t,q,d);
                    raw[q]=read<U>(b+i)-read<U>(a+i);
                    ids[q]=q;
                }
            }
            size_t pivot=out.size()+4*((ns+1)/2);
            out.resize(pivot+nr*4);
            U dir=U(pivot/4);
            if(nr==256) dir|=dense;
            else if(nr>32) {dir|=0x40000000u;more++;}
            put(out.data()+index+4*t,dir);
            for(int j=0;j<ns;j++) put(out.data()+pivot-2*(j+1),small[j]);
            std::memcpy(out.data()+pivot,raw,4*nr);
            for(int q=0;q<256;q++){
                out[body+256*t+q]=B(ids[q]);
                if(s==256) out[high+32*t+(q/4&31)]|=B((ids[q]>>8)<<((q>>7)*4+(q&3)));
            }
            most_short=std::max<L>(most_short,ns);
            shorts+=ns;literals+=nr;
        }
        U header[]={magic,U(n),U(d),U(s),U(out.size())};
        std::memcpy(out.data(),header,sizeof(header));
        out.resize(align128(out.size()+512));
        *sz=out.size(); *buf=static_cast<B *>(std::malloc(*sz));
        if(!*buf) return 2;
        std::memcpy(*buf,out.data(),*sz);
        L report[]={s==256?9ull:8ull,shorts,literals,heavy,peak,more,L(blocks),most_short};
        std::copy_n(report,8,stats);
        return 0;
    } catch(...) {return 3;}
}
extern "C" int decode_abc(const W *a,const B *buf,size_t sz,W *out,int n,int d){
    if(!a||!buf||!out||!valid_shape(n,d)||sz<128) return 1;
    U s=read<U>(buf+12),end=read<U>(buf+16);
    if(read<U>(buf)!=magic || read<U>(buf+4)!=U(n)|| read<U>(buf+8)!=U(d)||
       (s!=128&&s!=256) || align128(size_t(end)+512)!=sz) return 2;
    int nsmax=s==128?96:128;
    int body=128+16*s, high=body+n*d/2,index=high+(s==256?n*d/16:0);
    if(end<U(index+n*d/128+256)) return 3;
    for(int t=0;t<n*d/512;t++){
        U dir=read<U>(buf+index+4*t);
        size_t pivot=size_t(dir&0x3fffffffu)*4;
        if(pivot> end || pivot<U(index+n*d/128+256))return 4;
        for(int q=0;q<256;q++){
            int i=at(t,q,d);
            U A=read<U>(a+i),x=buf[body+256*t+q],delta;
            if(s==256) x|=((buf[high+32*t+(q/4&31)]>>((q>>7)*4+(q&3)))&1)<<8;
            if(!(dir&dense) && x>=s)
                delta=read<U>(buf+128+4*(s*ctx(A)+x-s));
            else if(!(dir&dense) && x<U(nsmax))
                delta=expand(read<W>(buf+pivot-2*(nsmax-x)));
            else {
                size_t offset=pivot+4*((dir&dense)?x:x-nsmax);
                if(offset+4>end)return 5;
                delta=read<U>(buf+offset);
            }
            put(out+i,A+delta);
        }
    }
    return 0;
}
extern "C" void free_abc(B *p){std::free(p);}
