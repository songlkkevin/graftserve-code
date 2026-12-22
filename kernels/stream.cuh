#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Only trusted, offline-verified streams are passed to the device.
namespace gs {
using U = uint32_t;
using B = uint8_t;
using W = uint16_t;
constexpr U FULL=0xffffffffu;
constexpr int ROOT12=32;
constexpr int RAW=0, C4=1, ANS=2, BYTE=3, PTR=4, ANS1=5, VEC=6, ANS2=7, HALF_PTR=8, ANS4=9, ANS8=10;
constexpr int DIRECT12=11;
constexpr int ANS8R=12;
constexpr int ANCHOR=13;

struct Fragment {
    U p[4];
    __device__ __forceinline__ static Fragment load(const void* addr) {
        uint4 a=*static_cast<const uint4*>(addr);
        return {{a.x,a.y,a.z,a.w}};
    }
};
// In generic PRMT, selectors 8..15 replicate the selected byte's sign.
// Keep bit 11 of the sign extension and seven magnitude bits, then
// expand both halfwords at once. There is no carry into the high word.
template<int selector>
__device__ __forceinline__ U anchor_pair(U x) {
    U t;
    asm("prmt.b32 %0,%1,0,%2;" : "=r"(t) : "r"(x), "n"(selector));
    return (t&0x087f087fu)*16+0x38083808u;
}
__device__ __forceinline__ Fragment expand_anchor(uint2 a) {
    return {{anchor_pair<0x9180>(a.x),anchor_pair<0xb3a2>(a.x),
             anchor_pair<0x9180>(a.y),anchor_pair<0xb3a2>(a.y)}};
}
__device__ __forceinline__ Fragment anchor_tile(const B* base,int tile,int lane) {
    return expand_anchor(reinterpret_cast<const uint2*>(base)[tile*32+lane]);
}
__device__ __forceinline__ Fragment exact_root(const B* base,int tile,int lane,int n,Fragment a) {
    U side=reinterpret_cast<const U*>(base+n)[tile*32+lane];
    if(side<U(n/8)) return Fragment::load(base+n+n/2+16*side);
    U x=side&0x0f0f0f0f,y=(side>>4)&0x0f0f0f0f;
    return {{a.p[0]-0x00080008+__byte_perm(x,0,0x4140),
             a.p[1]-0x00080008+__byte_perm(x,0,0x4342),
             a.p[2]-0x00080008+__byte_perm(y,0,0x4140),
             a.p[3]-0x00080008+__byte_perm(y,0,0x4342)}};
}
__device__ __forceinline__ Fragment expand_r12(const B* base,uint2 low,U h) {
    U a=(h&0x87878787u)|0x38383838u;
    U b=(__funnelshift_r(h,h,4)&0x87878787u)|0x38383838u;
    Fragment f={{__byte_perm(low.x,a,0x5140),__byte_perm(low.x,a,0x7362),
                 __byte_perm(low.y,b,0x5140),__byte_perm(low.y,b,0x7362)}};
    if(!low.x) f=Fragment::load(base+16*low.y);
    return f;
}
__device__ __forceinline__ Fragment r12_tile(const B* base,int tile,int lane,int n) {
    const int i=tile*32+lane;
    return expand_r12(base,reinterpret_cast<const uint2*>(base)[i],reinterpret_cast<const U*>(base+n)[i]);
}

__device__ __forceinline__ W restore(W base, U z) {
    W u=(base&0x8000) ? W(~base) : W(base^0x8000);
    u=W(u+((z>>1)^-(z&1)));
    return (u&0x8000) ? W(u^0x8000) : W(~u);
}

// BFX1. Each lane owns eight tags. Exclusive scan the lengths of the
// normal-value bit strings, then extract from a single 64-bit window.
__device__ __forceinline__ Fragment c4_tile(const B *data, int tile, Fragment root,
                                           U* scratch, int lane) {
    int mode=data[5];
    int lo=mode<2?0:mode==2?2:4;
    int hi=mode==0?4:mode==2?6:8;
    const B* tag=data+reinterpret_cast<const U*>(data+16)[tile];
    U flags=tag[lane];
    int count=tag[32];
    const B *ex=tag+33;
    if(count==255) count+=*ex++;
    U exceptions[8]={};
    int num=0;
    if(count) {
        #pragma unroll
        for(int j=0;j<8;++j) scratch[32*j+lane]=0;
        __syncwarp();
        for(int j=lane;j<count;j+=32) {
            const B* q=ex+3*j;
            U pos=q[0];
            scratch[(pos%8)*32+pos/8]=0x10000|q[1]|(U(q[2])<<8);
        }
        __syncwarp();
        #pragma unroll
        for(int j=0;j<8;++j) {
            exceptions[j]=scratch[32*j+lane];
            num+=exceptions[j]>>16;
        }
        __syncwarp();
    }
    int len=(8-num)*lo+__popc(flags)*(hi-lo);
    int before=len;
    #pragma unroll
    for(int stride=1;stride<32;stride*=2) {
        int t=__shfl_up_sync(FULL,before,stride);
        if(lane>=stride) before+=t;
    }
    before-=len;
    const B* raw=ex+3*count+before/8;
    const U* p=reinterpret_cast<const U*>(uintptr_t(raw)&~uintptr_t(3));
    int shift=8*(uintptr_t(raw)&3)+(before&7);
    // Packer reserves a 12-byte device guard at the end of the matrix.
    U w0=__funnelshift_r(p[0],p[1],shift), w1=__funnelshift_r(p[1],p[2],shift);
    Fragment f;
    int bit=0;
    #pragma unroll
    for(int i=0;i<4;++i) {
        U pair=0;
        #pragma unroll
        for(int j=0;j<2;++j) {
            const int k=2*i+j;
            bool high=flags&(1<<k);
            int width=high?hi:lo;
            U v=bit<32 ? __funnelshift_r(w0,w1,bit) : w1>>(bit&31);
            U z=(v&((1u<<width)-1))+(high?(1u<<lo):0);
            W b=static_cast<W>(root.p[i]>>(16*j));
            W result=exceptions[k]? W(exceptions[k]) : restore(b,z);
            pair|=U(result)<<(16*j);
            bit+=exceptions[k]?0:width;
        }
        f.p[i]=pair;
    }
    return f;
}

// Two independent 16-bit words can use a single u32 add. For a normal
// lane both halfword results are in [0,65535], so the net cross carry
// (including the borrow from subtracting the two biases) is exactly zero.
__device__ __forceinline__ Fragment add_bytes(Fragment r, uint2 d) {
    constexpr U bias=0x00800080;
    return {{r.p[0]+__byte_perm(d.x,0,0x4140)-bias,
             r.p[1]+__byte_perm(d.x,0,0x4342)-bias,
             r.p[2]+__byte_perm(d.y,0,0x4140)-bias,
             r.p[3]+__byte_perm(d.y,0,0x4342)-bias}};
}
__device__ __forceinline__ Fragment pointer_decode(const B *data,uint2 d,Fragment root) {
    Fragment f=add_bytes(root,d);
    if(!d.x) f=Fragment::load(data+16*d.y);
    return f;
}
template<bool Pointer,bool Paired=false>
__device__ __forceinline__ Fragment byte_tile(const B *data, int tile, Fragment root,
                                              int lane, int n) {
    const uint2* in=reinterpret_cast<const uint2*>(data);
    int i=tile*32+lane;
    if constexpr(Paired) if((tile|1)<n/256) i=tile/2*64+lane*2+tile%2;
    uint2 d=in[i];
    if constexpr(Pointer) return pointer_decode(data,d,root);
    Fragment a=add_bytes(root,d);
    if constexpr(!Pointer) {
        uint2 h=in[n/8+tile];
        if((h.y>>lane)&1) {
            uint2 tail=in[h.x+__popc(h.y&((1u<<lane)-1))];
            a={{d.x,d.y,tail.x,tail.y}};
        }
    }
    return a;
}

__device__ __forceinline__ Fragment expand_half(const B* data,uint2 q,Fragment root) {
    const uint2* stream=reinterpret_cast<const uint2*>(data);
    Fragment a=add_bytes(root,q);
    if(q.x<(1u<<28)) {
        uint2 x=stream[q.x];
        a.p[0]=x.x;
        a.p[1]=x.y;
    }
    if(q.y<(1u<<28)) {
        uint2 y=stream[q.y];
        a.p[2]=y.x;
        a.p[3]=y.y;
    }
    return a;
}

template<int Method>
__device__ __forceinline__ Fragment fixed_tile(const B* data,int tile,Fragment root,
                                               int lane,int n) {
    if constexpr(Method==HALF_PTR || Method==ANCHOR) {
        return expand_half(data,reinterpret_cast<const uint2*>(data)[tile*32+lane],root);
    } else return byte_tile<Method!=BYTE,Method==VEC>(data,tile,root,lane,n);
}

struct AnsStream {
    U x;
    const W *in;
    __device__ __forceinline__ void start(const B *addr,int lane) {
        x=reinterpret_cast<const U*>(addr)[lane];
        in=reinterpret_cast<const W*>(addr+128);
    }
    __device__ __forceinline__ U pop(const U *table,int lane) {
        U slot=x&2047;
        U entry=__ldg(table+slot);
        U f=(entry>>8)&2047;
        x=f*(x>>11)+slot-(entry>>19);
        U mask=__ballot_sync(FULL,x<65536);
        int rank=__popc(mask&((1u<<lane)-1));
        if(x<65536) x=(x<<16)|in[rank];
        in+=__popc(mask);
        return entry&255;
    }
};

struct ByteAnsDecoder : AnsStream {
    __device__ __forceinline__ U word(const U *table,U root,U before) {
        U e=__ldg(table+(x&2047));
        U sym=e>>24;
        x=((e>>11)&2047)*(x>>11)+(e&2047);
        U refill=__ballot_sync(FULL,x<65536), raw=__ballot_sync(FULL,!sym);
        int advance=__popc(refill);
        if(x<65536) x=(x<<16)|in[__popc(refill&before)];
        U value=(root+sym-128)&0xffff;
        if(!sym) value=in[advance+__popc(raw&before)];
        in+=advance+__popc(raw);
        return value;
    }
    __device__ __forceinline__ Fragment next(const B *data,int tile,Fragment root,int lane) {
        const U *table=reinterpret_cast<const U*>(data);
        if(!(tile&15)) start(data+table[2048+tile/16],lane);
        Fragment f;
        U before=(1u<<lane)-1;
        #pragma unroll
        for(int i=0;i<4;i++) {
            U lo=word(table,root.p[i],before);
            U hi=word(table,root.p[i]>>16,before);
            f.p[i]=lo|(hi<<16);
        }
        return f;
    }
};

template<int group>
struct PairDecoder {
    U x[2];
    const W *in;
    const U *back;
    __device__ __forceinline__ Fragment next(const B* data,int tile,Fragment root,int lane,int n) {
        if(!(tile&15)) {
            const U* h=reinterpret_cast<const U*>(data)+8192+(group==8?3*(n/16):group==4?n/8:0)+tile/16;
            const U* init=reinterpret_cast<const U*>(data+h[0]);
            x[0]=init[lane];
            if constexpr(group!=8) x[1]=init[lane+32];
            in=reinterpret_cast<const W*>(init+(group==8?32:64));
            back=reinterpret_cast<const U*>(data+h[1]);
        }
        U before=(1u<<lane)-1;
        Fragment f;
        U low=0;
        if constexpr(group>=4) low=reinterpret_cast<const U*>(data)[8192+tile*32+lane];
        U extra=0;
        if constexpr(group==8)
            extra=reinterpret_cast<const W*>(data+32768+n/2)[tile*32+lane];
        #pragma unroll
        for(int j=0;j<8/group;j++) {
            U v=x[j%2];
            uint2 e=__ldg(reinterpret_cast<const uint2*>(data)+(v&4095));
            v=(v>>12)*(e.x&4095)+((e.x>>12)&4095);
            U mask=__ballot_sync(FULL,v<65536);
            U raw=__ballot_sync(FULL,e.x>>31);
            if(v<65536) v=(v<<16)|in[__popc(mask&before)];
            if constexpr(group==2) {
                U pair=root.p[j]+e.y;
                if(e.x>>31) pair=back[-1-__popc(raw&before)];
                f.p[j]=pair;
            } else if constexpr(group==8) {
                U r=__byte_perm(extra,0,0x1100);
                U l=(r&0x000f000f)|((r>>4)&0x0f000f00);
                U a=(low&0x3f3f3f3f)|(e.y&0xc0c0c0c0);
                U b=l|((low>>2)&0x30303030)|((e.y<<2)&0xc0c0c0c0);
                f={{root.p[0]+__byte_perm(a,0,0x4140)-0x00a000a0,
                    root.p[1]+__byte_perm(a,0,0x4342)-0x00a000a0,
                    root.p[2]+__byte_perm(b,0,0x4140)-0x00a000a0,
                    root.p[3]+__byte_perm(b,0,0x4342)-0x00a000a0}};
                if(e.x>>31) f=Fragment::load(back-4*(1+__popc(raw&before)));
            } else {
                U d=e.y|((low>>(4*j))&0x0f0f0f0f);
                uint2 pair=make_uint2(root.p[j*2]+__byte_perm(d,0,0x4140)-0x00880088,
                                      root.p[j*2+1]+__byte_perm(d,0,0x4342)-0x00880088);
                if(e.x>>31) pair=reinterpret_cast<const uint2*>(back)[-1-__popc(raw&before)];
                f.p[2*j]=pair.x;
                f.p[2*j+1]=pair.y;
            }
            x[j%2]=v;
            in+=__popc(mask);
            back-=(group/2)*__popc(raw);
        }
        return f;
    }
};

// One rANS lookup for eight words, no renormalization or warp-wide scan.
// Swap two independent states so the next LUT load can start early.
struct RegisterDecoder {
    U x,y;
    __device__ __forceinline__ Fragment next(const B* data,int tile,Fragment root,int lane,int n) {
        const U *states=reinterpret_cast<const U*>(data+8192);
        const U *lo=states+64*((n+4095)/4096);
        if(!(tile&15)) {
            x=states[(tile/16)*64+lane];
            y=states[(tile/16)*64+lane+32];
        }
        U i=tile*32+lane;
        U low=lo[i], extra=reinterpret_cast<const W*>(lo+n/8)[i];
        uint2 e=__ldg(reinterpret_cast<const uint2*>(data)+(x&1023));
        U v=(x>>10)*(e.x&1023)+((e.x>>10)&1023);
        x=y;
        y=v;
        U r=__byte_perm(extra,0,0x1100);
        U l=(r&0x000f000f)|((r>>4)&0x0f000f00);
        U a=(low&0x3f3f3f3f)|(e.y&0xc0c0c0c0);
        U b=l|((low>>2)&0x30303030)|((e.y<<2)&0xc0c0c0c0);
        Fragment f={{root.p[0]+__byte_perm(a,0,0x4140)-0x00a000a0,
                     root.p[1]+__byte_perm(a,0,0x4342)-0x00a000a0,
                     root.p[2]+__byte_perm(b,0,0x4140)-0x00a000a0,
                     root.p[3]+__byte_perm(b,0,0x4342)-0x00a000a0}};
        if(e.x>>31) f=Fragment::load(data+16*low);
        return f;
    }
};

struct AnsDecoder {
    AnsStream lo,hi;
    __device__ __forceinline__ Fragment next(const B *data,int tile,Fragment root,int lane) {
        const U *table=reinterpret_cast<const U*>(data);
        if(!(tile&15)) {
            const U* off=table+4096+2*(tile/16);
            lo.start(data+off[0],lane);
            hi.start(data+off[1],lane);
        }
        Fragment f;
        #pragma unroll
        for(int i=0;i<4;++i) {
            U z0=lo.pop(table,lane)|(hi.pop(table+2048,lane)<<8);
            U z1=lo.pop(table,lane)|(hi.pop(table+2048,lane)<<8);
            f.p[i]=restore(W(root.p[i]),z0)|(U(restore(W(root.p[i]>>16),z1))<<16);
        }
        return f;
    }
};
} // namespace gs
