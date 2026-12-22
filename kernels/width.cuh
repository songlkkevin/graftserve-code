#pragma once
// Decode a lane of two ULP tuples. The operands and tags are already in
// m16n8k16 register order. The root itself is always an exact Direct12 tile.
namespace gs {
template<int Bits, bool Compact=false> struct Residual {
    U x,y,high,first;
    static constexpr int bytes=Bits<8?4:8;
    static constexpr int extra=Bits-bytes;
    template<bool Bypass=false>
    __device__ __forceinline__ void read(const B* data, int i, int n) {
        if constexpr(Bits<8) {
            auto main=reinterpret_cast<const U*>(data)+i;
            U pair=Bypass?__ldcg(main):__ldg(main);
            x=pair&65535;
            y=pair>>16;
        } else {
            auto main=reinterpret_cast<const uint2*>(data)+i;
            uint2 q=Bypass?__ldcg(main):*main;
            x=q.x;
            y=q.y;
        }
        high=0;
        const B* plane=data+(n/8)*bytes;
        if constexpr(extra==1) high=__ldg(plane+i);
        if constexpr(extra>=2) high=__ldg(reinterpret_cast<const W*>(plane)+i);
        if constexpr(extra==3) high|=U(__ldg(plane+n/4+i))<<16;
        first=0;
        if constexpr(Bits<8 || Compact)
            first=__ldg(reinterpret_cast<const U*>(data+(n/8)*Bits)+i/(Compact?256:512));
    }

    template<int Half>
    __device__ __forceinline__ void apply(const B* data,U tag,U& a,U& b) const {
        if constexpr(Compact) {
            if(tag<(1u<<27)) {
                auto p=reinterpret_cast<const U*>(data)+first+((tag>>16)&1023);
                U low=p[0];
                U nib=__byte_perm(tag,tag>>4,0x5140);
                U hi=(nib&0x07070707u)|((nib<<4)&0x80808080u)|0x38383838u;
                a=__byte_perm(low,hi,0x5140);
                b=__byte_perm(low,hi,0x7362);
                if(tag&(1u<<26)) { a=low; b=p[1]; }
            }
        } else {
            constexpr U mask=(1u<<Bits)-1;
            constexpr U bias=(1u<<(Bits-1))*0x10001u;
            constexpr int shift=4*extra;
            U top=(high>>(Half*shift))&((1u<<shift)-1);
            if constexpr(Bits<8) tag|=top<<16;
            U z=__funnelshift_r(tag,top,2*Bits);
            a+=(tag&mask)|((tag& (mask<<Bits))<<(16-Bits));
            b+=(z&mask)|((z& (mask<<Bits))<<(16-Bits));
            a-=bias;
            b-=bias;
            if((Bits<8 && tag<1024) || (Bits>8 && !top && tag<(1u<<28))) {
                uint2 raw=reinterpret_cast<const uint2*>(data)[first+tag];
                a=raw.x;
                b=raw.y;
            }
        }
    }

    __device__ __forceinline__ Fragment decode(const B* data, Fragment a) const {
        if constexpr(Bits==8 && !Compact)
            return expand_half(data,make_uint2(x,y),a);
        else {
            if constexpr(Compact) a=add_bytes(a,make_uint2(x,y));
            apply<0>(data,x,a.p[0],a.p[1]);
            apply<1>(data,y,a.p[2],a.p[3]);
            return a;
        }
    }
};
} // namespace gs
