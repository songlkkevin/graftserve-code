#pragma once
// Directly read the seven arrays emitted by xxyux/ZipServ. Matrix tiles in
// its 64x64 layout contain four 16x64 strips. Each strip holds 16 8x8 tiles
// already ordered TL, BL, TR, BR for an MMA. Reconstruct the four independent
// 16-bit pairs per lane, without writing a dense base or variant to HBM.
namespace gs {
using Mask=unsigned long long;
constexpr int ZIP_ROOT=16;
__device__ __forceinline__ W zip_word(const B* common,const W* full,int e,
                                      int a,int b) {
    if(!e) return full[b];
    U x=common[a];
    return W(((x&128)<<8)|(e<<7)|(x&127));
}

__device__ __forceinline__ Fragment zip_tile(const B* base,int tile,int d,int lane) {
    auto h=reinterpret_cast<const U*>(base);
    const B* common=base+h[0];
    const W* full=reinterpret_cast<const W*>(base+h[1]);
    int row=tile/(d/16);
    int global=(row/4)*(d/64)+(tile%(d/16))/4;
    int strip=global*4+row%4;
    int map_index=strip*16+lane%16;
    Mask x=reinterpret_cast<const Mask*>(base+h[2])[map_index];
    Mask y=reinterpret_cast<const Mask*>(base+h[3])[map_index];
    Mask z=reinterpret_cast<const Mask*>(base+h[4])[map_index];
    uint2 local=reinterpret_cast<const uint2*>(base+h[5])[strip];
    uint2 offset=reinterpret_cast<const uint2*>(base+h[6])[global];
    int hits=__popcll(x|y|z);
    int sum=hits;
    #pragma unroll
    for(int i=1;i<16;i*=2) {
        int v=__shfl_up_sync(FULL,sum,i,16);
        if((lane%16)>=i) sum+=v;
    }
    Fragment r;
    #pragma unroll
    for(int j=0;j<4;j++) {
        int tile8=(tile%4)*4+j;
        Mask lo=__shfl_sync(FULL,x,tile8);
        Mask mi=__shfl_sync(FULL,y,tile8);
        Mask hi=__shfl_sync(FULL,z,tile8);
        int pos=lane*2;
        int high=__shfl_sync(FULL,sum-hits,tile8)+__popcll((lo|mi|hi)&((1ull<<pos)-1));
        int raw=offset.y+local.y+tile8*64+pos-high;
        high+=offset.x+local.x;
        U a=U(lo>>pos), b=U(mi>>pos), c=U(hi>>pos);
        U e0=(a&1)|((b&1)<<1)|((c&1)<<2);
        U e1=((a&2)>>1)|(b&2)|((c&2)<<1);
        W first=zip_word(common,full,e0?h[7]+e0:0,high,raw);
        W second=zip_word(common,full,e1?h[7]+e1:0,high+(e0!=0),raw+!e0);
        r.p[j]=U(first)|(U(second)<<16);
    }
    return r;
}
} // namespace gs
