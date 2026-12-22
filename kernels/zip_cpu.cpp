// The same host encoder and layout as the H20 run. No CUDA headers or device code.
#include <cstdint>
#include <cstdlib>
#include <vector>
#define GS_ZIP_HOST_ONLY
#include "zip_bridge.cu"

namespace {
bool verify(const Zipped& z,const BF* w) {
    const int tiles=z.n*z.d/4096;
    for(int tile=0;tile<tiles;tile++) {
        int row=tile/(z.d/64)*64, col=tile%(z.d/64)*64;
        int high=z.global[2*tile], raw=z.global[2*tile+1];
        for(int t=0;t<64;t++) {
            int id=tile*64+t;
            if(t%16==0 && (z.medium[2*(id/16)]!=high-z.global[2*tile] ||
                           z.medium[2*(id/16)+1]!=raw-z.global[2*tile+1])) return false;
            int r=row+(t/16)*16+(t%2)*8, c=col+((t%16)/2)*8;
            uint64_t lo=z.bits[0][id],mi=z.bits[1][id],hi=z.bits[2][id];
            for(int j=0;j<64;j++) {
                unsigned code=((lo>>j)&1)|(((mi>>j)&1)<<1)|(((hi>>j)&1)<<2);
                BF value;
                if(code) {
                    if(high>=z.global[2*tile+2]) return false;
                    unsigned sign=z.sign[high++];
                    value=BF(((sign&128)<<8)|((z.start+code)<<7)|(sign&127));
                } else {
                    if(raw>=z.global[2*tile+3]) return false;
                    value=z.full[raw++];
                }
                if(value!=w[(r+j/8)*z.d+c+j%8]) return false;
            }
        }
        if(((high+15)&~15)!=z.global[2*tile+2] || ((raw+7)&~7)!=z.global[2*tile+3]) return false;
    }
    return true;
}
}

extern "C" int zip_measure(BF* w,int n,int d,uint64_t* result) {
    Zipped z{};
    int rc=zip_pack(w,n,d,&z);
    if(!rc) {
        if(!verify(z,w)) rc=-4;
        const int tiles=n*d/4096;
        // Two payloads, three bitmaps, strip offsets, global offsets including
        // the end marker and two lookahead tiles, plus three launch integers.
        result[0]=uint64_t(z.global[2*tiles])+2ull*z.global[2*tiles+1]+
                  3ull*n*d/8+32ull*tiles+8ull*(tiles+3)+12;
        result[1]=z.max_sign;
        result[2]=z.max_full;
        result[3]=z.start;
    }
    zip_free(&z);
    return rc;
}
