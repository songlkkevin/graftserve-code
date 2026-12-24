#pragma once
#include "common/problem.cuh"
#include "direct12.cuh"
#include "u8s.cuh"

namespace gs::joint {
constexpr int D = 4096;
constexpr int pairs = D / 32;
constexpr int bytes = 2816;  // 512 low + 256 high + 4 * 512 tags

inline bool valid(const Problem* p) {
    return p && p->root && p->n>0 && p->n%16==0 &&
           (p->d==D || (p->n==4096 && (p->d==12288 || p->d==14336))) &&
           int64_t(p->n)*p->d*11/2 < (int64_t(1)<<31);
}

// The offline export and fixed four-variant projection share one tile loader.
struct WeightPacket {
    uint2 low[2], tag[2][4];
    U high[2];

    __device__ __forceinline__ void issue(const B* blob, int pair, int lane) {
        auto r = blob + pair*bytes;
        uint4 l = __ldcs(reinterpret_cast<const uint4*>(r)+lane);
        uint2 h = __ldcs(reinterpret_cast<const uint2*>(r+512)+lane);
        low[0] = make_uint2(l.x,l.y);
        low[1] = make_uint2(l.z,l.w);
        high[0] = h.x;
        high[1] = h.y;
        #pragma unroll
        for (int g=0; g<4; ++g) {
            uint4 u = __ldcs(reinterpret_cast<const uint4*>(r+768+512*g)+lane);
            tag[0][g] = make_uint2(u.x,u.y);
            tag[1][g] = make_uint2(u.z,u.w);
        }
    }
};
} // namespace gs::joint
