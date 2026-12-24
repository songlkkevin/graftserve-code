// Offline interleaving and diagnostic export of the five-model bank.
#include "layout.cuh"
#include "common/operand.cuh"

namespace gs::joint {
// Offline only. Literal payloads follow all main tiles, in their original
// order. Indices count aligned elements from blob + 16*lane, so each warp
// can use the same register pair for every conditional load, across models.
__global__ void interleave(Problem src, B* blob) {
    int pair = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    int size = src.n*src.d;
    B* dst = blob + pair*bytes;
    uint2 low[2], high;
    #pragma unroll
    for (int j=0; j<2; ++j) {
        int i = pair*64 + j*32 + lane;
        low[j] = reinterpret_cast<const uint2*>(src.root)[i];
        if (!low[j].x) low[j].y += size/4 - lane;
    }
    auto h = reinterpret_cast<const U*>(src.root+size) + pair*64 + lane;
    high = make_uint2(h[0], h[32]);
    reinterpret_cast<uint4*>(dst)[lane] = make_uint4(low[0].x,low[0].y,low[1].x,low[1].y);
    reinterpret_cast<uint2*>(dst+512)[lane] = high;
    #pragma unroll
    for (int g=0; g<4; ++g) {
        const Item& item = src.models[g];
        auto data = reinterpret_cast<const uint2*>(item.delta) + pair*64 + lane;
        U shift = item.offset - 2*lane;
        uint2 tags[2];
        #pragma unroll
        for (int j=0; j<2; ++j) {
            uint2 t = data[j*32];
            if (t.x < escape) t.x += shift;
            if (t.y < escape) t.y += shift;
            tags[j] = t;
        }
        reinterpret_cast<uint4*>(dst+768+g*512)[lane] =
            make_uint4(tags[0].x,tags[0].y,tags[1].x,tags[1].y);
    }
}

// Export with the exact same tile loader and reconstruction as project().
__global__ void restore(Problem p) {
    int pair = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    int row = pair/(p.d/32)*16, col = pair%(p.d/32)*32;
    const B* pool = p.root+16*lane;
    WeightPacket t;
    t.issue(p.root,pair,lane);
    #pragma unroll
    for (int j=0; j<2; ++j) {
        Fragment a = base(pool,t.low[j],t.high[j]);
        #pragma unroll
        for (int g=0; g<5; ++g) {
            Fragment f = a;
            if (g) f = variant(pool,t.tag[j][g-1],a);
            auto y = reinterpret_cast<U*>(p.models[g].y);
            #pragma unroll
            for (int w=0; w<4; ++w)
                y[pair_index(row,col+j*16,p.d,lane,w)/2] = f.p[w];
        }
    }
}

extern "C" int gs_interleave(const Problem* src, B* dst, cudaStream_t stream) {
    if (!valid(src) || !dst || src->k!=4) return -1;
    for (int i=0; i<4; ++i) if (!src->models[i].delta) return -2;
    interleave<<<src->n/16*(src->d/128),128,0,stream>>>(*src,dst);
    return cudaGetLastError();
}

extern "C" int gs_joint_restore(const Problem* p, cudaStream_t stream) {
    if (!valid(p) || p->k!=5) return -1;
    for (int i=0; i<5; ++i) if (!p->models[i].y) return -2;
    restore<<<p->n/16*(p->d/128),128,0,stream>>>(*p);
    return cudaGetLastError();
}
} // namespace gs::joint
