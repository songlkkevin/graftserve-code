// Single pass over four U8S variants and one Direct12 base. A request
// for the base itself optionally occupies the first activation slot.
#include "problem.cuh"
namespace gs {
#include "operand.cuh"
#include "stripe.cuh"

namespace joint {
#include "joint_codec.cuh"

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

struct Packet {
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

    template<int G, int H, int Pitch=0, int Order=0>
    __device__ __forceinline__ void consume(const Problem& p, const B* pool,
                                            int pair, int lane, Acc (&acc)[G], const U* stash=nullptr) {
        constexpr int first = G-4;
        uint4 x[G];
        #pragma unroll
        for (int g=0; g<G; ++g) {
            if constexpr (Pitch) {
                // Each group of eight lanes supplies the addresses of one
                // 8x8 matrix. Repeat the short token dimension inside MMA.
                auto a = stash+(g*H+lane%H)*Pitch+pair*16+lane/8*4;
                U addr = __cvta_generic_to_shared(a);
                uint4 u;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                             : "=r"(u.x),"=r"(u.y) : "r"(addr));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                             : "=r"(u.z),"=r"(u.w) : "r"(addr+32));
                x[g] = u;
            } else if constexpr (Order!=2) {
                x[g] = p.packed_x[(pair*G+g)*4*H + lane%(4*H)];
            }
        }
        if constexpr (Order==1) {
            // On D=12288 the five-way reduction benefits from finishing
            // both halves of a model before advancing to the next one.
            Fragment a = base(pool,low[0],high[0]);
            Fragment b = base(pool,low[1],high[1]);
            #pragma unroll
            for (int g=0; g<G; ++g) {
                Fragment f=a, t=b;
                if (g>=first) {
                    f = variant(pool,tag[0][g-first],a);
                    t = variant(pool,tag[1][g-first],b);
                }
                acc[g].mma(f,x[g].x,x[g].y);
                acc[g].mma(t,x[g].z,x[g].w);
            }
        } else {
            #pragma unroll
            for (int j=0; j<2; ++j) {
                Fragment a = base(pool,low[j],high[j]);
                #pragma unroll
                for (int g=0; g<G; ++g) {
                    if (Order==2 && j==0) {
                        // Retain the short D=14336 activation tile in L1.
                        auto src = p.packed_x+(pair*G+g)*4*H+lane%(4*H);
                        uint4 v;
                        asm volatile("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];"
                                     : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(src));
                        x[g]=v;
                    }
                    Fragment f = a;
                    if (g>=first) f = variant(pool,tag[j][g-first],a);
                    acc[g].mma(f, j?x[g].z:x[g].x, j?x[g].w:x[g].y);
                }
            }
        }
    }
};

// Export with the exact same tile loader and reconstruction as project().
__global__ void restore(Problem p) {
    int pair = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    int row = pair/(p.d/32)*16, col = pair%(p.d/32)*32;
    const B* pool = p.root+16*lane;
    Packet t;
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

// A narrow projection has too few independent stripes for the Gate/Up
// grid. Each warp reduces a disjoint interval of D. The last interval may
// be shorter. Every warp reaches store() and participates in its barrier.
template<int G, int H, int S, int Reg, int Width>
__global__ __maxnreg__(Reg) void split_project(Problem p) {
    int lane = threadIdx.x%32, stripe = blockIdx.x;
    constexpr int count = Width/32, step = (count+S-1)/S;
    constexpr int order = (G==5 && H<=4) ? (Width==12288?1:Width==14336?2:0) : 0;
    static_assert((S-1)*step<count);
    int start = threadIdx.x/32*step, first = stripe*count+start;
    // Only the final warp has a potentially short reduction interval.
    // With five short inputs, min() keeps the 12.8 compiler from spilling
    // a block of activation registers. Both forms describe the same tail.
    int len = (G==5 && H<8) ? min(step, count-start)
                           : (threadIdx.x/32==S-1 ? count-(S-1)*step : step);
    const B* pool = p.root+16*lane;
    Acc acc[G] = {};
    Packet cur;
    cur.issue(p.root,first,lane);
    #pragma unroll 1
    for (int t=1; t<len; ++t) {
        Packet next;
        next.issue(p.root,first+t,lane);
        cur.consume<G,H,0,order>(p,pool,start+t-1,lane,acc);
        cur = next;
    }
    cur.consume<G,H,0,order>(p,pool,start+len-1,lane,acc);
    store<G,(G==5 && Width!=D ? H : H==1 ? 1 : 8),S,0>(p,stripe,acc);
}

template<int G, int H, int S, int Reg, int Width>
int split(Problem p, cudaStream_t stream) {
    constexpr int shared = S*G*(G==5 && Width!=D ? H : H==1 ? 1 : 8)*16*sizeof(float);
    split_project<G,H,S,Reg,Width><<<p.n/16,S*32,shared,stream>>>(p);
    return cudaGetLastError();
}

// Keep Width constant in the inner loop. The general runtime division
// costs extra registers and spills in the H20 O and Down kernels.
template<int H, int Width>
int narrow(Problem p, int parts, cudaStream_t stream) {
    if (p.k==4 && parts==6) return split<4,H,6,80,Width>(p,stream);
    if constexpr (Width==14336 && H<=4) {
        if (p.k==5 && parts==4) return split<5,H,4,128,Width>(p,stream);
    } else if (p.k==5 && parts==5) return split<5,H,5,96,Width>(p,stream);
    return -3;
}

// In the five-model O projection, up to four rows fit entirely in
// shared memory. Each of the four stripes has its own five-warp sum.
template<int H>
__global__ __maxnreg__(96) void compact_project(Problem p) {
    constexpr int G=5, S=5, groups=4, pitch=D/2+4, step=(pairs+S-1)/S;
    int rank=threadIdx.x/32%S, lane=threadIdx.x%32;
    int stripe=blockIdx.x*groups+threadIdx.x/(32*S);
    extern __shared__ float reduction[];
    U* stash=reinterpret_cast<U*>(reduction);
    #pragma unroll
    for (int g=0; g<G; ++g) {
        const auto& item=p.models[g];
        #pragma unroll
        for (int i=threadIdx.x; i<H*(D/8); i+=groups*S*32) {
            int row=i/(D/8), col=i%(D/8);
            auto src=reinterpret_cast<const uint4*>(item.x)+(row<item.rows?row:0)*(D/8)+col;
            U addr=__cvta_generic_to_shared(stash+(g*H+row)*pitch+4*col);
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(addr), "l"(src) : "memory");
        }
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const B* pool=p.root+16*lane;
    int start=rank*step, first=stripe*pairs+start, len=min(step,pairs-start);
    Acc acc[G] = {};
    Packet cur;
    cur.issue(p.root,first,lane);
    #pragma unroll 1
    for (int t=1; t<len; ++t) {
        Packet next;
        next.issue(p.root,first+t,lane);
        cur.consume<G,H,pitch>(p,pool,start+t-1,lane,acc,stash);
        cur = next;
    }
    cur.consume<G,H,pitch>(p,pool,start+len-1,lane,acc,stash);
    // No warp may overwrite the activation buffer while peers read it.
    __syncthreads();
    store<G,H,S,0,groups>(p,stripe,acc);
}

// Each block shares X across 20 or 23 independently decoded output stripes.
// Use two phases for H=8 to fit in a single H20 SM. The four-word skew
// gives the eight token rows distinct banks in ldmatrix.
template<int G, int H, int Stripes, int Reg>
__global__ __maxnreg__(Reg) void project(Problem p) {
    constexpr int phases = H==8 ? 2 : 1;
    constexpr int len = pairs/phases, vectors = D/(8*phases);
    constexpr int pitch = D/(2*phases)+4;
    extern __shared__ uint4 activations[];
    U* stash = reinterpret_cast<U*>(activations);
    int lane = threadIdx.x%32, stripe = blockIdx.x*Stripes+threadIdx.x/32;
    constexpr bool lead = H==8 || Stripes==23;
    bool active = stripe<p.n/16;
    const B* pool = p.root+16*lane;
    Acc acc[G] = {};
    #pragma unroll
    for (int phase=0; phase<phases; ++phase) {
        int first = stripe*pairs+phase*len;
        Packet cur;
        if (lead && active) cur.issue(p.root,first,lane);
        if (phase) __syncthreads();
        #pragma unroll
        for (int g=0; g<G; ++g) {
            const Item& item = p.models[g];
            #pragma unroll
            for (int i=threadIdx.x; i<H*vectors; i+=Stripes*32) {
                int row = i/vectors, col = i%vectors;
                auto src = reinterpret_cast<const uint4*>(item.x)+(row<item.rows?row:0)*(D/8)
                           +phase*vectors+col;
                U dst = __cvta_generic_to_shared(stash+(g*H+row)*pitch+4*col);
                asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // All warps copy X and reach the barriers, including the partial CTA.
        if (active) {
            if (!lead) cur.issue(p.root,first,lane);
            #pragma unroll 1
            for (int t=1; t<len; ++t) {
                Packet next;
                next.issue(p.root,first+t,lane);
                cur.consume<G,H,pitch>(p,pool,t-1,lane,acc,stash);
                cur = next;
            }
            cur.consume<G,H,pitch>(p,pool,len-1,lane,acc,stash);
        }
    }
    if (!active) return;
    // No reduction is needed. In MMA order each lane owns two columns
    // of the output and a pair of token rows (one row for H=1).
    if (H==1 && lane%4!=0) return;
    #pragma unroll
    for (int g=0; g<G; ++g) {
        const Item& item = p.models[g];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int token = (lane%4)*2+j%2;
            if ((H==1 && j%2) || (H>1 && token>=item.rows)) continue;
            put(item.y, token*p.n + stripe*16 + lane/4 + j/2*8, acc[g].v[j]);
        }
    }
}

template<int G, int H, int Stripes, int Reg>
int wide(Problem p, cudaStream_t stream) {
    constexpr int shared = G*H*(2*D/(H==8?2:1)+16);
    if constexpr (shared > 48*1024) {
        // Single active H20. Warm up once outside CUDA Graph capture.
        static const auto status = cudaFuncSetAttribute(project<G,H,Stripes,Reg>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
        if (status!=cudaSuccess) return status;
    }
    int blocks = (p.n/16+Stripes-1)/Stripes;
    project<G,H,Stripes,Reg><<<blocks,Stripes*32,shared,stream>>>(p);
    return cudaGetLastError();
}

template<int H>
int launch(Problem p, int parts, cudaStream_t stream) {
    if (parts==1 && p.d==D) {
        if (p.tile_n==23*16) {
            if (p.k==4) return wide<4,H,23,80>(p,stream);
            return wide<5,H,23,80>(p,stream);
        }
        if (p.tile_n==20*16) {
            if (p.k==4) return wide<4,H,20,96>(p,stream);
            return wide<5,H,20,96>(p,stream);
        }
    }
    if constexpr (H<=4) {
        if (p.n==4096 && p.d==D && p.k==5 && p.tile_n==64 && parts==5) {
            constexpr int shared=5*H*(2*D+16);
            if constexpr (shared>48*1024) {
                static const auto status=cudaFuncSetAttribute(compact_project<H>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
                if (status!=cudaSuccess) return status;
            }
            compact_project<H><<<64,640,shared,stream>>>(p);
            return cudaGetLastError();
        }
    }
    if (p.tile_n!=16 || !p.packed_x) return -3;
    inputs<H><<<dim3(p.d/128,p.k),128,0,stream>>>(p);
    if (auto e=cudaGetLastError()) return e;
    if (p.n==6144 && parts==4) {
        if (p.k==4) return split<4,H,4,96,D>(p,stream);
        return split<5,H,4,96,D>(p,stream);
    }
    if (p.d==4096) return narrow<H,4096>(p,parts,stream);
    if (p.d==12288) return narrow<H,12288>(p,parts,stream);
    if (p.d==14336) return narrow<H,14336>(p,parts,stream);
    return -3;
}

bool valid(const Problem* p) {
    return p && p->root && p->n>0 && p->n%16==0 &&
           (p->d==D || (p->n==4096 && (p->d==12288 || p->d==14336))) &&
           int64_t(p->n)*p->d*11/2 < (int64_t(1)<<31);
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

extern "C" int gs_joint(const Problem* p, int parts, cudaStream_t stream) {
    if (!valid(p) || (p->k!=4 && p->k!=5)) return -1;
    int rows = 1;
    for (int i=0; i<p->k; ++i) {
        const Item& item = p->models[i];
        if (!item.x || !item.y || (p->tile_n!=16 && (uintptr_t(item.x)&15)) || item.rows<1 || item.rows>8) return -2;
        if (item.rows>rows) rows = item.rows;
    }
    if (rows==1) return launch<1>(*p,parts,stream);
    if (rows==2) return launch<2>(*p,parts,stream);
    if (rows<=4) return launch<4>(*p,parts,stream);
    return launch<8>(*p,parts,stream);
}
} // namespace joint
} // namespace gs
