// Selective Decode for a single resident Direct12 + four U8S buffer.
#include "problem.cuh"

namespace gs {
#include "operand.cuh"
#include "stripe.cuh"

namespace joint {
#include "joint_codec.cuh"

namespace subset {
// This query and the actual launch share a dispatch table. The caller uses
// it for activation allocation, alignment and same-order dense validation.
struct Plan {
    int parts, stripes, pack, alignment, prefetch;
};

enum Input { Shared, Packed, Direct };

// A single-row request can use one copy of X while other models have
// up to eight rows. Each MMA still covers eight token lanes.
template<int K, int RootH, int DeltaH>
struct XTile {
    static constexpr int rows = RootH + (K-1)*DeltaH;
    __device__ static constexpr int height(int g) { return g ? DeltaH : RootH; }
    __device__ static constexpr int offset(int g) { return g ? RootH+(g-1)*DeltaH : 0; }
};

// Wide, eight-row requests can exceed one SM's activation capacity.
// The 23-warp case benefits from four shorter copy loops on H20.
template<int Rows, int Width, int Stripes, Input Mode>
constexpr int phases = Mode==Shared && Rows*(2*Width+16)>227*1024
                     ? (Stripes==23 ? 4 : 2) : 1;

template<int K>
struct Packet {
    // Keep the array bound valid for K=1. The variant loops then have zero
    // iterations and the compiler drops all tag loads and storage.
    uint4 low, tag[K > 1 ? K-1 : 1];
    uint2 high;

    __device__ __forceinline__ void issue(const Problem& p, int i, int lane) {
        int offset = i*bytes;
        auto root = p.root + offset;
        low = __ldcs(reinterpret_cast<const uint4*>(root) + lane);
        high = __ldcs(reinterpret_cast<const uint2*>(root+512) + lane);
        // The descriptors point to the selected slots in packet 0.
        // With all slots active the compiler can use constant offsets.
        #pragma unroll
        for (int g=1; g<K; ++g) {
            auto data = K==5 ? root + 768 + (g-1)*512 : p.models[g].delta + offset;
            tag[g-1] = __ldcs(reinterpret_cast<const uint4*>(data) + lane);
        }
    }

    template<class Tile, int Pitch, int Width>
    __device__ __forceinline__ void consume(const Problem& p, const B* pool, int pair, int lane,
                                            Acc (&acc)[K], const U* stash) {
        // On the longer Down dot products, finish a model's two 16-wide
        // MMAs before loading X for the next model. This bounds the live
        // X registers. Each half reuses its own base fragment.
        if constexpr (Pitch==0 && ((K==4 && Width>D) ||
                                  (K==3 && Width==12288 && Tile::rows==24))) {
            Fragment left = base(pool,make_uint2(low.x,low.y),high.x);
            Fragment right = base(pool,make_uint2(low.z,low.w),high.y);
            #pragma unroll
            for (int g=0; g<K; ++g) {
                auto src = p.packed_x + (pair*Tile::rows+Tile::offset(g))*4 + lane%(4*Tile::height(g));
                uint4 v;
                if constexpr (K==3) {
                    asm volatile("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];"
                        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(src));
                } else {
                    v = *src;
                }
                Fragment a = left, b = right;
                if (g) {
                    auto t = tag[g-1];
                    a = variant(pool,make_uint2(t.x,t.y),left);
                    b = variant(pool,make_uint2(t.z,t.w),right);
                }
                acc[g].mma(a,v.x,v.y);
                acc[g].mma(b,v.z,v.w);
            }
        } else {
            uint4 x[K];
            #pragma unroll
            for (int g=0; g<K; ++g) {
                if constexpr (Pitch>0) {
                    auto row = stash + (Tile::offset(g)+lane%Tile::height(g))*Pitch;
                    U addr = __cvta_generic_to_shared(row + pair*16 + lane/8*4);
                    uint4 v;
                    if constexpr (K>=3 && Pitch<=D/2+4) {
                        // Two register pairs give ptxas room to schedule around
                        // live delta fragments in the three- and four-way loops.
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                            : "=r"(v.x),"=r"(v.y) : "r"(addr));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                            : "=r"(v.z),"=r"(v.w) : "r"(addr+32));
                    } else {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr));
                    }
                    x[g] = v;
                } else if constexpr (Pitch==0) {
                    x[g] = p.packed_x[(pair*Tile::rows+Tile::offset(g))*4 + lane%(4*Tile::height(g))];
                } else {
                    static_assert(Tile::rows==K);
                    auto src = reinterpret_cast<const U*>(p.models[g].x) + pair*16 + lane%4;
                    x[g] = make_uint4(src[0],src[4],src[8],src[12]);
                }
            }
            #pragma unroll
            for (int j=0; j<2; ++j) {
                auto l = j ? make_uint2(low.z,low.w) : make_uint2(low.x,low.y);
                Fragment a = base(pool, l, j ? high.y : high.x);
                acc[0].mma(a, j ? x[0].z : x[0].x, j ? x[0].w : x[0].y);
                #pragma unroll
                for (int g=1; g<K; ++g) {
                    auto v = tag[g-1];
                    auto t = j ? make_uint2(v.z,v.w) : make_uint2(v.x,v.y);
                    Fragment f = variant(pool, t, a);
                    acc[g].mma(f, j ? x[g].z : x[g].x, j ? x[g].w : x[g].y);
                }
            }
        }
    }
};

// A warp owns 16 output features. With S>1, adjacent warps own different
// contiguous parts of the same dot product. Never split a 16x32 packet.
template<int K, int H, int Width, int S, int Stripes, int Depth, int Reg, Input Mode, class Tile>
__global__ __maxnreg__(Reg) void project(Problem p) {
    constexpr int stages = phases<Tile::rows,Width,Stripes,Mode>;
    static_assert(stages==1 || S==1);
    constexpr int count = Width/(32*stages), step = (count+S-1)/S;
    constexpr int warps = S*Stripes;
    constexpr int pitch = Mode==Shared ? Width/(2*stages)+4 : Mode==Direct ? -1 : 0;
    static_assert((S-1)*step<count && step%Depth==0 && count%Depth==0 && warps<=32);
    extern __shared__ float reduction[];
    auto stash = reinterpret_cast<U*>(reduction);
    int lane = threadIdx.x%32, rank = threadIdx.x/32%S;
    int stripe = blockIdx.x*Stripes + threadIdx.x/(32*S);
    int start = rank*step;
    // Preserve the runtime bound for partial intervals. On CUDA 12.8 it
    // also avoids register spills in the three-way packed Down pipeline.
    constexpr bool fixed = Mode==Packed && K==4 && count%S==0;
    int len = fixed ? step : min(step,count-start);
    // Only single-warp dot products allow a short final block. Its inactive
    // warps still participate in activation staging before leaving.
    bool active = S>1 || stripe<p.n/16;
    // Delay the first packet when it would spill during the X copy.
    constexpr bool lead = S!=1 || K==2 || (K==3 && (Stripes!=23 || H>1))
                             || (K==5 && Stripes==20);
    const B* pool = p.root+16*lane;
    Acc acc[K] = {};
    #pragma unroll 1
    for (int phase=0; phase<stages; ++phase) {
        int first = stripe*(Width/32) + phase*count + start;
        Packet<K> current[Depth];
        if (lead && active) {
            #pragma unroll
            for (int j=0; j<Depth; ++j) current[j].issue(p,first+j,lane);
        }
        if constexpr (Mode==Shared) {
            if (phase) __syncthreads();
            constexpr int vectors = Width/(8*stages);
            #pragma unroll
            for (int g=0; g<K; ++g) {
                const Item& model = p.models[g];
                #pragma unroll
                for (int off=0; off<H*vectors; off+=warps*32) {
                    int i = off+threadIdx.x;
                    if (i>=Tile::height(g)*vectors) continue;
                    int row = i/vectors, col = i%vectors;
                    auto x = reinterpret_cast<const uint4*>(model.x);
                    auto src = x + (row<model.rows ? row : 0)*(Width/8) + phase*vectors + col;
                    U dst = __cvta_generic_to_shared(stash + (Tile::offset(g)+row)*pitch + col*4);
                    asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(dst),"l"(src) : "memory");
                }
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        if (!active) continue;
        if constexpr (!lead) {
            #pragma unroll
            for (int j=0; j<Depth; ++j) current[j].issue(p,first+j,lane);
        }
        #pragma unroll 1
        for (int i=Depth; i<len; i+=Depth) {
            Packet<K> next[Depth];
            #pragma unroll
            for (int j=0; j<Depth; ++j) next[j].issue(p,first+i+j,lane);
            #pragma unroll
            for (int j=0; j<Depth; ++j) {
                current[j].template consume<Tile,pitch,Width>(p,pool,start+i+j-Depth,lane,acc,stash);
                current[j] = next[j];
            }
        }
        #pragma unroll
        for (int j=0; j<Depth; ++j)
            current[j].template consume<Tile,pitch,Width>(p,pool,start+len+j-Depth,lane,acc,stash);
    }
    if (!active) return;
    if constexpr (S>1) {
        // The activation buffer is now reusable for FP32 partial sums.
        if constexpr (Mode==Shared) __syncthreads();
        store<K,H,S,0,Stripes>(p,stripe,acc);
    } else {
        #pragma unroll
        for (int g=0; g<K; ++g) {
            const Item& model = p.models[g];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                int row = lane%4*2 + j%2;
                if (row<model.rows)
                    put(model.y,row*p.n + stripe*16 + lane/4 + j/2*8,acc[g].v[j]);
            }
        }
    }
}

template<int K, int H, int Width, int S, int Stripes, int Depth, int Reg, Input Mode, int RootH=H, int DeltaH=H>
int launch(const Problem& p, cudaStream_t stream, Plan* info) {
    using Tile = XTile<K,RootH,DeltaH>;
    static_assert((RootH==H || DeltaH==H) && RootH<=H && DeltaH<=H);
    constexpr int warps = S*Stripes;
    constexpr int sums = S>1 ? warps*K*H*16*4 : 0;
    constexpr int stages = phases<Tile::rows,Width,Stripes,Mode>;
    constexpr int activations = Mode==Shared ? Tile::rows*(2*Width/stages+16) : 0;
    constexpr int shared = activations>sums ? activations : sums;
    static_assert(shared<=227*1024);
    if (p.d!=Width || (S>1 && p.n/16%Stripes)) return -2;
    if (info) {
        *info = {S, Stripes, Mode==Packed, Mode==Shared ? 16 : 4, Depth};
        return 0;
    }
    if constexpr (shared>48*1024) {
        static const auto status = cudaFuncSetAttribute(project<K,H,Width,S,Stripes,Depth,Reg,Mode,Tile>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
        if (status!=cudaSuccess) return status;
    }
    if constexpr (Mode==Packed) {
        if (!p.packed_x) return -3;
        static_assert(RootH==H && DeltaH==H);
        inputs<H><<<dim3(Width/128,K),128,0,stream>>>(p);
        if (auto rc = cudaGetLastError()) return rc;
    }
    int blocks = (p.n/16+Stripes-1)/Stripes;
    project<K,H,Width,S,Stripes,Depth,Reg,Mode,Tile><<<blocks,warps*32,shared,stream>>>(p);
    return cudaGetLastError();
}

template<int K, int H, int Width>
int down(const Problem& p, cudaStream_t stream, Plan* info) {
    // For large batches pack X once for the grid. With just 256 stripes,
    // avoid register caps that would force a second wave of blocks.
    if constexpr (K==2) {
        if constexpr (H<=2 || (Width==12288 && H==4))
            return launch<K,H,Width,8,4,2,64,Shared>(p,stream,info);
        else if constexpr (Width==14336)
            return launch<K,H,Width,7,1,2,72,Packed>(p,stream,info);
        else
            return launch<K,H,Width,8,2,2,64,Packed>(p,stream,info);
    } else if constexpr (K==3) {
        if constexpr (H<=2 && Width==12288)
            return launch<K,H,Width,6,4,2,80,Shared>(p,stream,info);
        else if constexpr (H<=2)
            return launch<K,H,Width,7,4,1,72,Shared>(p,stream,info);
        else if constexpr (Width==12288)
            return launch<K,H,Width,6,2,2,80,Packed>(p,stream,info);
        else
            return launch<K,H,Width,6,1,1,80,Packed>(p,stream,info);
    } else {
        if constexpr (H==1 || (H==2 && Width==12288))
            return launch<K,H,Width,8,4,1,64,Shared>(p,stream,info);
        else if constexpr (Width==12288)
            return launch<K,H,Width,6,2,1,80,Packed>(p,stream,info);
        else
            return launch<K,H,Width,7,1,1,72,Packed>(p,stream,info);
    }
}

template<int K, int H>
int dispatch(const Problem& p, cudaStream_t stream, Plan* info) {
    if (p.d==12288) return down<K,H,12288>(p,stream,info);
    if (p.d==14336) return down<K,H,14336>(p,stream,info);
    if (p.n==4096) {
        if constexpr (K==2)
            return launch<K,H,D,8,(H==1 ? 2 : 4),2,64,Shared>(p,stream,info);
        else if constexpr (K==3 || H==1)
            return launch<K,H,D,8,4,1,64,Shared>(p,stream,info);
        else if constexpr (H<=4)
            return launch<K,H,D,5,4,1,96,Shared>(p,stream,info);
        else
            return launch<K,H,D,5,1,1,96,Packed>(p,stream,info);
    }
    if (p.n==6144) {
        constexpr int depth = K<=3 ? 2 : 1;
        return launch<K,H,D,4,1,depth,96,(H==1 ? Direct : Packed)>(p,stream,info);
    }
    // Gate/Up has enough output stripes to span 78 SMs without splitting D.
    if constexpr (K==2 && H==1) {
        return launch<K,H,D,8,1,2,64,Direct>(p,stream,info);
    } else {
        constexpr int depth = K<=3 ? 2 : 1;
        if (p.n==28672) return launch<K,H,D,1,23,depth,80,Shared>(p,stream,info);
        return launch<K,H,D,1,20,depth,96,Shared>(p,stream,info);
    }
}

// If the base has 5 to 8 rows and each variant only one, the smaller X
// tile fits in one phase and can remove the extra activation kernel on O.
// The opposite skew also benefits on small K.
constexpr int use_joint = -6;
template<int K>
int tall(const Problem& p, cudaStream_t stream, Plan* info) {
    bool one_each = true;
    for (int g=1; g<K; ++g) one_each &= p.models[g].rows==1;
    if (p.d==D && p.n==4096) {
        if (one_each)
            return launch<K,8,D,(K==5 ? 5 : 8),4,(K==2 ? 2 : 1),
                          (K==5 ? 96 : 64),Shared,8,1>(p,stream,info);
        if constexpr (K<=3) {
            if (p.models[0].rows==1)
                return launch<K,8,D,8,4,(K==2 ? 2 : 1),64,Shared,1,8>(p,stream,info);
        }
    }
    if constexpr (K>=4) {
        if (p.d==D && p.n!=6144 && p.n!=4096 && one_each) {
            if (p.n==28672) return launch<K,8,D,1,23,1,80,Shared,8,1>(p,stream,info);
            return launch<K,8,D,1,20,1,96,Shared,8,1>(p,stream,info);
        }
    }
    if constexpr (K==5) return use_joint;
    else return dispatch<K,8>(p,stream,info);
}

template<int K, int H>
int plan(const Problem& p, cudaStream_t stream, Plan* info) {
    if constexpr (K==1) {
        // Direct12 only. Keep the joint stride and literal addresses. Stage
        // X once per CTA and consume just the 768-byte base of each packet.
        if (p.d==12288) return launch<1,H,12288,8,4,4,64,Shared>(p,stream,info);
        if (p.d==14336) {
            if constexpr (H==8) return launch<1,H,14336,7,4,2,64,Shared>(p,stream,info);
            else return launch<1,H,14336,8,4,4,64,Shared>(p,stream,info);
        }
        if (p.n==4096) return launch<1,H,D,8,4,(H==1 ? 4 : 2),64,Shared>(p,stream,info);
        if (p.n==6144) return launch<1,H,D,4,2,4,80,Shared>(p,stream,info);
        // A single warp per output stripe permits partial final CTAs.
        return launch<1,H,D,1,24,4,80,Shared>(p,stream,info);
    } else if constexpr (H==8) {
        return tall<K>(p,stream,info);
    } else {
        return dispatch<K,H>(p,stream,info);
    }
}

template<int K>
int by_height(const Problem& p, int height, cudaStream_t stream, Plan* info) {
    switch (height) {
        case 1: return plan<K,1>(p,stream,info);
        case 2: return plan<K,2>(p,stream,info);
        case 4: return plan<K,4>(p,stream,info);
        case 8: return plan<K,8>(p,stream,info);
        default: return -4;
    }
}

extern "C" int gs_subset(const Problem* p, int height, cudaStream_t stream, Plan* info) {
    if (!p || p->n<=0 || p->n%16 || (p->d!=4096 && p->n!=4096)) return -1;
    if (p->k<1 || p->k>5 || (p->d!=D && p->d!=12288 && p->d!=14336)
            || int64_t(p->n)*p->d*11/2 >= (int64_t(1)<<31)) return -1;
    int rows = 0;
    for (int i=0; i<p->k; ++i) {
        const auto& item = p->models[i];
        if (item.rows<1 || item.rows>height) return -4;
        if (!info && (!p->root || !item.x || !item.y || (i && !item.delta))) return -1;
        if (item.rows>rows) rows = item.rows;
    }
    if (rows<=height/2) return -4;
    switch (p->k) {
        case 1: return by_height<1>(*p,height,stream,info);
        case 2: return by_height<2>(*p,height,stream,info);
        case 3: return by_height<3>(*p,height,stream,info);
        case 4: return by_height<4>(*p,height,stream,info);
        case 5: return height==8 ? tall<5>(*p,stream,info) : use_joint;
        default: return -5;
    }
}
} // namespace subset
} // namespace joint
} // namespace gs
