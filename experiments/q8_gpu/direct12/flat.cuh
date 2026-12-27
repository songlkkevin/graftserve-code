// The table is replicated once per warp to put both common and private
// entries under a single power-of-two index. No root-dependent bank select.
template <int S, int L, int R> struct FlatPacket : qscale::CPacket<S, L, Direct12> {
    using P = qscale::CPacket<S, L, Direct12>;
    using Data = StreamsC;
    static_assert(R == 32 || (R == 64 && S == 256));
    static constexpr int entries = 2 * S, bits = (S == 128 ? 8 : 9), ns = 2 * S - R, K = ns - L;
    U tail;
    static constexpr int table_words(int warps) { return entries * (warps + 1); }
    __device__ __forceinline__ static U *stage(Data s, int lane, U *block) {
        block += ((-__cvta_generic_to_shared(block)) & (entries * 4 - 1)) / 4;
        auto tab = block + (threadIdx.x / 32) * entries;
#pragma unroll
        for (int k = 0; k < K / 4; k += 32) {
            if (lane + k >= K / 4)
                continue;
            U addr = __cvta_generic_to_shared(reinterpret_cast<uint4 *>(tab) + lane + k);
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(addr),
                         "l"(s.lut + lane + k)
                         : "memory");
        }
        return tab;
    }
    __device__ __forceinline__ void issue(const Problem &p, Data s, int i, int lane, U hd) {
        this->load_root(p, i, lane);
        auto id = s.ids + i * 64 + lane;
        this->code = make_uint2(__ldcs(id), __ldcs(id + 32));
        if constexpr (S == 256)
            this->extra = __ldcs(s.high + i * 32 + lane);
        U f;
        asm("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;" : "=r"(f) : "r"(hd), "r"(i));
        auto end = s.stream + f;
        auto a = end + lane;
        this->lo = __ldg(a - 32);
        if constexpr (L == 128)
            this->hi = __ldg(a - 64);
        else if constexpr (L == 96)
            this->hi = __ldg(reinterpret_cast<const unsigned short *>(end) - 96 + lane);
        this->literal = __ldg(a);
        if constexpr (R == 64)
            tail = __ldg(a + 32);
    }
    __device__ __forceinline__ void populate(U *dst, int lane) const {
        __syncwarp();
        if constexpr (L == 128)
            reinterpret_cast<uint2 *>(dst + ns - 128)[lane] = P::unpack2(this->hi);
        if constexpr (L == 96)
            dst[ns - 96 + lane] = P::expand(this->hi, 0x4140);
        reinterpret_cast<uint2 *>(dst + ns - 64)[lane] = P::unpack2(this->lo);
        dst[ns + lane] = this->literal;
        if constexpr (R == 64)
            dst[ns + 32 + lane] = tail;
        __syncwarp();
    }
    __device__ __forceinline__ static U lookup(U addr, U value) {
        U result;
        asm volatile("{.reg .u32 x; lop3.b32 x,%1,%2,%3,0xea; ld.shared.u32 %0,[x];}"
                     : "=r"(result)
                     : "r"(value), "n"(4 * (entries - 1)), "r"(addr)
                     : "memory");
        return result;
    }
    template <int J>
    __device__ __forceinline__ Fragment apply(const U *tab, const B *, Fragment f) const {
        U addr = __cvta_generic_to_shared(tab);
        U v = J ? this->code.y : this->code.x;
        f.p[0] += lookup(addr, v);
        f.p[1] += lookup(addr, v >> bits);
        f.p[2] += lookup(addr, v >> (2 * bits));
        if constexpr (S == 128)
            f.p[3] += lookup(addr, __funnelshift_r(v, v, 24));
        else {
            U top = this->extra >> (J * 4);
            U low = __funnelshift_r(v, v, 2);
            f.p[3] += lookup(addr, __funnelshift_r(low, top, 3 * bits - 2));
        }
        return f;
    }
};
