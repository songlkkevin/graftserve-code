// Included inside gs::joint::multi. Keep the base and each correction
// stream immutable when the set of active requests changes.
constexpr bool is_mapped(int code) {
    return code == 208 || code == 209 || code == 211 || code == 213 || code == 215;
}

__device__ __forceinline__ uint2 signed_pairs(U input) {
    uint2 out;
    // Sign-replicating PRMT selectors. The encoder includes the low
    // halfword borrow in the second signed byte of each pair.
    asm("prmt.b32 %0,%1,0,0x9180;" : "=r"(out.x) : "r"(input));
    asm("prmt.b32 %0,%1,0,0xb3a2;" : "=r"(out.y) : "r"(input));
    return out;
}

// In a mixed bank keep the fixed shared pages needed for the original C
// decoder. One shared common prefix per matrix, and reuse a single private
// page per warp. This also handles arbitrary legal root directory modes.
struct MixedDelta : Delta {
    U tail, extra32, extra64;
    __device__ __forceinline__ void issue(const Stream &s, int i, int lane, U directory) {
        if (s.limit < 208) {
            Delta::issue(s, i, lane, directory);
            return;
        }
        ids = __ldcs(reinterpret_cast<const uint2 *>(s.ids) + i * 32 + lane);
        extra = s.slots == 256 ? __ldcs(s.high + i * 32 + lane) : 0u;
        U offset;
        asm("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;" : "=r"(offset) : "r"(directory), "r"(i));
        offset &= 0x3fffffffu;
        auto src = s.stream + offset;
        lo = __ldg(src - 32 + lane);
        hi = s.limit >= 213   ? __ldg(src - 64 + lane)
             : s.limit == 211 ? __ldg(reinterpret_cast<const W *>(src) - 96 + lane)
                              : 0;
        if (s.limit >= 213)
            extra32 = __ldg(src + 32 + lane);
        if (s.limit == 215) {
            extra64 = __ldg(src + 64 + lane);
            tail = __ldg(reinterpret_cast<const W *>(src) - 160 + lane);
        }
        literal = __ldg(src + lane);
    }
    __device__ __forceinline__ void stage(int lane, U *priv, int code) const {
        __syncwarp();
        if (code == 211)
            priv[64 + lane] = signed_pairs(hi).x;
        if (code >= 213) {
            reinterpret_cast<uint2 *>(priv + 32)[lane] = signed_pairs(hi);
            priv[192 + lane] = extra32;
        }
        if (code == 215) {
            priv[lane] = signed_pairs(tail).x;
            priv[224 + lane] = extra64;
        }
        reinterpret_cast<uint2 *>(priv + 96)[lane] = signed_pairs(lo);
        priv[160 + lane] = literal;
        __syncwarp();
    }
    template <int J>
    __device__ __forceinline__ Fragment patch(Fragment f, const Stream &s, const U *tab,
                                              const U *priv) const {
        unsigned bits = s.slots == 256 ? 9 : 8;
        int raw = s.limit == 215 ? 96 : s.limit == 213 ? 64 : 32;
        int cap = s.limit == 215 ? 160 : s.limit == 213 ? 128 : s.limit == 211 ? 96 : 64;
        int split = 2 * s.slots - raw - cap;
        U id = J ? ids.y : ids.x;
        U lower = __funnelshift_r(id, id, 2), upper = extra >> (J * 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = __funnelshift_r(lower, upper, k * bits) & (2 * s.slots - 1);
            const auto entry = idx < split ? tab + idx : priv + (idx + 160 + raw - 2 * s.slots);
            f.p[k] += *entry;
        }
        return f;
    }
};
template <int V> __device__ __forceinline__ void stage_mixed(const View<V> &view, U *table) {
#pragma unroll
    for (int g = 0; g < V; g++) {
        const auto &s = view.stream[g];
        bool paired = s.limit >= 208;
        int count = paired ? (s.limit == 215   ? 64
                              : s.limit == 213 ? 80
                              : s.limit == 211 ? 96
                              : s.slots == 256 ? 104
                                               : 40)
                           : s.slots;
        int i = threadIdx.x;
        if (i < count) {
            int ix = paired || s.slots == 256 ? i : i + 32 * (1 + i / 32);
            U dst = __cvta_generic_to_shared(reinterpret_cast<uint4 *>(table) + 256 * g + ix);
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;" ::"r"(dst), "l"(s.lut + i)
                         : "memory");
        }
    }
}
