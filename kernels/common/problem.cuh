#pragma once
#include "stream.cuh"

namespace gs {
constexpr int MAX_MODELS=8;
constexpr int WARPS=4;
struct Item {
    const B *delta;
    const W *x;
    W *y;
    int rows,offset;
};
struct Problem {
    const B* root;
    float* partial;
    uint4* packed_x;
    int n,d,k,rows,order,tile_n;
    Item models[MAX_MODELS];
};
// Bit 0 places CTAs using the same root tile next to each other. Bit 1
// walks output rows before changing the K partition, to reuse the same X.
inline dim3 tile_grid(Problem p,int g,int x) {
    return p.order&1 ? dim3(p.k/g,x) : dim3(x,p.k/g);
}
__device__ __forceinline__ int tile_id(const Problem &p) {
    return p.order&1 ? blockIdx.y : blockIdx.x;
}
__device__ __forceinline__ int group_id(const Problem &p) {
    return p.order&1 ? blockIdx.x : blockIdx.y;
}

} // namespace gs
