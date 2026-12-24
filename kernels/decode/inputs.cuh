#pragma once
#include "common/problem.cuh"

namespace gs::joint {
// Only store the distinct activation lanes. Missing rows are never read.
template<int H>
__global__ void inputs(Problem p) {
    int pair = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    const Item& item = p.models[blockIdx.y];
    if (lane>=4*H) return;
    int row = lane/4<item.rows ? lane/4 : 0;
    auto x = reinterpret_cast<const U*>(item.x) + row*(p.d/2) + pair*16 + lane%4;
    p.packed_x[(pair*p.k+blockIdx.y)*4*H+lane] = make_uint4(x[0],x[4],x[8],x[12]);
}
} // namespace gs::joint
