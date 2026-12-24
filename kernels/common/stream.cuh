#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Only trusted, offline-verified streams are passed to the device.
namespace gs {
using U = uint32_t;
using B = uint8_t;
using W = uint16_t;

struct Fragment {
    U p[4];
    __device__ __forceinline__ static Fragment load(const void* addr) {
        uint4 a=*static_cast<const uint4*>(addr);
        return {{a.x,a.y,a.z,a.w}};
    }
};
} // namespace gs
