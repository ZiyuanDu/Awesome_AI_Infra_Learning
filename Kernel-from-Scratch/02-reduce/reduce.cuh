#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>

template <typename Combine>
__device__ __forceinline__ float warp_reduce(float value, Combine combine) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, value, offset);
        value = combine(value, other);
    }
    return value;
}

__device__ __forceinline__ float warp_sum(float value) {
    return warp_reduce(value, [](float a, float b) { return a + b; });
}

__device__ __forceinline__ float warp_max(float value) {
    return warp_reduce(value, [](float a, float b) { return fmaxf(a, b); });
}

// All threads in a 1D block with full warps call this and receive the result.
template <typename Combine>
__device__ __forceinline__ float block_reduce(float value, float identity, Combine combine) {
    value = warp_reduce(value, combine);
    if (blockDim.x == 32) return value;

    __shared__ float warp_totals[32];
    __shared__ float block_total;  // Separate storage allows consecutive reductions.
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0) warp_totals[warp] = value;
    __syncthreads();

    if (warp == 0) {
        const float partial = lane < blockDim.x / 32 ? warp_totals[lane] : identity;
        const float total = warp_reduce(partial, combine);
        if (lane == 0) block_total = total;
    }
    __syncthreads();
    return block_total;
}

__device__ __forceinline__ float block_sum(float value) {
    return block_reduce(value, 0.0f, [](float a, float b) { return a + b; });
}

__device__ __forceinline__ float block_max(float value) {
    return block_reduce(value, -CUDART_INF_F, [](float a, float b) { return fmaxf(a, b); });
}
