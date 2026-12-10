#pragma once 
#include <cuda_runtime.h>
#include <math_constants.h>

#define CEIL(X, Y) (((X) + (Y) - 1) / (Y))

constexpr int WARP_SIZE = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

template<typename Combine>
__device__ __forceinline__ float warp_reduce(float value, Combine combine) {
    // shfl
    #pragma unroll 
    for(int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(FULL_MASK, value, offset);
        value = combine(value, other);
    }
    return value;
}


__device__ __forceinline__ float warp_sum(float value) {
    return warp_reduce(
        value,
        [](float a, float b) {return a + b; }
    );
}

__device__ __forceinline__ float warp_max(float value) {
    return warp_reduce(
        value,
        [](float a, float b) { return fmaxf(a, b); }
    );
}


template<typename Combine>
__device__ __forceinline__ float block_reduce(float value, float identity, Combine combine) {
    // 1. warp 内部规约
    value = warp_reduce(value, combine);
    if (blockDim.x == WARP_SIZE) return value;

    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    __shared__ float warp_totals[WARP_SIZE];
    __shared__ float block_totals;

    if (lane == 0) {
        warp_totals[warp] = value;
    }
    __syncthreads();

    // 2. Warp 间的规约
    if (warp == 0) {
        const float partial = (lane < num_warps) ? warp_totals[lane]: identity;
        const float total = warp_reduce(partial, combine);
        if (lane == 0) block_totals = total;
    }

    __syncthreads();
    // 3. 广播到所有的线程中
    return block_totals;
}

__device__ __forceinline__ float block_sum(float value) {
    return block_reduce(
        value, 0.0f, [](float a, float b){ return a + b; }
    );
}

__device__ __forceinline__ float block_max(float value) {
    return block_reduce(
        value, -CUDART_INF_F, [](float a, float b) {return fmaxf(a, b); }
    );
}