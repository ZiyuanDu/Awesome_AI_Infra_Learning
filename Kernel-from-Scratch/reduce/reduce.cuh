#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>


namespace reduce_detail {

struct Sum {
    __device__ float operator()(float a, float b) const { return a + b; }
};

struct Max {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template <typename Combine>
__device__ __forceinline__ float warp_reduce(float value, Combine combine) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = combine(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

template <typename Combine>
__device__ __forceinline__ float block_reduce(float value, float identity, Combine combine) {
    value = warp_reduce(value, combine);
    if (blockDim.x == 32) return value;

    __shared__ float warp_totals[32];
    __shared__ float block_total;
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

}  // namespace reduce_detail

// Every thread receives the FP32 block result.
__device__ __forceinline__ float block_sum(float value) {
    return reduce_detail::block_reduce(value, 0.0f, reduce_detail::Sum{});
}

__device__ __forceinline__ float block_max(float value) {
    return reduce_detail::block_reduce(value, -CUDART_INF_F, reduce_detail::Max{});
}
