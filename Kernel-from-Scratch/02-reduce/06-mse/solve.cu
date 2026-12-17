#include <algorithm>
#include "../reduce.cuh"

constexpr int BLOCK_THREADS = 256;
constexpr int MAX_BLOCKS = 512;

__global__ void mean_squared_error(const float* predictions, const float* targets,
                                   float* mse, int count) {
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    float thread_sum = 0.0f;
    for (int i = first; i < count; i += stride) {
        const float error = predictions[i] - targets[i];
        thread_sum = fmaf(error, error, thread_sum);
    }

    const float block_sum_sq = block_sum(thread_sum);
    if (threadIdx.x == 0) {
        // 各块处理的元素数可能不同。每块都除以总元素数。
        const float contribution = block_sum_sq / count;
        if (gridDim.x == 1) *mse = contribution;
        else atomicAdd(mse, contribution);
    }
}

void solve(const float* predictions, const float* targets, float* mse, int N) {
    const int blocks = std::min(CEIL(N, BLOCK_THREADS), MAX_BLOCKS);
    if (blocks > 1) cudaMemsetAsync(mse, 0, sizeof(float));
    mean_squared_error<<<blocks, BLOCK_THREADS>>>(predictions, targets, mse, N);
}
