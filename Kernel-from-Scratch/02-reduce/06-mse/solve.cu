#include <algorithm>
#include "../reduce.cuh"

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 512;

__global__ void mean_squared_error(const float* predictions, const float* targets, float* mse, int N) {
    const int stride = gridDim.x * blockDim.x;
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        const float diff = predictions[i] - targets[i];
        sum = fmaf(diff, diff, sum);
    }
    const float total = block_sum(sum);
    if (threadIdx.x == 0) {
        const float mean = total / N;
        if (gridDim.x == 1) *mse = mean;
        else atomicAdd(mse, mean);
    }
}

void solve(const float* predictions, const float* targets, float* mse, int N) {
    const int blocks = std::min(1 + (N - 1) / THREADS, MAX_BLOCKS);
    if (blocks > 1) cudaMemsetAsync(mse, 0, sizeof(float));
    mean_squared_error<<<blocks, THREADS>>>(predictions, targets, mse, N);
}
