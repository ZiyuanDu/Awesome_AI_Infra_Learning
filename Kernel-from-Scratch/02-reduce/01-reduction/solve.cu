#include <algorithm>
#include "../reduce.cuh"

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 512;

__global__ void reduce_sum(const float* input, float* output, int N) {
    float sum = 0.0f;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        sum += input[i];
    }

    const float total = block_sum(sum);
    if (threadIdx.x == 0) atomicAdd(output, total);
}

void solve(const float* input, float* output, int N) {
    const int blocks = std::min((N + THREADS - 1) / THREADS, MAX_BLOCKS);
    cudaMemsetAsync(output, 0, sizeof(float));
    reduce_sum<<<blocks, THREADS>>>(input, output, N);
}
