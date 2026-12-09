#include "../reduce.cuh"

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 512;

__global__ void reduce_sum(const float* in, float* out, int N) {
    float sum = 0.0f;
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = gridDim.x * blockDim.x;

    for (size_t i = idx; i < (size_t)N; i += stride) {
        sum += in[i];
    }
    const float total = block_sum(sum);
    if (threadIdx.x == 0) atomicAdd(out, total);
}


void solve(const float * in, float* out, int N) {
    const int blocks = std::min(CEIL(N, THREADS), MAX_BLOCKS);

    // 全零初始化
    cudaMemsetAsync(out, 0, sizeof(float));

    reduce_sum<<<blocks, THREADS>>>(in, out, N);
}