#include <algorithm>
#include <stdexcept>
#include "../../02-reduce/reduce.cuh"

constexpr int BLOCK_THREADS = 128;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
constexpr int WORKSPACE_ITEMS = 1 << 22;  // 通常最多 16 MiB，至少容纳一行分数。

// 一个 warp 算一个 (query, key) 点积。
__global__ void compute_scores(const float* Q, const float* K, float* scores, int rows, int N, int d) {
    const size_t pair = static_cast<size_t>(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP_SIZE;
    if (pair >= static_cast<size_t>(rows) * N) return;
    const float* q = Q + (pair / N) * d;
    const float* k = K + (pair % N) * d;
    const int lane = threadIdx.x % WARP_SIZE;

    float dot = 0.0f;
    for (int col = lane; col < d; col += WARP_SIZE) {
        dot = fmaf(q[col], k[col], dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) scores[pair] = dot * rsqrtf(static_cast<float>(d));
}

// 一个 block 原地归一化一行。
__global__ void normalize_scores(float* scores, int N) {
    float* row = scores + static_cast<size_t>(blockIdx.x) * N;
    float maximum = -CUDART_INF_F;
    for (int i = threadIdx.x; i < N; i += blockDim.x) maximum = fmaxf(maximum, row[i]);
    maximum = block_max(maximum);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        row[i] = __expf(row[i] - maximum);
        sum += row[i];
    }
    const float inv = 1.0f / block_sum(sum);
    for (int i = threadIdx.x; i < N; i += blockDim.x) row[i] *= inv;
}

// 一个线程沿着所有 key 累加一列输出。
__global__ void apply_values(const float* weights, const float* V, float* output, int N, int d) {
    const int col = threadIdx.x;
    if (col >= d) return;
    const float* row = weights + static_cast<size_t>(blockIdx.x) * N;
    float value = 0.0f;
    for (int k = 0; k < N; ++k) {
        value = fmaf(row[k], V[static_cast<size_t>(k) * d + col], value);
    }
    output[static_cast<size_t>(blockIdx.x) * d + col] = value;
}

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    if (M <= 0 || N <= 0 || d <= 0) return;
    const int chunk_rows = std::min(M, std::max(1, WORKSPACE_ITEMS / N));
    float* scores;
    const auto status = cudaMallocAsync(&scores, static_cast<size_t>(chunk_rows) * N * sizeof(float), 0);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));

    for (int start = 0; start < M; start += chunk_rows) {
        const int rows = std::min(chunk_rows, M - start);
        const size_t offset = static_cast<size_t>(start) * d;
        const int blocks = CEIL(rows * N, WARPS_PER_BLOCK);
        compute_scores<<<blocks, BLOCK_THREADS>>>(Q + offset, K, scores, rows, N, d);
        normalize_scores<<<rows, BLOCK_THREADS>>>(scores, N);
        apply_values<<<rows, BLOCK_THREADS>>>(scores, V, output + offset, N, d);
    }
    cudaFreeAsync(scores, 0);
}
