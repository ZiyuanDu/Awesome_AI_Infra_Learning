#include <algorithm>
#include <stdexcept>
#include "../../02-reduce/reduce.cuh"



constexpr int BLOCK_THREADS = 128;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
constexpr int WORKSPACE_ITEMS = 1 << 22;

// S = Q*K^T / sqrt(d)
__global__ void compute_scores(const float* Q, const float* K, float* scores,
                                int rows, int N, int d) 
{
    /*
     * Q -> [rows, d]
     * K -> [N, d]
     * S = Q * K^T = [rows, d] * [d, N] = [rows, N]
     */
    // 1. 确定当前Block中的Warp编号和线程编号
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    // 2. 领取全局任务编号并且祛除多余的warp
    const int pair = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (pair >= rows * N) return;

    // 3. 把一维变成q_row和k_row
    const size_t q_row = pair / N;
    const size_t k_row = pair % N;

    // 4. 找到这两个向量在内存的起始地址
    const float* q = Q + q_row * d;
    const float* k = K + k_row * d;

    float dot = 0.0f;
    for (int col = lane; col < d; col += WARP_SIZE) {
        dot = fmaf(q[col], k[col], dot);                // 乘加融合
    }
    dot = warp_sum(dot);

    if (lane == 0) {
        scores[pair] = dot * rsqrtf(static_cast<float>(d));
    }
}


// 计算 P = Softmax(S)
__global__ void normalize_scores(float* scores, int N) {
    float* row = scores + blockIdx.x * N;
    float maximum = -CUDART_INF_F;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        maximum = fmaxf(maximum, row[i]);
    }
    maximum = block_max(maximum);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        row[i] = __expf(row[i] - maximum);
        sum += row[i];
    }
    const float inv = 1.0f / block_sum(sum);

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        row[i] *= inv;
    }
}


// 计算O = PV

__global__ void apply_values(const float* P, const float* V, float* output, int N, int d) {
    const size_t row_idx = blockIdx.x;
    const size_t d_stride = d;

    const float* row = P + row_idx * N;
    float* out = output + row_idx * d_stride;

    // 外层是grid-loop，内层才是计算的循环
    for (int col = threadIdx.x; col < d; col += blockDim.x) {
        float value = 0.0f;
        for (int k = 0; k < N; k++) {
            value = fmaf(row[k], V[k*d_stride+col], value);
        }
        out[col] = value;
    }
}




void solve(const float* Q, const float* K, const float* V, float* output,
           int M, int N, int d) {
    if (M <= 0 || N <= 0 || d <= 0) return;

    // 1. 直接按完整的 M * N 申请 scores
    const size_t total_pairs = static_cast<size_t>(M) * N;
    float* scores = nullptr;
    const auto status = cudaMallocAsync(&scores, total_pairs * sizeof(float), 0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }

    // 2. 一次性按顺序跑完 3 个 kernel
    const unsigned int score_blocks =
        static_cast<unsigned int>((total_pairs + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    compute_scores<<<score_blocks, BLOCK_THREADS>>>(Q, K, scores, M, N, d);
    normalize_scores<<<M, BLOCK_THREADS>>>(scores, N);
    apply_values<<<M, BLOCK_THREADS>>>(scores, V, output, N, d);

    // 3. 释放 scores
    cudaFreeAsync(scores, 0);
}