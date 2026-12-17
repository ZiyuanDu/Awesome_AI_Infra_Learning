#include <algorithm>
#include "../reduce.cuh"

constexpr int BLOCK_THREADS = 128;
constexpr int MAX_CLASSES = 1000;
constexpr int ITEMS_PER_THREAD = CEIL(MAX_CLASSES, BLOCK_THREADS);
constexpr int MAX_BLOCKS = 512;

struct RowStats {
    float maximum;
    float exp_sum;
};

// 整个 block 协作，求一行的最大值和减去该最大值后的指数和。
__device__ __forceinline__ RowStats reduce_logits(const float* row_logits, int classes) {
    float values[ITEMS_PER_THREAD];
    float local_max = -CUDART_INF_F;
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int col = threadIdx.x + i * BLOCK_THREADS;
        values[i] = col < classes ? row_logits[col] : -CUDART_INF_F;
        local_max = fmaxf(local_max, values[i]);
    }
    const float row_max = block_max(local_max);

    float exp_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        exp_sum += __expf(values[i] - row_max);
    }
    return {row_max, block_sum(exp_sum)};
}

__global__ void cross_entropy(const float* logits, const int* labels, float* loss,
                              int rows, int classes) {
    float block_loss_sum = 0.0f;
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* row_logits = logits + static_cast<size_t>(row) * classes;
        const RowStats stats = reduce_logits(row_logits, classes);
        if (threadIdx.x == 0) {
            const float target_logit = row_logits[labels[row]];
            const float row_loss = (stats.maximum - target_logit) + logf(stats.exp_sum);
            block_loss_sum += row_loss;
        }
    }

    if (threadIdx.x == 0) {
        const float contribution = block_loss_sum / rows;
        if (gridDim.x == 1) *loss = contribution;
        else atomicAdd(loss, contribution);
    }
}

void solve(const float* logits, const int* true_labels, float* loss, int N, int C) {
    const int blocks = std::min(N, MAX_BLOCKS);
    if (blocks > 1) cudaMemsetAsync(loss, 0, sizeof(float));
    cross_entropy<<<blocks, BLOCK_THREADS>>>(logits, true_labels, loss, N, C);
}
