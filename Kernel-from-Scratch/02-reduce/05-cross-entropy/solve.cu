#include <algorithm>
#include "../reduce.cuh"

constexpr int THREADS = 128;
constexpr int ITEMS = 8;  // The prompt has at most 1000 classes.
constexpr int MAX_BLOCKS = 512;

__global__ void cross_entropy(const float* logits, const int* labels, float* loss, int rows, int cols) {
    const int tid = threadIdx.x;
    float loss_sum = 0.0f;
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* row_logits = logits + static_cast<size_t>(row) * cols;
        float values[ITEMS];
        float maximum = -CUDART_INF_F;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            const int col = tid + i * blockDim.x;
            values[i] = col < cols ? row_logits[col] : -CUDART_INF_F;
            maximum = fmaxf(maximum, values[i]);
        }
        maximum = block_max(maximum);

        float exp_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            exp_sum += __expf(values[i] - maximum);
        }
        exp_sum = block_sum(exp_sum);
        if (tid == 0) loss_sum += (maximum - row_logits[labels[row]]) + logf(exp_sum);
    }
    if (tid == 0) {
        const float mean = loss_sum / rows;
        if (gridDim.x == 1) *loss = mean;
        else atomicAdd(loss, mean);
    }
}

void solve(const float* logits, const int* true_labels, float* loss, int N, int C) {
    const int blocks = std::min(N, MAX_BLOCKS);
    if (blocks > 1) cudaMemsetAsync(loss, 0, sizeof(float));
    cross_entropy<<<blocks, THREADS>>>(logits, true_labels, loss, N, C);
}
