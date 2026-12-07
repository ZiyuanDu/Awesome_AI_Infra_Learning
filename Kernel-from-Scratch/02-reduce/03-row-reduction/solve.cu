#include "../reduce.cuh"

constexpr int THREADS = 128;

template <int ThreadsPerRow>
__global__ void reduce_rows(const float* input, float* row_sum, float* row_max, int rows, int cols) {
    constexpr int ROWS_PER_BLOCK = THREADS / ThreadsPerRow;
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / ThreadsPerRow;
    const int lane = threadIdx.x % ThreadsPerRow;
    if (row >= rows) return;

    const float* values = input + static_cast<size_t>(row) * cols;
    float sum = 0.0f;
    float maximum = -CUDART_INF_F;
    for (size_t col = lane; col < static_cast<size_t>(cols); col += ThreadsPerRow) {
        const float value = values[col];
        sum += value;
        maximum = fmaxf(maximum, value);
    }

    if constexpr (ThreadsPerRow == 32) {
        sum = warp_sum(sum);
        maximum = warp_max(maximum);
    } else {
        sum = block_sum(sum);
        maximum = block_max(maximum);
    }
    if (lane == 0) {
        row_sum[row] = sum;
        row_max[row] = maximum;
    }
}

void solve(const float* input, float* row_sum, float* row_max, int M, int N) {
    if (N <= 128) {
        constexpr int ROWS_PER_BLOCK = THREADS / 32;
        reduce_rows<32><<<1 + (M - 1) / ROWS_PER_BLOCK, THREADS>>>(input, row_sum, row_max, M, N);
    } else {
        reduce_rows<THREADS><<<M, THREADS>>>(input, row_sum, row_max, M, N);
    }
}
