
#include "../reduce.cuh"

constexpr int BLOCK_THREADS = 128;

template <int THREADS_PER_ROW>
__global__ void reduce_rows(const float* input, float* row_sum, float* row_max, int rows, int cols) {
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / THREADS_PER_ROW;

    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / THREADS_PER_ROW;
    const int lane = threadIdx.x % THREADS_PER_ROW;

    if (row >= rows) return;

    const float* x = input + static_cast<size_t>(row) * cols;

    float sum = 0.0f;
    float max_val = -CUDART_INF_F;

    // 1. Load and accumulate
    for (int col = lane; col < cols; col += THREADS_PER_ROW) {
        const float value = x[col];
        sum += value;
        max_val = fmaxf(max_val, value);
    }

    // 2. Reduce within warp or block
    if constexpr (THREADS_PER_ROW == WARP_SIZE) {
        sum = warp_sum(sum);
        max_val = warp_max(max_val);
    } else {
        sum = block_sum(sum);
        max_val = block_max(max_val);
    }

    // 3. Store results
    if (lane == 0) {
        row_sum[row] = sum;
        row_max[row] = max_val;
    }
}

template <int THREADS_PER_ROW>
void launch_reduce_rows(const float* input, float* row_sum, float* row_max, int rows, int cols) {
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / THREADS_PER_ROW;
    const int blocks = CEIL(rows, ROWS_PER_BLOCK);

    reduce_rows<THREADS_PER_ROW><<<blocks, BLOCK_THREADS>>>(input, row_sum, row_max, rows, cols);
}

void solve(const float* input, float* row_sum, float* row_max, int M, int N) {
    if (M <= 0) return;

    if (N <= 128) {
        launch_reduce_rows<WARP_SIZE>(input, row_sum, row_max, M, N);
    } else {
        launch_reduce_rows<BLOCK_THREADS>(input, row_sum, row_max, M, N);
    }
}
