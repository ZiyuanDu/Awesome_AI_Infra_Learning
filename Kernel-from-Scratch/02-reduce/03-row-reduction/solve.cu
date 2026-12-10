#include "../reduce.cuh"

constexpr int BLOCK_THREADS = 128;

template <int ThreadsPerRow>
__global__ void reduce_rows(const float* input, float* row_sum, float* row_max,
                            int rows, int cols) {
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / ThreadsPerRow;

    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / ThreadsPerRow;
    const int thread_in_row = threadIdx.x % ThreadsPerRow;
    if (row >= rows) return;

    const float* row_input = input + static_cast<size_t>(row) * cols;
    float sum = 0.0f;
    float maximum = -CUDART_INF_F;

    for (size_t col = thread_in_row; col < static_cast<size_t>(cols);
         col += ThreadsPerRow) {
        const float value = row_input[col];
        sum += value;
        maximum = fmaxf(maximum, value);
    }

    if constexpr (ThreadsPerRow == WARP_SIZE) {
        sum = warp_sum(sum);
        maximum = warp_max(maximum);
    } else {
        sum = block_sum(sum);
        maximum = block_max(maximum);
    }

    if (thread_in_row == 0) {
        row_sum[row] = sum;
        row_max[row] = maximum;
    }
}

template <int ThreadsPerRow>
inline void launch_reduce_rows(const float* input, float* row_sum, float* row_max,
                               int rows, int cols) {
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / ThreadsPerRow;
    const int blocks = CEIL(rows, ROWS_PER_BLOCK);

    reduce_rows<ThreadsPerRow><<<blocks, BLOCK_THREADS>>>(
        input, row_sum, row_max, rows, cols
    );
}

void solve(const float* input, float* row_sum, float* row_max, int M, int N) {
    if (N <= 128) {
        launch_reduce_rows<WARP_SIZE>(input, row_sum, row_max, M, N);
    } else {
        launch_reduce_rows<BLOCK_THREADS>(input, row_sum, row_max, M, N);
    }
}