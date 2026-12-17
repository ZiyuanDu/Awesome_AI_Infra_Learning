#include "../reduce.cuh"

constexpr int BLOCK_THREADS = 128;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
constexpr int SHORT_ROW_COLS = 128;

struct RowStats {
    float sum;
    float maximum;
};

__device__ __forceinline__ 
RowStats reduce_warp_columns(const float* row, unsigned cols, unsigned first_col, unsigned stride) {
    float sum = 0.0f;
    float maximum = -CUDART_INF_F;
    for (unsigned col = first_col; col < cols; col += stride) {
        const float value = row[col];
        sum += value;
        maximum = fmaxf(maximum, value);
    }
    return {warp_sum(sum), warp_max(maximum)};
}

__global__
void reduce_short_rows(const float* input, float* row_sum, float* row_max, int rows, int cols) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP_SIZE;
    if (row >= rows) return;

    const float* x = input + static_cast<size_t>(row) * cols;
    const RowStats total = reduce_warp_columns(x, cols, lane, WARP_SIZE);
    if (lane == 0) {
        row_sum[row] = total.sum;
        row_max[row] = total.maximum;
    }
}

__global__ 
void reduce_long_rows(const float* input, float* row_sum, float* row_max, int cols) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;

    const float* x = input + static_cast<size_t>(row) * cols;
    const RowStats partial = reduce_warp_columns(x, cols, threadIdx.x, BLOCK_THREADS);

    __shared__ RowStats warp_totals[WARPS_PER_BLOCK];
    if (lane == 0) warp_totals[warp] = partial;
    __syncthreads();

    // Warp 0 merges the four partial results and writes the row directly.
    if (warp == 0) {
        const RowStats value = lane < WARPS_PER_BLOCK ? warp_totals[lane]
                                                     : RowStats{0.0f, -CUDART_INF_F};
        const float sum = warp_sum(value.sum);
        const float maximum = warp_max(value.maximum);
        if (lane == 0) {
            row_sum[row] = sum;
            row_max[row] = maximum;
        }
    }
}

void solve(const float* input, float* row_sum, float* row_max, int M, int N) {
    if (M <= 0) return;

    if (N <= SHORT_ROW_COLS) {
        const int blocks = 1 + (M - 1) / WARPS_PER_BLOCK;
        reduce_short_rows<<<blocks, BLOCK_THREADS>>>(input, row_sum, row_max, M, N);
    } else {
        reduce_long_rows<<<M, BLOCK_THREADS>>>(input, row_sum, row_max, N);
    }
}
