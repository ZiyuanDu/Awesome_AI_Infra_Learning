#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr size_t MAX_GRID_ROWS = 128;
constexpr size_t BLOCK_COLS = 32;
constexpr size_t BLOCK_ROWS = 16;


__global__ void dequantize_kernel(const float* X, const float* S, float* Y, int M, int N, int TILE_SIZE, int S_cols) {
    const size_t col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= N) return;
    const size_t col_tile = col / TILE_SIZE;

    const size_t row_begin = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t row_stride = blockDim.y * gridDim.y;

    for (int row = row_begin; row < M; row += row_stride) {
        const size_t idx = row * N + col;

        const float scale = S[(row / TILE_SIZE) * S_cols + col_tile];

        Y[idx] = X[idx] * scale;
    }
}

void solve(const float* X, const float* S, float* Y, int M, int N, int TILE_SIZE) {
    const size_t S_cols = CEIL(N, TILE_SIZE);

    const size_t gx = CEIL(N, BLOCK_COLS);
    const size_t gy = std::min<size_t>(CEIL(M, BLOCK_ROWS), MAX_GRID_ROWS);

    dequantize_kernel<<<dim3(gx, gy), dim3(BLOCK_COLS, BLOCK_ROWS)>>>(X, S, Y, M, N, TILE_SIZE, S_cols);
}