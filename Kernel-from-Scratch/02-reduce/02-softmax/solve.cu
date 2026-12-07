#include <cuda_runtime.h>

#include "../reduce.cuh"

constexpr int WARP_SIZE = 32;
constexpr int TILE_THREADS = 256;
constexpr int MAX_FUSED_THREADS = 512;
constexpr int TILE_ITEMS = 8;
constexpr int TILE_SIZE = TILE_THREADS * TILE_ITEMS;
constexpr int MAX_N = 500000;

constexpr int ceil_div(int n, int d) {
    return (n + d - 1) / d;
}

constexpr int MAX_TILES = ceil_div(MAX_N, TILE_SIZE);
static_assert(MAX_TILES <= TILE_THREADS);

struct SoftmaxStats {
    float maximum;
    float exp_sum;  // Sum of exp(x - maximum) within the tile.
};

template <int Items>
__global__ __launch_bounds__(MAX_FUSED_THREADS)
void softmax_tile(const float* input, float* output, SoftmaxStats* partial, int N) {
    const int start = blockIdx.x * blockDim.x * Items + threadIdx.x;
    float values[Items];
    float maximum = -CUDART_INF_F;
    #pragma unroll
    for (int k = 0; k < Items; ++k) {
        const int i = start + k * blockDim.x;
        values[k] = i < N ? input[i] : -CUDART_INF_F;
        maximum = fmaxf(maximum, values[k]);
    }
    maximum = block_max(maximum);

    float exp_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < Items; ++k) {
        values[k] = __expf(values[k] - maximum);
        exp_sum += values[k];
    }
    exp_sum = block_sum(exp_sum);

    if (partial) {
        if (threadIdx.x == 0) partial[blockIdx.x] = {maximum, exp_sum};
        return;
    }
    const float inv_sum = 1.0f / exp_sum;
    #pragma unroll
    for (int k = 0; k < Items; ++k) {
        const int i = start + k * blockDim.x;
        if (i < N) output[i] = values[k] * inv_sum;
    }
}

__global__ void normalize_tiles(const float* input, float* output, const SoftmaxStats* partial,
                                int N, int tiles) {
    const int tid = threadIdx.x;
    const SoftmaxStats local = tid < tiles ? partial[tid] : SoftmaxStats{-CUDART_INF_F, 0.0f};
    const float maximum = block_max(local.maximum);
    const float exp_sum = block_sum(local.exp_sum * __expf(local.maximum - maximum));
    const float inv_sum = 1.0f / exp_sum;

    const int start = blockIdx.x * TILE_SIZE + tid;
    #pragma unroll
    for (int k = 0; k < TILE_ITEMS; ++k) {
        const int i = start + k * TILE_THREADS;
        if (i < N) output[i] = __expf(input[i] - maximum) * inv_sum;
    }
}

struct TileWorkspace {
    SoftmaxStats* data = nullptr;
    TileWorkspace() { cudaMalloc(&data, MAX_TILES * sizeof(SoftmaxStats)); }
    ~TileWorkspace() { cudaFree(data); }
};

// One GPU, default stream, 1 <= N <= MAX_N.
void solve(const float* input, float* output, int N) {
    constexpr int SHORT_ITEMS = 4;
    constexpr int FUSED_ITEMS = 16;
    if (N <= 1024) {
        const int threads = WARP_SIZE * ceil_div(N, WARP_SIZE * SHORT_ITEMS);
        softmax_tile<SHORT_ITEMS><<<1, threads>>>(input, output, nullptr, N);
        return;
    }
    if (N <= MAX_FUSED_THREADS * FUSED_ITEMS) {
        const int threads = WARP_SIZE * ceil_div(N, WARP_SIZE * FUSED_ITEMS);
        softmax_tile<FUSED_ITEMS><<<1, threads>>>(input, output, nullptr, N);
        return;
    }

    const int tiles = ceil_div(N, TILE_SIZE);
    static thread_local TileWorkspace scratch;
    softmax_tile<TILE_ITEMS><<<tiles, TILE_THREADS>>>(input, nullptr, scratch.data, N);
    normalize_tiles<<<tiles, TILE_THREADS>>>(input, output, scratch.data, N, tiles);
}
