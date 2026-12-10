#include "../reduce.cuh"
#include <stdexcept>

constexpr int MAX_BLOCK_THREADS = 512;              // 单个blcok的线程数上限
constexpr int TILE_THREADS = 256;                   // 每个block启动256个线程
constexpr int TILE_ITEMS = 8;                       // 每个线程负责8个元素
constexpr int TILE_SIZE = TILE_THREADS * TILE_ITEMS;// 每个block总共负责8*256个元素

struct TileStats{
    float maximum;
    float exp_sum;
};


struct TileWorkspace {
    TileStats* data = nullptr;

    TileWorkspace() {
        constexpr int MAX_TILES = CEIL(500000, TILE_SIZE);
        static_assert(MAX_TILES <= TILE_THREADS, "One thread is needed per tile");

        const auto err = cudaMalloc(&data, MAX_TILES * sizeof(TileStats));
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }

    ~TileWorkspace() { 
        cudaFree(data); 
    }
};



template <int Items>
__global__ __launch_bounds__(MAX_BLOCK_THREADS) // 表示单个block的线程上限
void block_softmax(const float* input, float* output, int N, TileStats* tile_stats=nullptr) {
    const int first = blockIdx.x * (blockDim.x * Items) + threadIdx.x;
    float values[Items];                // 每个线程都有自己的value[Items]

    // 读入自己的元素，求整个block最大值
    float maximum = -CUDART_INF_F;
    
    #pragma unroll
    for (int k = 0; k < Items; k++) {
        const int i = first + k * blockDim.x;
        values[k] = i < N ? input[i] : -CUDART_INF_F;
        maximum = fmaxf(maximum, values[k]);
    }
    maximum = block_max(maximum);

    // 2. 计算分子，求整个block的分母
    float exp_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < Items; k++) {
        values[k] = __expf(values[k] - maximum);
        exp_sum += values[k];
    }
    exp_sum = block_sum(exp_sum);

    // 如果 block个数大于1个，当前分母只覆盖本 tile
    if (gridDim.x > 1) {
        if (threadIdx.x == 0) {
            tile_stats[blockIdx.x] = {maximum, exp_sum};
        }
        return;
    }

    // 如果只有一个block，用刚才算好的分子写回结果
    const float inv_sum = 1.0f / exp_sum;
    #pragma unroll
    for (int k = 0; k < Items; k++) {
        const int i = first + k * blockDim.x;
        if (i < N) output[i] = values[k] * inv_sum;
    }
}


__global__ void normalize_tiles(const float* input, float* output, int N, const TileStats* tile_stats, int tiles) {

    const int tid = threadIdx.x;

    // 每个线程读取一份统计
    const TileStats local = tid < tiles ? tile_stats[tid] : TileStats{-CUDART_INF_F, 0.0f};

    // 将各 tile 的指数和 换算到同一个全局最大值，再求和
    const float global_max = block_max(local.maximum);
    const float contribution = local.exp_sum * __expf(local.maximum - global_max);
    const float inv_sum = 1.0f / block_sum(contribution);

    const int first = blockIdx.x * (TILE_SIZE) + tid;
    #pragma unroll
    for (int k = 0; k < TILE_ITEMS; k++) {
        const int i = first + k * TILE_THREADS;
        if (i < N) {
            output[i] = __expf(input[i] - global_max) * inv_sum;
        }
    }
}

template <int Items>
inline void launch_single_block(const float* input, float* output, int N) {
    const int warps = CEIL(N, WARP_SIZE * Items);
    block_softmax<Items><<<1, warps*WARP_SIZE>>>(input, output, N);
}

void solve(const float* input, float* output, int N) {

    if (N <= 1024) {
        launch_single_block<4>(input, output, N);
        return;
    }

    if (N <= MAX_BLOCK_THREADS * 16) {
        launch_single_block<16>(input, output, N);
        return;
    }

    if (N <= MAX_BLOCK_THREADS * 32) {
        launch_single_block<32>(input, output, N);
        return;
    }

    const int tiles = CEIL(N, TILE_SIZE);
    static thread_local TileWorkspace scratch;

    block_softmax<TILE_ITEMS><<<tiles, TILE_THREADS>>>(input, output, N, scratch.data);
    normalize_tiles<<<tiles, TILE_THREADS>>>(input, output, N, scratch.data, tiles);

}