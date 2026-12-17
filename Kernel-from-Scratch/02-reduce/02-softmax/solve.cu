#include "../reduce.cuh"
#include <cfloat>
#include <stdexcept>

constexpr int TILE_THREADS = 256;               // 单个 block 启动的线程数量
constexpr int TILE_ITEMS = 8;                   // 单个线程处理的元素个数
constexpr int TILE_SIZE = TILE_ITEMS * TILE_THREADS; // 单个 block 处理的元素总数
constexpr int MAX_TILES = CEIL(500000, TILE_SIZE);
static_assert(MAX_TILES <= TILE_THREADS, "One thread is needed per tile!");

struct TileStats{
    float maximum;
    float exp_sum;
};


struct TileSpace{
    TileStats* data = nullptr;

    TileSpace() {
        const auto err = cudaMalloc(&data, MAX_TILES * sizeof(TileStats));
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }

    ~TileSpace() {
        cudaFree(data);
    }
};



__device__ __forceinline__ TileStats warp_merge(TileStats local) {
    const float maximum = warp_max(local.maximum);
    const float sum = warp_sum(local.exp_sum * __expf(local.maximum - maximum));
    return {maximum, sum};
}

__device__ __forceinline__ TileStats block_merge(TileStats local) {
    const TileStats warp = warp_merge(local);

    // 如果现在一次规约就足够，直接返回
    if (blockDim.x ==WARP_SIZE) return warp;

    // 第二次规约
    __shared__ TileStats stats[WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) stats[threadIdx.x / WARP_SIZE] = warp;
    __syncthreads();

    return warp_merge(lane < blockDim.x / WARP_SIZE ? stats[lane] : TileStats{-FLT_MAX, 0.0f});
}



template<int Items, bool Partial=false>
__global__ __launch_bounds__(1024)
void block_softmax(const float* input, float* output, int N, TileStats* tile_stats = nullptr) {
    const int first = blockIdx.x * (blockDim.x * Items) + threadIdx.x;

    float values[Items];                // 线程的寄存器

    // 1. 逐个元素更新 (m, s)
    values[0] = first < N ? input[first] : -FLT_MAX;
    float maximum = values[0];
    float exp_sum = first < N ? 1.0f : 0.0f;

    #pragma unroll 
    for (int k = 1; k < Items; k++) {
        const int i = first + k * blockDim.x;
        const float x = i < N ? input[i] : -CUDART_INF_F;
        values[k] = x;
    
        // 新的最大值，要么来自x，要么来自m，因此在s_new中，+号左右两边一定是有一个为1
        const float scale = __expf(-fabsf(x - maximum));
        exp_sum = x > maximum ? exp_sum * scale + 1.0f : exp_sum + scale;
        maximum = fmaxf(maximum, x);
    }

    const TileStats total = block_merge({maximum, exp_sum});
    // 2. 如果数据不可以被一个block处理
    if constexpr(Partial) {
        if (threadIdx.x ==0) tile_stats[blockIdx.x] = total;
        return;
    }


    // 3. 如果数据可以被一个block处理
    const float inv_sum = 1.0f / total.exp_sum;

    #pragma unroll
    for (int k = 0; k < Items; k++) {
        const int i = first + k * blockDim.x;
        if (i < N) {
            output[i] = __expf(values[k] - total.maximum) * inv_sum;
        }
    }

}

template <int Items>
__global__ void total_softmax(const float* input, float* output, int N,
                                const TileStats* tile_stats, int tiles) {
    const int tid = threadIdx.x;
    
    // 最核心的点
    const TileStats total = block_merge(tid < tiles ? tile_stats[tid] : TileStats{-FLT_MAX, 0.0f});

    const float inv_sum = 1.0f / total.exp_sum;
    
    const int first = blockIdx.x * (blockDim.x * Items) + tid;

    #pragma unroll 
    for (int k = 0; k < Items; k++) {
        const int i = first + k * blockDim.x;
        if (i < N) {
            output[i] = __expf(input[i] - total.maximum) * inv_sum;
        }
    }
}


template<int Items>
inline void launch_single_softmax(const float* input, float* output, int N) {
    const int warps = CEIL(N, WARP_SIZE * Items);
    block_softmax<Items><<<1, warps * WARP_SIZE>>>(input, output, N);
}



void solve(const float* input, float* output, int N) {
    if (N <= 2048) return launch_single_softmax<4>(input, output, N);
    if (N <= 8192) return launch_single_softmax<8>(input, output, N);

    // 调用 total softmax
    static thread_local TileSpace scratch;
    const int tiles = CEIL(N, TILE_SIZE);

    block_softmax<TILE_ITEMS, true><<<tiles, TILE_THREADS>>>(input, output, N, scratch.data);

    if (N <= 65536) {
        total_softmax<1><<<CEIL(N, TILE_THREADS), TILE_THREADS>>>(input, output, N, scratch.data, tiles);
    } else {
        total_softmax<4><<<CEIL(N, 4 * TILE_THREADS), TILE_THREADS>>>(input, output, N, scratch.data, tiles);
    }
}