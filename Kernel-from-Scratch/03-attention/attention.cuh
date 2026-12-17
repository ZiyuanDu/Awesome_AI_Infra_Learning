#pragma once
#include <type_traits>
#include "../02-reduce/reduce.cuh"

constexpr int BLOCK_THREADS = 128;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / WARP_SIZE;
constexpr int MAX_HEAD_DIM = 128;
constexpr int KV_TILE = 16;  // V1、V2 每轮处理的 key 数

// 多段时存 (a, m, l)，其中 a 是未归一化的输出，stats 存 (m, l)。
// 单段时 stats 为空，FP32 可直接写到 numerator，低精度写到各自的输出。
struct Partial {
    float* numerator;
    float2* stats;
};

// 先将每段的参考值统一到最大值，再合并分子和分母。不能平均各段输出。
template <typename T>
__global__ void merge_splits(Partial parts, T* output, int rows, int d, int splits) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    if (col >= d) return;

    float maximum = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) {
        maximum = fmaxf(maximum, parts.stats[s * rows + row].x);
    }

    float numerator = 0.0f, denominator = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const int index = s * rows + row;
        const float2 state = parts.stats[index];
        const float scale = __expf(state.x - maximum);
        denominator = fmaf(scale, state.y, denominator);
        numerator = fmaf(scale, parts.numerator[static_cast<size_t>(index) * d + col], numerator);
    }
    output[static_cast<size_t>(row) * d + col] = numerator / denominator;
}

template <typename T, typename Launch>
void split_kv(T* output, int rows, int d, int splits, Launch launch) {
    // 一次申请容纳所有段。工作区不足时沿用单段路径。
    const size_t count = static_cast<size_t>(splits) * rows;
    const size_t bytes = count * (sizeof(float2) + d * sizeof(float));
    float2* stats = nullptr;
    if (splits == 1 || cudaMallocAsync(&stats, bytes, 0) != cudaSuccess) {
        Partial direct{};
        if constexpr (std::is_same_v<T, float>) direct.numerator = output;
        launch(direct, 1);
        return;
    }

    Partial parts{reinterpret_cast<float*>(stats + count), stats};
    launch(parts, splits);
    const int threads = CEIL(d, WARP_SIZE) * WARP_SIZE;
    merge_splits<<<rows, threads>>>(parts, output, rows, d, splits);
    cudaFreeAsync(stats, 0);
}
