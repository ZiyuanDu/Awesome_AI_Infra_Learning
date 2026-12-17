#pragma once
#include "config.cuh"

namespace sm120 {
constexpr int D = 128;
constexpr int Tile = FullTiles::Keys;
constexpr int Rows = 8;  // 每个 warp 负责的 query 数
constexpr int Warps = Tile / Rows;
constexpr int Threads = Warps * WARP_SIZE;

using Row = float4[D / 4];  // 一行 128 个数，每个 lane 一次读写 4 个
using Scores = float[Rows][2];  // 每个 lane 持有两个 key 的分数
using Acc = float[Rows][4];     // 每个 lane 累加四列输出
static_assert(D / 4 == WARP_SIZE && Tile == 2 * WARP_SIZE);
constexpr int SharedBytes = 3 * Tile * sizeof(Row);

// K 的读写使用同一个异或置换，V 保持行优先。每个 warp 一次搬一行。
__device__ __forceinline__ int key_col(int row, int col) {
    return col ^ (row % 8);
}

template <int Count, bool IsKey>
__device__ __forceinline__ void prefetch(Row* dst, const Row* src) {
    const int lane = threadIdx.x % WARP_SIZE;
    #pragma unroll
    for (int j = 0; j < Count; j += Warps) {
        const int r = threadIdx.x / WARP_SIZE + j;
        const int col = IsKey ? key_col(r, lane) : lane;
        const unsigned addr = __cvta_generic_to_shared(&dst[r][col]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(&src[r][lane]) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ float dot4(float4 q, float4 k, float sum) {
    sum = fmaf(q.x, k.x, sum);
    sum = fmaf(q.y, k.y, sum);
    sum = fmaf(q.z, k.z, sum);
    return fmaf(q.w, k.w, sum);
}

__device__ __forceinline__ void score_tile(const Row* queries, const Row* keys,
                                          Scores& score, int lane) {
    #pragma unroll
    for (int i = 0; i < WARP_SIZE; ++i) {
        const int col = key_col(lane, i);
        const float4 k0 = keys[lane][col], k1 = keys[lane + WARP_SIZE][col];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float4 q = queries[r][i];
            score[r][0] = dot4(q, k0, score[r][0]);
            score[r][1] = dot4(q, k1, score[r][1]);
        }
    }
}

// 原地把分数变成权重。每个 lane 累加局部分母，段尾再归约。
template <typename Correction>
__device__ __forceinline__ void softmax_tile(Scores& score, float* shift, float* sum, Acc& acc) {
    const float scale = rsqrtf(float(D));
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float high = warp_max(fmaxf(score[r][0], score[r][1])) * scale;
        Correction::update(high, shift[r], sum[r], acc[r]);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            score[r][b] = __expf(score[r][b] * scale - shift[r]);
            sum[r] += score[r][b];
        }
    }
}

// 从按 key 分工切换到按输出列分工。warp 内先写入权重，再广播给所有 lane。
__device__ __forceinline__ void apply_values(Row* weights, const Row* values, const Scores& score,
                                            int half_tile, Acc& acc, int lane) {
    #pragma unroll
    for (int r = 0; r < Rows; r += 4) {
        weights[r / 4][lane] = make_float4(score[r][half_tile], score[r + 1][half_tile],
                                          score[r + 2][half_tile], score[r + 3][half_tile]);
    }
    __syncwarp();
    #pragma unroll
    for (int k = 0; k < WARP_SIZE; ++k) {
        const float4 v = values[k][lane];
        #pragma unroll
        for (int r = 0; r < Rows; r += 4) {
            const float4 p = weights[r / 4][k];
            const float w[4] = {p.x, p.y, p.z, p.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[r + j][0] = fmaf(w[j], v.x, acc[r + j][0]);
                acc[r + j][1] = fmaf(w[j], v.y, acc[r + j][1]);
                acc[r + j][2] = fmaf(w[j], v.z, acc[r + j][2]);
                acc[r + j][3] = fmaf(w[j], v.w, acc[r + j][3]);
            }
        }
    }
}

template <typename Correction>
__global__ void forward(const Row* Q, const Row* K, const Row* V, Partial out, int M, int N) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row = blockIdx.x * Tile + warp * Rows;
    const auto [begin, end] = FullTiles::range(row, Tile, N);

    extern __shared__ Row buffer[];
    Row* keys = buffer;
    Row* values = keys + Tile;
    Row* queries = values + Tile + warp * Rows;
    const int weight_row = warp * (Rows / 4);  // 每个 warp 暂存两行 float4 权重

    prefetch<Tile, true>(keys, K + begin);
    float shift[Rows], sum[Rows] = {};
    Acc acc = {};
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        shift[r] = -CUDART_INF_F;
        queries[r][lane] = Q[row + r][lane];
    }

    for (int base = begin; base < end; base += Tile) {
        wait_tile();
        prefetch<Tile, false>(values, V + base);
        Scores score = {};
        score_tile(queries, keys, score, lane);

        // 所有 warp 已读完 K。前半区存权重，后半区预取下一块 K。
        wait_tile();
        const int next = base + Tile;
        if (next < end) prefetch<32, true>(keys + 32, K + next + 32);
        softmax_tile<Correction>(score, shift, sum, acc);
        apply_values(keys + weight_row, values, score, 0, acc, lane);

        // 所有 warp 已读完 V 前半区。权重移到这里，K 前半区也能预取了。
        __syncthreads();
        if (next < end) prefetch<32, true>(keys, K + next);
        apply_values(values + weight_row, values + 32, score, 1, acc, lane);
    }

    auto* dst = reinterpret_cast<Row*>(out.numerator);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int index = blockIdx.y * M + row + r;
        const float denom = warp_sum(sum[r]);
        if (out.stats && lane == 0) out.stats[index] = make_float2(shift[r], denom);
        const float inv = out.stats ? 1.0f : 1.0f / denom;
        dst[index][lane] = make_float4(acc[r][0] * inv, acc[r][1] * inv,
                                       acc[r][2] * inv, acc[r][3] * inv);
    }
}

inline const Row* as_rows(const float* data) {
    return reinterpret_cast<const Row*>(data);
}

template <typename Correction>
bool try_forward(const float* Q, const float* K, const float* V, float* output,
                 int M, int N, int d) {
    if (d != D || M < 256 || N < 1024 || M % Tile || N % Tile) return false;
    const auto alignment = reinterpret_cast<uintptr_t>(Q) | reinterpret_cast<uintptr_t>(K)
                         | reinterpret_cast<uintptr_t>(V) | reinterpret_cast<uintptr_t>(output);
    if (alignment % alignof(float4)) return false;

    const int sms = sm_count();
    if (!sms || cudaFuncSetAttribute(forward<Correction>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     SharedBytes) != cudaSuccess) return false;

    // 每个 block 独占 96 KiB 共享内存。每段至少 4 块，避免频繁合并。
    const int splits = choose_segments(M, N, Tile, 4, sms);
    split_kv(output, M, d, splits, [&](Partial out, int segments) {
        const dim3 grid(M / Tile, segments);
        forward<Correction><<<grid, Threads, SharedBytes>>>(
            as_rows(Q), as_rows(K), as_rows(V), out, M, N);
    });
    return true;
}
}  // namespace sm120
