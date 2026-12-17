#pragma once
#include "../attention.cuh"

// 4 组各 8 个 lane 并行做点积，最后 lane k 持有第 k 个 key 的分数。
template <int Items>
__device__ __forceinline__ float score_keys(const float (&q)[Items], const float* keys,
                                            int d, int valid, int lane, float scale) {
    float score = -CUDART_INF_F;
    for (int k = 0; k < valid; k += 4) {
        const int key = k + lane / 8;
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = lane % 8 + i * 8;
            if (key < valid && col < d) dot = fmaf(q[i], keys[key * d + col], dot);
        }
        #pragma unroll
        for (int step = 4; step; step /= 2) {
            dot += __shfl_xor_sync(FULL_MASK, dot, step, 8);
        }
        // 把四个组的结果交给 lane k..k+3，每个有效 lane 持有一个分数。
        dot = __shfl_sync(FULL_MASK, dot, (lane % 4) * 8);
        if (lane >= k && lane < min(k + 4, valid)) score = dot * scale;
    }
    return score;
}

// 一个 warp 独占一行。各 warp 共享 K/V，行状态一直留在寄存器里。
template <int Dim, bool Causal = false>
__global__ void split_q(const float* Q, const float* K, const float* V,
                        Partial out, int M, int N, int head_dim) {
    constexpr int ITEMS = (Dim ? Dim : MAX_HEAD_DIM) / WARP_SIZE;
    const int d = Dim ? Dim : head_dim;
    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int first = blockIdx.x * WARPS_PER_BLOCK;
    const int row = first + tid / WARP_SIZE;
    const int span = CEIL(N, gridDim.y);
    const int begin = blockIdx.y * span;
    const int end = Causal ? min(M, first + WARPS_PER_BLOCK) : min(N, begin + span);
    const int limit = Causal ? row + 1 : end;
    const float scale = rsqrtf(float(d));
    extern __shared__ float tile[];
    float* keys = tile;
    float* values = keys + KV_TILE * d;

    float q[4 * ITEMS], acc[ITEMS] = {};
    #pragma unroll
    for (int i = 0; i < 4 * ITEMS; ++i) {
        const int col = lane % 8 + i * 8;
        q[i] = row < M && col < d ? Q[row * d + col] : 0;
    }
    float maximum = -CUDART_INF_F, sum = 0;
    for (int base = begin; base < end; base += KV_TILE) {
        const int count = min(KV_TILE, end - base);
        for (int i = tid; i < count * d; i += BLOCK_THREADS) {
            keys[i] = K[base * d + i];
            values[i] = V[base * d + i];
        }
        __syncthreads();

        // 尾部 warp 可以跳过计算，但还要参与两次 block 同步。
        if (row < M && base < limit) {
            const int valid = min(count, limit - base);
            const float score = score_keys(q, keys, d, valid, lane, scale);
            const float next = fmaxf(maximum, warp_max(score));
            const float keep = __expf(maximum - next);
            const float weight = __expf(score - next);
            maximum = next;
            sum = sum * keep + warp_sum(weight);
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) acc[i] *= keep;
            for (int k = 0; k < valid; ++k) {
                const float p = __shfl_sync(FULL_MASK, weight, k);
                #pragma unroll
                for (int i = 0; i < ITEMS; ++i) {
                    const int col = lane + i * WARP_SIZE;
                    if (col < d) acc[i] = fmaf(p, values[k * d + col], acc[i]);
                }
            }
        }
        __syncthreads();
    }

    if (row >= M) return;
    const int index = blockIdx.y * M + row;
    if (out.stats && lane == 0) out.stats[index] = make_float2(maximum, sum);
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = lane + i * WARP_SIZE;
        if (col < d) out.numerator[index * d + col] = out.stats ? acc[i] : acc[i] / sum;
    }
}

template <bool Causal = false>
void run_v2(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    if (M <= 0 || N <= 0 || d <= 0 || d > MAX_HEAD_DIM) return;
    const int splits = !Causal && M <= 256 && N >= 1024 ? 4 : 1;
    split_kv(output, M, d, splits, [&](Partial out, int segments) {
        const dim3 grid(CEIL(M, WARPS_PER_BLOCK), segments);
        const size_t bytes = 2 * KV_TILE * d * sizeof(float);
        if (d == 64) {
            split_q<64, Causal><<<grid, BLOCK_THREADS, bytes>>>(Q, K, V, out, M, N, d);
        } else if (d == 128) {
            split_q<128, Causal><<<grid, BLOCK_THREADS, bytes>>>(Q, K, V, out, M, N, d);
        } else {
            split_q<0, Causal><<<grid, BLOCK_THREADS, bytes>>>(Q, K, V, out, M, N, d);
        }
    });
}
