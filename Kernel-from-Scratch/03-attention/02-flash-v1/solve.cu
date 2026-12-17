#include "../attention.cuh"

// 一条 query 由四个 warp 分担，归约结果需要在整个 block 内共享。
__global__ void flash_v1(const float* Q, const float* K, const float* V,
                         float* output, int N, int d) {
    constexpr int ITEMS = MAX_HEAD_DIM / WARP_SIZE;
    const size_t row_start = static_cast<size_t>(blockIdx.x) * d;
    const float* query = Q + row_start;
    extern __shared__ float values[];
    __shared__ float scores[KV_TILE];

    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const float scale = rsqrtf(static_cast<float>(d));
    float q[ITEMS];
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = lane + i * WARP_SIZE;
        q[i] = col < d ? query[col] : 0.0f;
    }

    float maximum = -CUDART_INF_F;
    float sum = 0.0f;
    float result = 0.0f;
    for (int base = 0; base < N; base += KV_TILE) {
        const int count = min(KV_TILE, N - base);
        // 每个 warp 算一组 key，lane 0 把点积交给整个 block。
        for (int k = warp; k < count; k += WARPS_PER_BLOCK) {
            const size_t offset = static_cast<size_t>(base + k) * d;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                const int col = lane + i * WARP_SIZE;
                if (col < d) {
                    dot = fmaf(q[i], K[offset + col], dot);
                    values[k * d + col] = V[offset + col];
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) scores[k] = dot * scale;
        }
        __syncthreads();

        // 历史分母先换到新尺度，当前块的无效 key 权重为零。
        const float score = tid < count ? scores[tid] : -CUDART_INF_F;
        const float next_max = fmaxf(maximum, block_max(score));
        const float keep = __expf(maximum - next_max);
        const float weight = __expf(score - next_max);
        const float old_sum = sum * keep;
        sum = old_sum + block_sum(weight);
        maximum = next_max;
        if (tid < count) scores[tid] = weight;
        __syncthreads();

        // result 是上一轮已归一化的输出。先还原分子，再加入本块贡献。
        if (tid < d) {
            float numerator = old_sum * result;
            for (int k = 0; k < count; ++k) {
                numerator = fmaf(scores[k], values[k * d + tid], numerator);
            }
            result = numerator / sum;
        }
        __syncthreads();
    }
    if (tid < d) output[row_start + tid] = result;
}

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    if (M <= 0 || N <= 0 || d <= 0 || d > MAX_HEAD_DIM) return;
    const size_t bytes = KV_TILE * d * sizeof(float);
    flash_v1<<<M, BLOCK_THREADS, bytes>>>(Q, K, V, output, N, d);
}
