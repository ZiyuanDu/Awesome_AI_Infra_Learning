#include "../reduce.cuh"
#include <cstdint>

constexpr int BLOCK_THREADS = 256;
constexpr int WIDE_BLOCK_THREADS = 1024;
constexpr int ITEMS_PER_THREAD = 16;

template <int Items>
__global__ void softmax_cached_rows(const float* input, float* output, int cols) {
    const size_t row_start = static_cast<size_t>(blockIdx.x) * cols;
    float values[Items];

    float local_max = -CUDART_INF_F;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int col = threadIdx.x + i * blockDim.x;
        values[i] = col < cols ? input[row_start + col] : -CUDART_INF_F;
        local_max = fmaxf(local_max, values[i]);
    }
    const float row_max = block_max(local_max);

    // 同一组寄存器先存输入，再存归一化时要用的分子。
    float exp_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        values[i] = __expf(values[i] - row_max);
        exp_sum += values[i];
    }
    const float inv_row_sum = 1.0f / block_sum(exp_sum);

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int col = threadIdx.x + i * blockDim.x;
        if (col < cols) output[row_start + col] = values[i] * inv_row_sum;
    }
}

// 返回行首到第一个 float4 对齐地址之间的 float 个数（0 到 3）。
__device__ __forceinline__ unsigned scalar_prefix(const float* row) {
    const auto address = reinterpret_cast<std::uintptr_t>(row);
    const unsigned offset = (address / sizeof(float)) % 4;
    return (4 - offset) % 4;
}

__device__ __forceinline__ float4 shifted_exp4(float4 v, float row_max) {
    return make_float4(__expf(v.x - row_max), __expf(v.y - row_max),
                       __expf(v.z - row_max), __expf(v.w - row_max));
}

__global__ void softmax_wide_rows(const float* input, float* output, unsigned cols) {
    const size_t row_start = static_cast<size_t>(blockIdx.x) * cols;
    const float* row_input = input + row_start;
    float* row_output = output + row_start;
    const unsigned tid = threadIdx.x;

    // 行布局：[标量前缀][vector_count 组 float4][标量后缀]。
    const unsigned prefix_cols = scalar_prefix(row_input);
    const unsigned vector_count = (cols - prefix_cols) / 4;
    const unsigned tail_begin = prefix_cols + 4 * vector_count;
    const float4* vectors = reinterpret_cast<const float4*>(row_input + prefix_cols);

    // 前 prefix_cols 个线程各取一个前缀元素，接下来的线程依次取后缀元素。
    const unsigned scalar_col = tid < prefix_cols ? tid : tail_begin + (tid - prefix_cols);
    const float scalar_value = scalar_col < cols ? row_input[scalar_col] : -CUDART_INF_F;

    float local_max = scalar_value;
    for (unsigned i = tid; i < vector_count; i += blockDim.x) {
        const float4 v = vectors[i];
        const float group_max = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        local_max = fmaxf(local_max, group_max);
    }
    const float row_max = block_max(local_max);

    const float scalar_exp = __expf(scalar_value - row_max);
    float exp_sum = scalar_exp;
    for (unsigned i = tid; i < vector_count; i += blockDim.x) {
        const float4 e = shifted_exp4(vectors[i], row_max);
        exp_sum += (e.x + e.y) + (e.z + e.w);
    }
    const float inv_row_sum = 1.0f / block_sum(exp_sum);

    // 向量读写同一组四列，需要输入和输出在同一列开始对齐。
    if (scalar_prefix(row_output) != prefix_cols) {
        for (unsigned col = tid; col < cols; col += blockDim.x) {
            row_output[col] = __expf(row_input[col] - row_max) * inv_row_sum;
        }
        return;
    }

    float4* out_vectors = reinterpret_cast<float4*>(row_output + prefix_cols);
    for (unsigned i = tid; i < vector_count; i += blockDim.x) {
        const float4 e = shifted_exp4(vectors[i], row_max);
        out_vectors[i] = make_float4(e.x * inv_row_sum, e.y * inv_row_sum,
                                     e.z * inv_row_sum, e.w * inv_row_sum);
    }
    if (scalar_col < cols) row_output[scalar_col] = scalar_exp * inv_row_sum;
}

void solve(const float* input, float* output, int M, int N) {
    if (M <= 0 || N <= 0) return;

    if (N <= BLOCK_THREADS) {
        const int threads = CEIL(N, WARP_SIZE) * WARP_SIZE;
        softmax_cached_rows<1><<<M, threads>>>(input, output, N);
    } else if (N <= BLOCK_THREADS * ITEMS_PER_THREAD) {
        const int warps = CEIL(N, WARP_SIZE * ITEMS_PER_THREAD);
        softmax_cached_rows<ITEMS_PER_THREAD><<<M, warps * WARP_SIZE>>>(input, output, N);
    } else {
        softmax_wide_rows<<<M, WIDE_BLOCK_THREADS>>>(input, output, N);
    }
}
