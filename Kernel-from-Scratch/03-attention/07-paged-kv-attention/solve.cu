#include <algorithm>
#include "../attention.cuh"

// 一个 block 负责 (序列, head, KV 段)。每个 warp 独立扫描一部分 token。
template <int Dim>
__global__ void paged_decode(const float* Q, const float* K, const float* V,
                             const int* table, const int* lengths, float* output,
                             Partial parts, int heads, int head_dim, int page_size, int max_pages) {
    constexpr int Items = Dim ? Dim / WARP_SIZE : 256 / WARP_SIZE;
    constexpr int Steps = 4;  // 一个 warp 连续处理 4 轮，便于交错加载 K 和 V。
    const int d = Dim ? Dim : head_dim;
    const int row = blockIdx.x;
    const int batch = row / heads;
    const int head = row % heads;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int length = lengths[batch];
    const int begin = length * blockIdx.y / gridDim.y;
    const int end = length * (blockIdx.y + 1) / gridDim.y;
    const int* pages = table + batch * max_pages;
    const int page_shift = __ffs(page_size) - 1;  // 页大小是 2 的幂
    const float scale = rsqrtf(float(d));
    float q[Items], acc[Items] = {};
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int col = lane + WARP_SIZE * i;
        q[i] = col < d ? Q[row * d + col] : 0;
    }

    // 分数和 V 都留在寄存器里。只有有效 token 才能查页表。
    float maximum = -CUDART_INF_F, sum = 0;
    for (int base = begin + warp; base < end; base += Steps * WARPS_PER_BLOCK) {
        #pragma unroll
        for (int step = 0; step < Steps; ++step) {
            const int token = base + step * WARPS_PER_BLOCK;
            if (token >= end) continue;

            // 逻辑 token → 物理页内槽位 → 目标 head 的首列。
            const size_t page = pages[token >> page_shift];
            const size_t slot = page * page_size + (token & (page_size - 1));
            const size_t offset = (slot * heads + head) * d;

            float dot = 0.0f;
            float v[Items];
            #pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int col = lane + WARP_SIZE * i;
                if (col < d) dot = fmaf(q[i], K[offset + col], dot);
                v[i] = col < d ? V[offset + col] : 0;
            }
            const float score = warp_sum(dot) * scale;
            const float next = fmaxf(maximum, score);
            const float keep = __expf(maximum - next);
            const float weight = __expf(score - next);
            sum = sum * keep + weight;
            maximum = next;
            #pragma unroll
            for (int i = 0; i < Items; ++i) acc[i] = fmaf(v[i], weight, acc[i] * keep);
        }
    }

    // 四个 warp 只在段尾交换一次状态。空段用 (-∞, 0, 0) 参加最终合并。
    __shared__ float2 stats[WARPS_PER_BLOCK];
    __shared__ float partial[WARPS_PER_BLOCK][Items * WARP_SIZE];
    if (lane == 0) stats[warp] = make_float2(maximum, sum);
    #pragma unroll
    for (int i = 0; i < Items; ++i) partial[warp][lane + WARP_SIZE * i] = acc[i];
    __syncthreads();

    maximum = -CUDART_INF_F;
    #pragma unroll
    for (int w = 0; w < WARPS_PER_BLOCK; ++w) maximum = fmaxf(maximum, stats[w].x);
    const int index = blockIdx.y * gridDim.x + row;
    for (int col = threadIdx.x; col < d; col += BLOCK_THREADS) {
        float numerator = 0, denom = 0;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            const float factor = stats[w].y > 0 ? __expf(stats[w].x - maximum) : 0;
            numerator += factor * partial[w][col];
            denom += factor * stats[w].y;
        }
        // 单段直接写最终行。多段保留 FP32 分子和对应的 Softmax 统计量。
        if (parts.stats) {
            if (col == 0) parts.stats[index] = make_float2(maximum, denom);
            parts.numerator[index * d + col] = numerator;
        } else {
            output[row * d + col] = numerator / denom;
        }
    }
}

void solve(const float* Q, const float* K, const float* V, const int* table,
           const int* lengths, float* output, int batch, int heads,
           int d, int page_size, int max_pages) {
    if (batch <= 0 || heads <= 0 || d <= 0 || d > 256 || max_pages <= 0) return;
    if (page_size <= 0 || (page_size & (page_size - 1))) return;

    const int rows = batch * heads;
    // 只用容量估算并行度，无需把设备上的 lengths 拷回 CPU。
    const int capacity = max_pages * page_size;
    const int splits = std::min({256, CEIL(512, rows), std::max(1, capacity / 64)});
    split_kv(output, rows, d, splits, [&](Partial parts, int segments) {
        const dim3 grid(rows, segments);
        if (d == 64) {
            paged_decode<64><<<grid, BLOCK_THREADS>>>(
                Q, K, V, table, lengths, output, parts, heads, d, page_size, max_pages);
        } else if (d == 128) {
            paged_decode<128><<<grid, BLOCK_THREADS>>>(
                Q, K, V, table, lengths, output, parts, heads, d, page_size, max_pages);
        } else {
            paged_decode<0><<<grid, BLOCK_THREADS>>>(
                Q, K, V, table, lengths, output, parts, heads, d, page_size, max_pages);
        }
    });
}
