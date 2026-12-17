#include "../05-flash-v4/tensor_core.cuh"

// 与 Dense 共用分块尺寸和边界检查，只改变调度顺序与可见范围。
struct Causal : Dense {
    static constexpr bool causal = true;

    // 靠后的 query 要扫描更长的 KV，优先把它们映射到低编号 block。
    __device__ static int block() { return gridDim.x - 1 - blockIdx.x; }

    // 先均分所有行都可见的完整 tile，最后一段再负责对角线。
    // 这样每个非空段的第一块都有有效 key，避免 exp(-∞ - -∞)。
    __device__ static KeyRange range(int first, int rows, int N) {
        const int tiles = first / Keys;
        const int begin = tiles * blockIdx.y / gridDim.y * Keys;
        const bool last = blockIdx.y + 1 == gridDim.y;
        const int prefix_end = tiles * (blockIdx.y + 1) / gridDim.y * Keys;
        const int end = last ? min(N, first + rows) : prefix_end;
        return {begin, end};
    }

    // 行号从 0 开始，保留对角线。
    __device__ static int limit(int row, int end) { return min(row + 1, end); }
};

void solve(const float* Q, const float* K, const float* V, float* output, int M, int d) {
    run_pipeline<Rescale, Causal>(Q, K, V, output, M, M, d);
}

void solve(const half* Q, const half* K, const half* V, half* output, int M, int d) {
    tensor_core::run<Causal>(Q, K, V, output, M, M, d);
}
