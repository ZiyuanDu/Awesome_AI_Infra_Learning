#include "blackwell.cuh"
#include "tensor_core.cuh"

struct ConditionalRescale {
    template <int Cols>
    __device__ static void update(float tile_max, float& shift, float& sum, float (&acc)[Cols]) {
        // 整个 warp 的判断一致。保留旧基准时，新旧权重都以 shift 为原点。
        if (tile_max <= shift + V4_RESCALE_THRESHOLD) return;
        const float keep = __expf(shift - tile_max);
        shift = tile_max;
        sum *= keep;
        #pragma unroll
        for (int c = 0; c < Cols; ++c) acc[c] *= keep;
    }
};

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    if (sm120::try_forward<ConditionalRescale>(Q, K, V, output, M, N, d)) return;
    run_pipeline<ConditionalRescale>(Q, K, V, output, M, N, d);
}

// FP16 和 BF16 共享分块、Softmax 和 FP32 累加。
template <typename T>
void solve(const T* Q, const T* K, const T* V, T* output, int M, int N, int d) {
    tensor_core::run<Dense>(Q, K, V, output, M, N, d);
}
