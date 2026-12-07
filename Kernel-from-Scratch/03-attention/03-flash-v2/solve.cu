#include <stdexcept>
#include "../attention.cuh"

constexpr int SPLITS = 4;

// A partial output is still unnormalized. Bring its sum and numerator
// to the row maximum's scale before combining the four partials.
__global__ void merge_kv_splits(const float* partial, const float* stats, float* output, int rows, int d) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    if (col >= d) return;

    float maximum = -CUDART_INF_F;
    #pragma unroll
    for (int split = 0; split < SPLITS; ++split) {
        maximum = fmaxf(maximum, stats[2 * (split * rows + row)]);
    }

    float sum = 0.0f;
    float value = 0.0f;
    #pragma unroll
    for (int split = 0; split < SPLITS; ++split) {
        const int index = split * rows + row;
        const float scale = __expf(stats[2 * index] - maximum);
        sum = fmaf(scale, stats[2 * index + 1], sum);
        value = fmaf(scale, partial[static_cast<size_t>(index) * d + col], value);
    }
    output[static_cast<size_t>(row) * d + col] = value / sum;
}

template <int Dim>
void run_split_q(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    const int blocks = (M + 3) / 4;
    const size_t shared_bytes = 2 * KV_TILE * d * sizeof(float);
    if (M > 256 || N < 1024) {
        attention_split_q<false, false, true, Dim><<<blocks, ATTENTION_THREADS, shared_bytes>>>(
            Q, K, V, output, M, N, d);
        return;
    }

    const size_t partial_items = static_cast<size_t>(SPLITS) * M * d;
    float* workspace;
    const auto status = cudaMallocAsync(&workspace, (partial_items + 2 * SPLITS * M) * sizeof(float), 0);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    float* stats = workspace + partial_items;
    attention_split_q<false, false, true, Dim, true><<<dim3(blocks, SPLITS), ATTENTION_THREADS, shared_bytes>>>(
        Q, K, V, workspace, M, N, d, stats);
    merge_kv_splits<<<M, ATTENTION_THREADS>>>(workspace, stats, output, M, d);
    cudaFreeAsync(workspace, 0);
}

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    if (d == 64) run_split_q<64>(Q, K, V, output, M, N, d);
    else if (d == 128) run_split_q<128>(Q, K, V, output, M, N, d);
    else run_split_q<0>(Q, K, V, output, M, N, d);
}
