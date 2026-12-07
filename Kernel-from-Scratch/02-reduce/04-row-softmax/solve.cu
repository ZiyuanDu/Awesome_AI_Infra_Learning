#include "../reduce.cuh"

constexpr int THREADS = 256;

__global__ void softmax_rows(const float* input, float* output, int cols) {
    const size_t row_start = static_cast<size_t>(blockIdx.x) * cols;
    const float* row_input = input + row_start;
    float* row_output = output + row_start;
    const size_t width = static_cast<size_t>(cols);

    float maximum = -CUDART_INF_F;
    for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
        maximum = fmaxf(maximum, row_input[col]);
    }
    maximum = block_max(maximum);

    float sum = 0.0f;
    for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
        sum += __expf(row_input[col] - maximum);
    }
    const float inv_sum = 1.0f / block_sum(sum);

    for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
        row_output[col] = __expf(row_input[col] - maximum) * inv_sum;
    }
}

void solve(const float* input, float* output, int M, int N) {
    softmax_rows<<<M, THREADS>>>(input, output, N);
}
