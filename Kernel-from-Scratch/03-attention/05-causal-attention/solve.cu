#include "../attention.cuh"

void solve(const float* Q, const float* K, const float* V, float* output, int M, int d) {
    const int blocks = (M + 3) / 4;
    attention_split_q<true><<<blocks, ATTENTION_THREADS, 2 * KV_TILE * d * sizeof(float)>>>(
        Q, K, V, output, M, M, d);
}
