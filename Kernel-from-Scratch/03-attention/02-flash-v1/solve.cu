#include "../attention.cuh"

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    attention_split_kv<<<M, ATTENTION_THREADS, KV_TILE * d * sizeof(float)>>>(Q, K, V, output, N, d);
}
