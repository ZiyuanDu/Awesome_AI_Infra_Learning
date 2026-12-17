#include "split_q.cuh"

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    run_v2(Q, K, V, output, M, N, d);
}
