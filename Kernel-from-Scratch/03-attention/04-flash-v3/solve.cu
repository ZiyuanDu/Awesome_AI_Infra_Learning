#include "pipeline.cuh"

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    run_pipeline<Rescale>(Q, K, V, output, M, N, d);
}
