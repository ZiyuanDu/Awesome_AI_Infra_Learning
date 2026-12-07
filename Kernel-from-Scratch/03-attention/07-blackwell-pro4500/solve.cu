#include "../attention.cuh"

template <int Dim>
void launch_packed(const float* Q, const float* K, const float* V, float* output,
                   int M, int N, int d) {
    const size_t tile_bytes = 2 * KV_TILE * d * sizeof(float);
    attention_split_q<false, false, true, Dim><<<(M + 3) / 4, ATTENTION_THREADS, tile_bytes>>>(
        Q, K, V, output, M, N, d);
}

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    // With few query rows, give each row its own block instead of packing four rows.
    if (M <= 32 || (M <= 256 && N >= 1024)) {
        attention_split_kv<<<M, ATTENTION_THREADS, KV_TILE * d * sizeof(float)>>>(
            Q, K, V, output, N, d);
    } else if (d == 64) {
        launch_packed<64>(Q, K, V, output, M, N, d);
    } else if (d == 128) {
        launch_packed<128>(Q, K, V, output, M, N, d);
    } else {
        launch_packed<0>(Q, K, V, output, M, N, d);
    }
}
