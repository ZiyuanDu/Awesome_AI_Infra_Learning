#include <cstdint>
#include "../attention.cuh"

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    constexpr int WARPS = ATTENTION_THREADS / 32;
    const int blocks = (M + WARPS - 1) / WARPS;
    const size_t tile_bytes = 2 * KV_TILE * d * sizeof(float);
    const auto alignment = reinterpret_cast<std::uintptr_t>(K) | reinterpret_cast<std::uintptr_t>(V);
    if (d % 4 == 0 && alignment % 16 == 0) {
        attention_split_q<false, true><<<blocks, ATTENTION_THREADS, 2 * tile_bytes>>>(Q, K, V, output, M, N, d);
    } else {
        attention_split_q<false><<<blocks, ATTENTION_THREADS, tile_bytes>>>(Q, K, V, output, M, N, d);
    }
}
