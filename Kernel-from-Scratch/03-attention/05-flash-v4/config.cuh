#pragma once
#include "../04-flash-v3/pipeline.cuh"

constexpr float V4_RESCALE_THRESHOLD = 4.0f;  // 自然指数的参考值可落后当前最大值的幅度

namespace sm120 {
// N 是 64 的整数倍，分段不会切开一个 KV 块，主循环无需尾部掩码。
struct FullTiles : Dense {
    static constexpr int Keys = 64;
    static constexpr bool check_bounds = false;

    __device__ static KeyRange range(int, int, int N) {
        const int tiles = N / Keys;
        const int begin = tiles * blockIdx.y / gridDim.y;
        const int end = tiles * (blockIdx.y + 1) / gridDim.y;
        return {begin * Keys, end * Keys};
    }
};

// 只为 SM 12.0 启用本地调优的分块。多卡进程按当前设备选择。
inline int sm_count() {
    int device, major, minor, count;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major != 12 || minor != 0 ||
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return 0;
    return count;
}

// 两条快路径每次消费 64 个 key。最小段长限制合并成本，行数上限限制工作区。
inline int choose_segments(int M, int N, int query_rows, int min_tiles, int sms) {
    const int blocks = CEIL(M, query_rows);
    const int tiles = N / FullTiles::Keys;
    const int limit = std::min({64, tiles / min_tiles, 65536 / M});
    auto cost = [&](int s) {
        const int waves = CEIL(blocks * s, sms);
        return waves * (2 * CEIL(tiles, s) + 1);  // 每轮按最长段计，另加半块固定开销
    };
    int best = 1;
    for (int s = 2; s <= limit; ++s) {
        if (cost(s) < cost(best)) best = s;
    }
    return best;
}
}  // namespace sm120
