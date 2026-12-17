#pragma once
#include <algorithm>
#include <cstdint>
#include "../03-flash-v2/split_q.cuh"

// K 读写使用同一个置换。每 4 列为一组，让相邻 lane 访问不同的 shared bank 组。
__device__ __forceinline__ int key_column(int row, int col) {
    return col ^ ((row % 8) * 4);
}

// cp.async 每次拷贝 16 字节，最后一块的无效行写零。
template <int D, bool Swizzle>
__device__ __forceinline__ void copy_tile(float* dst, const float* src, int count) {
    #pragma unroll
    for (int j = 0; j < 32 * D / (BLOCK_THREADS * 4); ++j) {
        const int i = (threadIdx.x + j * BLOCK_THREADS) * 4;
        const int row = i / D;
        const int col = Swizzle ? key_column(row, i % D) : i % D;
        float* target = dst + row * D + col;
        const unsigned addr = __cvta_generic_to_shared(target);
        const int bytes = row < count ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(addr), "l"(src + (bytes ? i : 0)), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void wait_tile() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

// 分段边界按 32 个 key 对齐。Dense 和 Causal 共用同一条流水线。
struct KeyRange {
    int begin, end;
};

struct Dense {
    static constexpr bool causal = false;
    static constexpr int Keys = 32;
    static constexpr bool check_bounds = true;

    __device__ static int block() { return blockIdx.x; }

    __device__ static KeyRange range(int first, int rows, int N) {
        const int tiles = CEIL(N, Keys);
        const int begin = tiles * blockIdx.y / gridDim.y * Keys;
        const int end = tiles * (blockIdx.y + 1) / gridDim.y * Keys;
        return {begin, min(N, end)};
    }

    __device__ static int limit(int row, int end) { return end; }
};

struct Rescale {
    template <int Cols>
    __device__ static void update(float tile_max, float& maximum, float& sum, float (&acc)[Cols]) {
        const float next = fmaxf(maximum, tile_max);
        const float keep = __expf(maximum - next);
        maximum = next;
        sum *= keep;
        #pragma unroll
        for (int c = 0; c < Cols; ++c) acc[c] *= keep;
    }
};

template <int D, int Rows, typename Correction, typename Mask>
__global__ void pipeline(const float* Q, const float* K, const float* V,
                         Partial out, int M, int N) {
    constexpr int BlockRows = WARPS_PER_BLOCK * Rows;
    constexpr int Cols = D / WARP_SIZE;
    __shared__ __align__(16) float queries[BlockRows][D];
    __shared__ __align__(16) float keys[32][D];
    __shared__ __align__(16) float values[32][D];
    const int lane = threadIdx.x % WARP_SIZE;
    const int local = threadIdx.x / WARP_SIZE * Rows;
    const int first = Mask::block() * BlockRows;
    const int row = first + local;
    const auto [begin, end] = Mask::range(first, BlockRows, N);
    const float scale = rsqrtf(float(D));

    if (begin < end) copy_tile<D, true>(keys[0], K + begin * D, end - begin);
    float maximum[Rows], sum[Rows] = {}, acc[Rows][Cols] = {};
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        maximum[r] = -CUDART_INF_F;
        #pragma unroll
        for (int c = lane; c < D; c += 32) {
            queries[local + r][c] = row + r < M ? Q[(row + r) * D + c] : 0;
        }
    }
    for (int base = begin; base < end; base += 32) {
        // K 已就绪，上一轮 V 已读完。算 QK 时预取本轮 V。
        wait_tile();
        copy_tile<D, false>(values[0], V + base * D, end - base);
        float scores[Rows] = {};
        #pragma unroll
        for (int i = 0; i < D; i += 4) {
            const float4 k = *reinterpret_cast<const float4*>(&keys[lane][key_column(lane, i)]);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float4 q = *reinterpret_cast<const float4*>(&queries[local + r][i]);
                scores[r] += q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
            }
        }

        // 所有 warp 读完 K 后，下一块 K 的传输和 Softmax、PV 重叠。
        wait_tile();
        const int next = base + 32;
        if (next < end) copy_tile<D, true>(keys[0], K + next * D, end - next);

        // 零填充只保证访存安全。尾块和因果掩码还需把无效分数置为负无穷。
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float s = base + lane < Mask::limit(row + r, end) ? scores[r] * scale : -CUDART_INF_F;
            Correction::update(warp_max(s), maximum[r], sum[r], acc[r]);
            scores[r] = __expf(s - maximum[r]);
            sum[r] += warp_sum(scores[r]);
        }
        #pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float p = __shfl_sync(FULL_MASK, scores[r], k);
                #pragma unroll
                for (int c = 0; c < Cols; ++c) {
                    acc[r][c] = fmaf(p, values[k][lane + 32 * c], acc[r][c]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (row + r >= M) break;
        const int index = blockIdx.y * M + row + r;
        if (out.stats && lane == 0) out.stats[index] = make_float2(maximum[r], sum[r]);
        #pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const float a = acc[r][c];
            out.numerator[index * D + lane + 32 * c] = out.stats ? a : a / sum[r];
        }
    }
}

// 按两张本地卡的实测结果选取目标 query 行数。限制段数，避免合并开销过大。
inline bool many_sms() {
    int device, count;
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
           count >= 100;
}

inline int choose_splits(int M, int N, int target_rows) {
    if (N <= 256) return 1;
    const int limit = std::min(64, N / 128);
    return std::min(limit, CEIL(target_rows, M));
}

template <typename Correction, typename Mask = Dense>
void run_pipeline(const float* Q, const float* K, const float* V, float* output,
                  int M, int N, int d) {
    if (M <= 0 || N <= 0 || d <= 0 || d > MAX_HEAD_DIM) return;
    const auto alignment = reinterpret_cast<uintptr_t>(K) | reinterpret_cast<uintptr_t>(V);
    if ((d != 64 && d != 128) || alignment % 16 != 0) {
        run_v2<Mask::causal>(Q, K, V, output, M, N, d);
        return;
    }

    // 短 KV 或很少的 Q 用小块。长序列每个 warp 复用同一份 K/V 计算 8 行。
    const bool small = N <= 256 || M < 64;
    const bool large = static_cast<size_t>(M) * N >= 2048 * 2048;
    const int target = many_sms() ? (large ? 32768 : 6144) : (large ? 12288 : 4096);
    const int splits = choose_splits(M, N, target);
    split_kv(output, M, d, splits, [&](Partial out, int segments) {
        const dim3 grid(CEIL(M, WARPS_PER_BLOCK * (small ? 2 : 8)), segments);
        if (small && d == 64) {
            pipeline<64, 2, Correction, Mask><<<grid, BLOCK_THREADS>>>(Q, K, V, out, M, N);
        } else if (small) {
            pipeline<128, 2, Correction, Mask><<<grid, BLOCK_THREADS>>>(Q, K, V, out, M, N);
        } else if (d == 64) {
            pipeline<64, 8, Correction, Mask><<<grid, BLOCK_THREADS>>>(Q, K, V, out, M, N);
        } else {
            pipeline<128, 8, Correction, Mask><<<grid, BLOCK_THREADS>>>(Q, K, V, out, M, N);
        }
    });
}
