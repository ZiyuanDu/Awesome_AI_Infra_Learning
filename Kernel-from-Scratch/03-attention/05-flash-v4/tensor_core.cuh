#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <type_traits>
#include "config.cuh"

namespace tensor_core {

// m16n8k16。4 个相邻 lane 共同持有两行，每个 lane 每行有两列。
struct Fragment {
    float x[2][2];
};

// 两种输入格式只在 MMA 指令和两元素打包时有区别。
template <typename T>
__device__ __forceinline__ void mma(Fragment& c, uint4 a, unsigned b0, unsigned b1) {
    if constexpr (std::is_same_v<T, half>) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c.x[0][0]), "+f"(c.x[0][1]), "+f"(c.x[1][0]), "+f"(c.x[1][1])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c.x[0][0]), "+f"(c.x[0][1]), "+f"(c.x[1][0]), "+f"(c.x[1][1])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
}

template <typename T>
__device__ __forceinline__ unsigned pack(float a, float b) {
    unsigned pair;
    if constexpr (std::is_same_v<T, half>) {
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(b), "f"(a));
    } else {
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(b), "f"(a));
    }
    return pair;
}

template <int D, int Warps, int Tile, typename T>
__device__ __forceinline__ void copy(T* dst, const T* src, int count) {
    #pragma unroll
    for (int j = 0; j < Tile * D / (Warps * 32 * 8); ++j) {
        const int i = (threadIdx.x + j * Warps * 32) * 8;
        const int row = i / D;
        const unsigned addr = __cvta_generic_to_shared(dst + row * (D + 8) + i % D);
        const int bytes = row < count ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(addr), "l"(src + (bytes ? i : 0)), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// 4 个 8×8 矩阵。K 已按转置乘法所需顺序存放，V 在读入时转置。
template <bool Transpose, int D, typename T>
__device__ __forceinline__ uint4 load(const T* tile) {
    const int lane = threadIdx.x % 32;
    const int row = lane % 8 + (Transpose ? (lane / 8 % 2) : (lane / 16)) * 8;
    const int col = (Transpose ? (lane / 16) : (lane / 8 % 2)) * 8;
    const unsigned addr = __cvta_generic_to_shared(tile + row * (D + 8) + col);
    uint4 b;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(addr));
    }
    return b;
}

// 四个 lane 共用一行的最大值和分母。只在必要时修正历史输出。
template <int D, typename Mask, int Groups>
__device__ __forceinline__ void softmax_tile(Fragment (&scores)[Groups], Fragment* acc,
                                             float* shift, float* sum, int row, int col,
                                             int base, int end) {
    const float scale = rsqrtf(float(D));
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float high = -CUDART_INF_F;
        #pragma unroll
        for (int j = 0; j < Groups; ++j) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                float& s = scores[j].x[r][t];
                if constexpr (Mask::check_bounds) {
                    const int key = base + j * 8 + col + t;
                    if (key >= Mask::limit(row + r * 8, end)) s = -CUDART_INF_F;
                }
                high = fmaxf(high, s);
            }
        }
        high = fmaxf(high, __shfl_xor_sync(FULL_MASK, high, 1));
        high = fmaxf(high, __shfl_xor_sync(FULL_MASK, high, 2));
        high *= scale;
        if (__any_sync(FULL_MASK, high > shift[r] + V4_RESCALE_THRESHOLD)) {
            const float next = fmaxf(shift[r], high);
            const float keep = __expf(shift[r] - next);
            sum[r] *= keep;
            shift[r] = next;
            #pragma unroll
            for (int j = 0; j < D / 8; ++j) {
                acc[j].x[r][0] *= keep;
                acc[j].x[r][1] *= keep;
            }
        }
        #pragma unroll
        for (int j = 0; j < Groups; ++j) {
            float* s = scores[j].x[r];
            s[0] = __expf(s[0] * scale - shift[r]);
            s[1] = __expf(s[1] * scale - shift[r]);
            sum[r] += s[0] + s[1];
        }
    }
}

// SM120 的整块路径每轮处理 64 个 key，通用路径和因果路径处理 32 个。
template <int D, int Warps, typename Mask, typename T>
__global__ void forward(const T* Q, const T* K, const T* V, T* output,
                        Partial parts, int M, int N) {
    constexpr int Tile = Mask::Keys;
    constexpr int Groups = Tile / 8;
    __shared__ __align__(16) T keys[Tile][D + 8], values[Tile][D + 8];
    const int lane = threadIdx.x % 32;
    const int first = Mask::block() * Warps * 16;
    const int row = first + (threadIdx.x / 32) * 16 + lane / 4;
    const int col = (lane % 4) * 2;
    const auto [begin, end] = Mask::range(first, Warps * 16, N);
    if (begin < end) copy<D, Warps, Tile>(keys[0], K + begin * D, end - begin);

    // Q 在寄存器中按 MMA 的 A 操作数排列，每组 lane 同时持有上下两行。
    uint4 q[D / 16];
    #pragma unroll
    for (int i = 0; i < D / 16; ++i) {
        const int offset = i * 16 + col;
        const unsigned* top = reinterpret_cast<const unsigned*>(Q + min(row, M - 1) * D + offset);
        const unsigned* bottom = reinterpret_cast<const unsigned*>(Q + min(row + 8, M - 1) * D + offset);
        q[i] = make_uint4(top[0], bottom[0], top[4], bottom[4]);
    }

    float shift[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {};
    Fragment acc[D / 8] = {};
    for (int base = begin; base < end; base += Tile) {
        // K 已就绪。计算 QK 时预取本轮的 V。
        wait_tile();
        copy<D, Warps, Tile>(values[0], V + base * D, end - base);
        Fragment scores[Groups] = {};
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) {
            #pragma unroll
            for (int j = 0; j < Groups; j += 2) {
                const uint4 b = load<false, D>(&keys[j * 8][i * 16]);
                mma<T>(scores[j], q[i], b.x, b.y);
                mma<T>(scores[j + 1], q[i], b.z, b.w);
            }
        }
        // 全块用完 K 后才覆盖它。下一块 K 的加载与本轮 Softmax 和 PV 重叠。
        wait_tile();
        const int next = base + Tile;
        if (next < end) copy<D, Warps, Tile>(keys[0], K + next * D, end - next);

        softmax_tile<D, Mask>(scores, acc, shift, sum, row, col, base, end);

        // P 转回输入精度后与 V 相乘，累加器始终为 FP32。
        #pragma unroll
        for (int j = 0; j < Groups; j += 2) {
            const auto& a = scores[j].x;
            const auto& b = scores[j + 1].x;
            const uint4 p = make_uint4(pack<T>(a[0][0], a[0][1]), pack<T>(a[1][0], a[1][1]),
                                       pack<T>(b[0][0], b[0][1]), pack<T>(b[1][0], b[1][1]));
            #pragma unroll
            for (int i = 0; i < D / 8; i += 2) {
                const uint4 v = load<true, D>(&values[j * 8][i * 8]);
                mma<T>(acc[i], p, v.x, v.y);
                mma<T>(acc[i + 1], p, v.z, v.w);
            }
        }
    }

    // 四个 lane 在段尾合并分母。多段保留 FP32 分子，单段直接写回。
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(FULL_MASK, sum[r], 1);
        sum[r] += __shfl_xor_sync(FULL_MASK, sum[r], 2);
        if (row + 8 * r >= M) continue;
        const int index = blockIdx.y * M + row + 8 * r;
        if (parts.stats && col == 0) parts.stats[index] = make_float2(shift[r], sum[r]);
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            const int offset = index * D + j * 8 + col;
            const float* a = acc[j].x[r];
            if (parts.stats) {
                *reinterpret_cast<float2*>(parts.numerator + offset) = make_float2(a[0], a[1]);
            } else {
                *reinterpret_cast<unsigned*>(output + offset) = pack<T>(a[0] / sum[r], a[1] / sum[r]);
            }
        }
    }
}

template <int Warps, typename Mask, typename T>
void launch(const T* Q, const T* K, const T* V, T* output, int M, int N, int d, int splits) {
    split_kv(output, M, d, splits, [&](Partial out, int segments) {
        const dim3 grid(CEIL(M, Warps * 16), segments);
        if (d == 64) {
            forward<64, Warps, Mask><<<grid, 32 * Warps>>>(Q, K, V, output, out, M, N);
        } else {
            forward<128, Warps, Mask><<<grid, 32 * Warps>>>(Q, K, V, output, out, M, N);
        }
    });
}

template <typename Mask, typename T>
void run(const T* Q, const T* K, const T* V, T* output, int M, int N, int d) {
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, __nv_bfloat16>);
    if (M <= 0 || N <= 0 || (d != 64 && d != 128)) return;

    // 完整 KV 块无需逐元素掩码。Q 的尾行在写回时处理。
    if (!Mask::causal && M >= 256 && N >= 1024 && N % sm120::FullTiles::Keys == 0) {
        if (const int sms = sm120::sm_count()) {
            const int splits = sm120::choose_segments(M, N, 128, 2, sms);
            return launch<8, sm120::FullTiles>(Q, K, V, output, M, N, d, splits);
        }
    }

    const bool wide = many_sms();
    const bool large = static_cast<size_t>(M) * N >= 2048 * 2048;
    const int target = wide ? (large ? 32768 : 6144) : 8192;
    const int splits = choose_splits(M, N, target);
    if (Mask::causal && large && !wide && d == 128) {
        return launch<8, Mask>(Q, K, V, output, M, N, d, splits);
    }
    launch<4, Mask>(Q, K, V, output, M, N, d, splits);
}
}  // namespace tensor_core
