#pragma once
#include "../02-reduce/reduce.cuh"

struct DenseKV {
    const float* key;
    const float* value;
    int dim;

    __device__ size_t offset(int token) const {
        return static_cast<size_t>(token) * dim;
    }
};

struct PagedKV {
    const float* key;
    const float* value;
    const int* pages;
    int page_size;
    int heads;
    int head;
    int dim;

    __device__ size_t offset(int token) const {
        const size_t page = pages[token / page_size];
        const size_t slot = page * page_size + token % page_size;
        return (slot * heads + head) * dim;
    }
};

constexpr int ATTENTION_THREADS = 128;
constexpr int KV_TILE = 16;

// Four warps score different keys for one query. The block merges each KV tile.
template <int MaxDim, typename Cache>
__device__ void attend_one(const float* query, Cache kv, float* output, int length, int dim) {
    constexpr int ITEMS = (MaxDim + ATTENTION_THREADS - 1) / ATTENTION_THREADS;
    extern __shared__ float values[];
    __shared__ float scores[KV_TILE];

    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const float scale = rsqrtf(static_cast<float>(dim));
    float q[MaxDim / 32];
    #pragma unroll
    for (int i = 0; i < MaxDim / 32; ++i) {
        const int col = lane + i * 32;
        q[i] = col < dim ? query[col] : 0.0f;
    }

    float maximum = -CUDART_INF_F;
    float sum = 0.0f;
    float acc[ITEMS] = {};
    for (int base = 0; base < length; base += KV_TILE) {
        const int count = min(KV_TILE, length - base);
        for (int k = warp; k < count; k += ATTENTION_THREADS / 32) {
            const size_t offset = kv.offset(base + k);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < MaxDim / 32; ++i) {
                const int col = lane + i * 32;
                if (col < dim) {
                    dot = fmaf(q[i], kv.key[offset + col], dot);
                    values[k * dim + col] = kv.value[offset + col];
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) scores[k] = dot * scale;
        }
        __syncthreads();

        const float score = tid < count ? scores[tid] : -CUDART_INF_F;
        const float next_max = fmaxf(maximum, block_max(score));
        const float keep = __expf(maximum - next_max);
        const float weight = __expf(score - next_max);
        sum = sum * keep + block_sum(weight);
        maximum = next_max;
        if (tid < count) scores[tid] = weight;
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            const int col = tid + i * ATTENTION_THREADS;
            if (col < dim) {
                float value = acc[i] * keep;
                for (int k = 0; k < count; ++k) {
                    value = fmaf(scores[k], values[k * dim + col], value);
                }
                acc[i] = value;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = tid + i * ATTENTION_THREADS;
        if (col < dim) output[col] = acc[i] / sum;
    }
}

static __global__ void attention_split_kv(const float* Q, const float* K, const float* V,
                                   float* output, int N, int d) {
    const size_t offset = static_cast<size_t>(blockIdx.x) * d;
    attend_one<128>(Q + offset, DenseKV{K, V, d}, output + offset, N, d);
}

// The pipeline uses 16-byte copies on aligned inputs. Each thread waits for its own copies.
__device__ __forceinline__ void prefetch_kv(float* tile, const float* k, const float* v,
                                           int elements, int tile_elements) {
    for (int i = threadIdx.x * 4; i < elements; i += ATTENTION_THREADS * 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const unsigned dst_k = static_cast<unsigned>(__cvta_generic_to_shared(tile + i));
        const unsigned dst_v = static_cast<unsigned>(__cvta_generic_to_shared(tile + tile_elements + i));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst_k), "l"(k + i) : "memory");
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst_v), "l"(v + i) : "memory");
#else
        *reinterpret_cast<float4*>(tile + i) = *reinterpret_cast<const float4*>(k + i);
        *reinterpret_cast<float4*>(tile + tile_elements + i) = *reinterpret_cast<const float4*>(v + i);
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void wait_kv() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

// Each warp owns one query and its running state. K and V are shared across warps.
template <bool Causal, bool Pipeline = false, bool Packed = false,
          int FixedDim = 0, bool SplitKV = false>
__global__ void attention_split_q(const float* Q, const float* K, const float* V,
                                  float* output, int rows, int keys, int head_dim,
                                  float* stats = nullptr) {
    static_assert(!SplitKV || (!Causal && !Pipeline));
    constexpr int WARPS = ATTENTION_THREADS / 32;
    const int dim = FixedDim == 0 ? head_dim : FixedDim;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int first_row = blockIdx.x * WARPS;
    const int row = first_row + tid / 32;
    const size_t row_offset = static_cast<size_t>(row) * dim;
    const int limit = Causal ? row + 1 : keys;
    int block_limit = Causal ? min(keys, first_row + WARPS) : keys;
    int first_key = 0;
    if constexpr (SplitKV) {
        const int keys_per_split = (keys + gridDim.y - 1) / gridDim.y;
        first_key = blockIdx.y * keys_per_split;
        block_limit = min(keys, first_key + keys_per_split);
    }
    const float scale = rsqrtf(static_cast<float>(dim));
    extern __shared__ __align__(16) float tile[];
    const int tile_elements = KV_TILE * dim;
    constexpr int Q_STRIDE = Packed ? 8 : 32;
    constexpr int Q_ITEMS = (FixedDim == 0 ? 128 : FixedDim) / Q_STRIDE;
    constexpr int OUT_ITEMS = (FixedDim == 0 ? 128 : FixedDim) / 32;
    float q[Q_ITEMS];
    float acc[OUT_ITEMS] = {};
    #pragma unroll
    for (int i = 0; i < Q_ITEMS; ++i) {
        const int col = lane % Q_STRIDE + i * Q_STRIDE;
        q[i] = row < rows && col < dim ? Q[row_offset + col] : 0.0f;
    }

    if constexpr (Pipeline) {
        prefetch_kv(tile, K, V, min(KV_TILE, block_limit) * dim, tile_elements);
        wait_kv();
    }
    float maximum = -CUDART_INF_F;
    float sum = 0.0f;
    for (int base = first_key; base < block_limit; base += KV_TILE) {
        const int count = min(KV_TILE, block_limit - base);
        const size_t offset = static_cast<size_t>(base) * dim;
        const int buffer = Pipeline ? (base / KV_TILE) % 2 : 0;
        float* tile_k = tile + buffer * 2 * tile_elements;
        float* tile_v = tile_k + tile_elements;
        const int next = base + KV_TILE;
        if constexpr (Pipeline) {
            if (next < block_limit) {
                const size_t next_offset = static_cast<size_t>(next) * dim;
                prefetch_kv(tile + (1 - buffer) * 2 * tile_elements,
                            K + next_offset, V + next_offset,
                            min(KV_TILE, block_limit - next) * dim, tile_elements);
            }
        } else {
            for (int i = tid; i < count * dim; i += ATTENTION_THREADS) {
                tile_k[i] = K[offset + i];
                tile_v[i] = V[offset + i];
            }
            __syncthreads();
        }
        if (row < rows && base < limit) {
            const int valid = min(count, limit - base);
            float score = -CUDART_INF_F;
            if constexpr (Packed) {
                // Four 8-lane groups score four keys at a time.
                for (int first = 0; first < valid; first += 4) {
                    const int key = first + lane / 8;
                    float dot = 0.0f;
                    if (key < valid) {
                        #pragma unroll
                        for (int i = 0; i < Q_ITEMS; ++i) {
                            const int col = lane % 8 + i * 8;
                            if (col < dim) dot = fmaf(q[i], tile_k[key * dim + col], dot);
                        }
                    }
                    #pragma unroll
                    for (int step = 4; step > 0; step /= 2) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, step, 8);
                    }
                    dot = __shfl_sync(0xffffffffu, dot, (lane % 4) * 8);
                    if (lane >= first && lane < min(first + 4, valid)) score = dot * scale;
                }
            } else {
                for (int k = 0; k < valid; ++k) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < Q_ITEMS; ++i) {
                        const int col = lane + i * 32;
                        if (col < dim) dot = fmaf(q[i], tile_k[k * dim + col], dot);
                    }
                    dot = warp_sum(dot);
                    if (lane == k) score = dot * scale;
                }
            }

            const float next_max = fmaxf(maximum, warp_max(score));
            const float keep = __expf(maximum - next_max);
            const float weight = __expf(score - next_max);
            sum = sum * keep + warp_sum(weight);
            maximum = next_max;
            #pragma unroll
            for (int i = 0; i < OUT_ITEMS; ++i) acc[i] *= keep;
            for (int k = 0; k < valid; ++k) {
                const float p = __shfl_sync(0xffffffffu, weight, k);
                #pragma unroll
                for (int i = 0; i < OUT_ITEMS; ++i) {
                    const int col = lane + i * 32;
                    if (col < dim) acc[i] = fmaf(p, tile_v[k * dim + col], acc[i]);
                }
            }
        }
        if constexpr (Pipeline) wait_kv();
        else __syncthreads();
    }

    if (row < rows) {
        size_t output_offset = row_offset;
        if constexpr (SplitKV) {
            const size_t index = static_cast<size_t>(blockIdx.y) * rows + row;
            if (lane == 0) {
                stats[2 * index] = maximum;
                stats[2 * index + 1] = sum;
            }
            output_offset = index * dim;
        }
        #pragma unroll
        for (int i = 0; i < OUT_ITEMS; ++i) {
            const int col = lane + i * 32;
            if (col < dim) output[output_offset + col] = SplitKV ? acc[i] : acc[i] / sum;
        }
    }
}
