#include "../attention.cuh"

__global__ void paged_attention(const float* Q, const float* K, const float* V,
                                const int* block_table, const int* context_lens, float* output,
                                int heads, int dim, int page_size, int max_pages) {
    const int batch = blockIdx.x / heads;
    const int head = blockIdx.x % heads;
    const size_t row = static_cast<size_t>(blockIdx.x) * dim;
    const int* pages = block_table + static_cast<size_t>(batch) * max_pages;
    const PagedKV kv{K, V, pages, page_size, heads, head, dim};
    attend_one<256>(Q + row, kv, output + row, context_lens[batch], dim);
}

void solve(const float* Q, const float* K_cache, const float* V_cache, const int* block_table,
           const int* context_lens, float* output, int batch_size, int num_heads,
           int head_dim, int block_size, int max_blocks_per_seq) {
    paged_attention<<<batch_size * num_heads, ATTENTION_THREADS, KV_TILE * head_dim * sizeof(float)>>>(
        Q, K_cache, V_cache, block_table, context_lens, output,
        num_heads, head_dim, block_size, max_blocks_per_seq);
}
