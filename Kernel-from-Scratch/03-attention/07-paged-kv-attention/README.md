# Paged KV-Cache Attention / 分页解码

**来源** LeetGPU Medium · [官方题目与参考](https://github.com/AlphaGPU/leetgpu-challenges/tree/main/challenges/medium/86_paged_attention)

通过逻辑页到物理页的映射读取 KV 缓存，再计算每个序列、每个头的一条解码 query。

$$
page=block\_table[b,\lfloor t/S\rfloor],\quad offset=t\bmod S,\quad K_{bth}=K_{cache}[page,offset,h,:]
$$

## 接口

```cuda
void solve(
    const float* Q,
    const float* K_cache,
    const float* V_cache,
    const int* block_table,
    const int* context_lens,
    float* output,
    int batch_size,
    int num_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq
);
```

所有指针指向调用方分配的 GPU 内存。张量按行优先连续存储，输入和输出不别名。

| 参数 | 含义 |
|---|---|
| `Q`、`output` | FP32，形状 `(batch_size, num_heads, head_dim)` |
| `K_cache`、`V_cache` | FP32，形状 `(物理页数, block_size, num_heads, head_dim)` |
| `block_table` | int32，形状 `(batch_size, max_blocks_per_seq)`，每项为物理页号 |
| `context_lens` | int32，每个序列的有效 token 数 |

## 面试写法

先写连续 KV 的单 query 解码。分页只改变 token 的地址，每个 token 的逻辑先后顺序仍由序列决定。在 [paged_decode](solve.cu) 中依次找 `token`、`slot`、`offset`。

```text
page   = table[batch, token / page_size]
slot   = page * page_size + token % page_size
offset = (slot * heads + head) * d
```

例如每页 4 个 token，页表为 `[3,1,-1]`，有效长度为 5。最后一个 token 读取物理页 1 的槽 0。该页其余三个槽和页表中的 -1 都不能参与计算。

1. 一个 block 负责一个序列、一个 head、一个 KV 段。每个 warp 从段首加自己的 warp 编号开始，以 4 为步长扫描 token。lane 按列读取 Q、K、V，点积用 shuffle 求和。
2. 每个 warp 在寄存器里更新最大值、指数和和未归一化的输出向量。四个 warp 只在段尾交换一次状态。即使某个 warp 没分到 token，也要参与同步。
3. 单段直接归一化。多段先各自保存分子和统计量，再调用 [merge_splits](../attention.cuh)。不同段的最大值不同，不能直接平均局部输出。

## 长序列与变长 batch

解码时每个 head 只有一个 query，增加上下文长度不会增加 query 数。用 `grid.y` 扩展 KV 并行度。设 `R=batch_size × num_heads`，`C=max_blocks_per_seq × block_size` 为页表容量。

```text
splits = min(256, ceil(512/R), max(1, floor(C/64)))
```

容量用于估计并行度，避免把 GPU 上的长度同步回 CPU。实际读写边界只取决于各序列的有效长度。短序列允许出现空段，其分母和分子均为零。若页表容量远大于有效长度，会浪费部分 block，可把长度相近的请求分组。

工作区为 `4 × R × splits × (d+2)` 字节，单段时无需工作区。分页减少了重排缓存的额外读写，精确解码仍需读完有效 KV。缓存很长时要关注显存带宽和页表局部性。

## 约束与对照

原练习为 FP32，batch 为 1–32，头数为 1–64，头维为 4 的倍数且不超过 256，页大小为不超过 64 的 2 的幂。每个序列至少有一个有效 token，有效页号必须在物理池内。原题有效长度上限为 8192，本地扩展验证至 131072。

[测试](../bench_paged.py) 先在逻辑顺序下计算 FP64 答案，再打乱物理页。尾页空槽和未引用页填 NaN，未使用的页表项填 -1。计时区分从分页缓存开始的 Gather + Eager、Gather + SDPA、自写 Paged KV，以及预先排好 KV 的 Dense SDPA。结果见 [横评](../BENCHMARKS.md)。
