# Causal Self-Attention / 因果自注意力

**练习层级** [FlashAttention V2](../03-flash-v2/README.md) 的掩码追问，进阶实现复用 [V3 流水线](../04-flash-v3/pipeline.cuh) 和 [V4 Tensor Core](../05-flash-v4/tensor_core.cuh)。

单头自注意力，第 $i$ 行只能访问 $0$ 到 $i$ 的 key，包含对角线。

$$
o_i=\frac{\sum_{j=0}^{i}\exp(s_{ij}-m_i)v_j}{\sum_{j=0}^{i}\exp(s_{ij}-m_i)},\qquad
s_{ij}=q_i k_j^\top/\sqrt d,\qquad m_i=\max_{0\le j\le i}s_{ij}
$$

## 接口

```cuda
void solve(const float* Q, const float* K, const float* V, float* output, int M, int d);
void solve(const half* Q, const half* K, const half* V, half* output, int M, int d);
```

四个张量均为 GPU 上行优先连续的 `(M,d)` 矩阵，互不别名。`M` 是序列长度，`d` 是头维。

## 示例

`Q=K=0`、`V=[[2],[4],[9]]` 时，第 0 行只能看 2，第 1 行取前两项平均，第 2 行取全部平均，输出 `[[2],[3],[5]]`。把未来的分数设成 0 会让它们参与分母，必须排除这些项或填 $-\infty$。

## 面试写法

手写时，先让一行扫描的 key 数等于 `row+1`。一个 block 处理多行时，shared memory 的加载边界要对整个 block 一致。[Causal](solve.cu) 复用 Dense 的 32 列分块，重写块调度顺序和以下两层边界。

1. `range` 决定整个 block 搬哪些 KV。第一个 query 的行号为 `first`，该块最多读到 `min(first+rows,M)`，右端不含。完全在右上角的块直接跳过。
2. `limit` 决定每条 query 的可见范围。当前段的右边界和 `row+1` 取较小值。对角线上的 tile 仍整块参与乘法，只在 Softmax 前屏蔽未来分数。
3. 多个 block 拆分同一批 query 时，先切开所有行都可见的完整 32 列块，最后一段额外处理对角线。每个非空段的首块至少有一个有效 key。空段写 `(-∞,0,0)`，由 [merge_splits](../attention.cuh) 合并，避免在空段上归一化。

例如第 64 到 95 行共用一个 block，分两段时分别处理 `[0,32)` 与 `[32,96)`。第 64 行只保留第二段中的 32 到 64 列，第 95 行保留整段。

## 约束与对照

[原题](https://github.com/AlphaGPU/leetgpu-challenges/tree/main/challenges/hard/53_casual_attention) 的 FP32 练习覆盖 `1 ≤ M ≤ 10000`、`1 ≤ d ≤ 128`。本地增加 16384 行前向。FP32 在 `d=64,128` 且 K/V 按 16 字节对齐时使用异步流水线，其他情况回退到 V2。FP16 要求 `d=64,128`、指针按 16 字节对齐。

PyTorch 直写版在分数上应用上三角掩码，SDPA 设置 `is_causal=True`。FP64 逐块校验时，局部第 0 行可能是全局第 256 行，掩码也要加上这个偏移。长序列结果见 [横评](../BENCHMARKS.md)。
