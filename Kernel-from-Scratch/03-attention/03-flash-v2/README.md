# Softmax Attention / Flash v2

沿 query 方向分配 warp，一个 block 的四个 warp 共用 K/V tile。各 warp 独立更新自己的最大值、指数和和输出累加值。

## FlashAttention-2 优化了什么

1. **减少非矩阵乘运算。** 在线更新时保留未归一化的输出累加值，只在最后除以指数和。每次最大值变化时，已有的累加值一起换到新尺度。
2. **沿序列分配 block。** 论文把不同 query tile 分给不同 block，即使 batch 和 head 较少也能并行处理 query。
3. **沿 Q 分配 warp。** 一个 warp 持有自己的 query 行，warp 之间共享 K/V tile。该 warp 的概率和输出累加可直接在 warp 内完成，减少跨 warp 合并。 [FlashAttention-2 论文](https://arxiv.org/abs/2307.08691)

## 本实现的调优

QK 点积将每个 warp 分成四个 8-lane 组，同时计算四个 key。`d=64` 与 `d=128` 在编译时确定循环长度，其他头维使用通用路径。

当 `M ≤ 256` 且 `N ≥ 1024` 时，把 KV 拆成四段。每段的 block 仍按 Q 分配 warp，并写出该段的最大值 `m_s`、指数和 `l_s` 和未归一化输出 `a_s`。第二个 kernel 按全局最大值 `m` 把它们换到同一尺度。

$$
m=\max_s m_s,\qquad
O=\frac{\sum_s e^{m_s-m} a_s}{\sum_s e^{m_s-m} l_s}
$$

这条路径用额外的启动与小缓冲换来更多并行 block。其他形状走单 kernel。阈值来自 RTX PRO 4500 的测试，计时见上一级的 `compare.py`。

**LeetGPU：** Medium · [Softmax Attention](https://leetgpu.com/challenges/softmax-attention)

给定 Query 矩阵 Q、Key 矩阵 K 和 Value 矩阵 V，在 GPU 上计算：

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}\right)V
$$

Softmax 按行计算，并使用减去行最大值的方式保证数值稳定性。结果写入 output。

## 公式与形状

| 矩阵 | 形状 |
|---|---|
| \(Q\) | \(M\times d\) |
| \(K,V\) | \(N\times d\) |
| 输出 \(O\) | \(M\times d\) |

\(1\le M,N\le 10^5\)，\(1\le d\le 128\)。计时 \(M=512,N=256\)。

对每个 query 行 \(i\)：

\[
S_{ij}=\frac{q_i\cdot k_j}{\sqrt{d}},\quad
P_{i:}=\mathrm{softmax}(S_{i:}),\quad
o_i=\sum_j P_{ij}\,v_j
\]

## 接口

```cuda
void solve(const float* Q, const float* K, const float* V, float* output,
           int M, int N, int d);
```

所有指针参数均指向 **GPU 设备内存**；数组由调用方分配，尺寸参数和其他标量按值传入。

| 参数 | 含义 |
|---|---|
| `Q` | 行优先的 M × d 只读 float Query 矩阵。 |
| `K` | 行优先的 N × d 只读 float Key 矩阵。 |
| `V` | 行优先的 N × d 只读 float Value 矩阵。 |
| `output` | 行优先的 M × d float 输出矩阵，写入 softmax(Q × Kᵀ / sqrt(d)) × V，按行做 softmax。 |
| `M` | Query 序列长度及输出行数。 |
| `N` | Key / Value 序列长度。 |
| `d` | Q、K、V 及输出的特征维度。 |
