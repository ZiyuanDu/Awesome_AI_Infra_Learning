# FlashAttention V2 / 按 Q 分工与延迟归一化

**练习层级** [V1](../02-flash-v1/README.md) 的面试追问

## 接口

```cuda
void solve(const float* Q, const float* K, const float* V, float* output,
           int M, int N, int d);
```

`Q, output` 为 `(M,d)`，`K,V` 为 `(N,d)`，均为 FP32。

## 面试写法

保留未归一化向量 $a=\ell o$。每块将历史分子与分母同时换到新尺度，最后只除一次。

$$
a'=\alpha a+\sum_j p_j v_j,\quad
\ell'=\alpha\ell+\sum_j p_j,\quad
o_{\rm final}=a_{\rm final}/\ell_{\rm final}
$$

在 [split_q.cuh](split_q.cuh) 中追踪 `row`、`score`、`acc` 三个量。

1. 一个 block 的四个 warp 分别处理四行。每个 warp 持有自己的 $m,\ell,a$，共同加载一块 K、V。读前、覆盖前各同步一次。
2. 手写时可以先让整个 warp 逐个计算点积。`score_keys` 把 warp 分成四个 8-lane 组，并行计算四个 key，再把分数分发给对应 lane。
3. 对分数做 `warp_max` 和 `warp_sum`。计算 PV 时广播每个权重，lane 按列更新 `acc`。这一阶段无需跨 warp 合并。

## 示例

沿用 V1 的两块，第一块存 `a=6, ℓ=2`，第二块存 `a=6×0.5+9=12, ℓ=2`，最终 `o=6`。对比 V1，循环里省去了从归一化结果恢复分子的操作。

## 追问：只有一条 query 时呢？

沿 Q 分工会留下很少的 block。`M ≤ 256` 且 `N ≥ 1024` 时，本题额外把 KV 分为四段，各自计算局部状态。[merge_splits](../attention.cuh) 取 $m=\max_s m_s$，再按下式合并。

$$
o=\frac{\sum_s e^{m_s-m}a_s}{\sum_s e^{m_s-m}\ell_s}
$$

直接平均四段的输出会忽略各段权重。分段增加一次启动和 `4 × M × (d+2)` 个 float 的工作区。它与 [FlashAttention-2](https://arxiv.org/abs/2307.08691) 的按 Q 切分是两个独立的优化。

## 约束与对照

沿用 [FP32 布局和 PyTorch 对照](../01-naive/README.md)。`d=64,128` 展开固定循环，其他头维按列检查边界。尾部无效 warp 也必须执行 `__syncthreads()`。
