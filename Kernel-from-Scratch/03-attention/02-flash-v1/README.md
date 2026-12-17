# FlashAttention V1 / 分块与在线 Softmax

**练习层级** 从 [Naive](../01-naive/README.md) 推导融合前向

只读一块 K、V 就更新一次输出，如何保证后面遇到更大分数时，前面算过的概率仍然正确？

## 接口

```cuda
void solve(const float* Q, const float* K, const float* V, float* output,
           int M, int N, int d);
```

`Q, output` 为 `(M,d)`，`K,V` 为 `(N,d)`。每条 query 独立计算。

## 面试写法

设已处理部分的最大值为 $m$，指数和为 $\ell$，已归一化的输出为 $o$。新块分数为 $s_j$，先算新最大值，再用同一系数换算旧权重。

$$
m'=\max(m,\max_j s_j),\qquad
\alpha=e^{m-m'},\qquad p_j=e^{s_j-m'}
$$
$$
\ell'=\alpha\ell+\sum_j p_j,\qquad
o'=\frac{(\alpha\ell)o+\sum_j p_j v_j}{\ell'}
$$

初值为 $(-\infty,0,0)$。旧输出已经除过分母，因此恢复分子要乘 $\alpha\ell$。只乘 $\alpha$ 会让历史贡献少一个因子。

[solve.cu](solve.cu) 中，一个 block 处理一行。四个 warp 分担 16 个 key 的点积，分数暂存在 shared memory。全块归约最大值和分母，再让各线程分别更新一列输出。算完点积、改写权重、读完 V 之后各有一次同步，分别防止提前读分数、提前读权重和提前覆盖当前块的缓冲。

## 示例

把分数 `[0,0,ln 2]` 和 V 的一列 `[2,4,9]` 手动切成前二后一。第一块得到 `m=0, ℓ=2, o=3`。第二块将旧权重乘 `1/2`，新分母为 `2`，新输出为 `(1×3+9)/2=6`。

## 约束与对照

沿用 [FP32 布局和 PyTorch 对照](../01-naive/README.md)。末块只读有效的 K、V，空分数填 $-\infty$。每个 block 的共享空间为 `16 × (d+1)` 个 float。

[原论文算法 1](https://arxiv.org/abs/2205.14135) 外层遍历 KV 块，内层遍历 Q 块。本题把一条 Q 固定在一个 block 内，便于手写与检查。继续优化时，先问每块的除法能否移到最后，再问如何让多条 Q 复用同一份 K、V。
