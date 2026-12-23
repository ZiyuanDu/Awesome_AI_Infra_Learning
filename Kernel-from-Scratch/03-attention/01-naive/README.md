# Naive Attention（单头缩放点积注意力）

给你一个 $M \times d$ 的查询矩阵 $Q$，以及大小均为 $N \times d$ 的键矩阵 $K$ 和值矩阵 $V$。$K$ 和 $V$ 的第 $j$ 行组成一个键值对。

请在 GPU 上计算单头缩放点积注意力，并将 $M \times d$ 的结果矩阵 $O$ 写入 `output`。每个查询均可访问全部 $N$ 个键值对。

$$
O = \operatorname{softmax}_{\mathrm{row}}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

**注意力分数** $S_{ij}$ 是第 $i$ 个查询与第 $j$ 个键的缩放点积。

$$
S = \frac{QK^\top}{\sqrt{d}},
\qquad S_{ij} = \frac{1}{\sqrt{d}}\sum_{r=1}^{d} Q_{ir}K_{jr}
$$

对 $S$ 的每一行独立计算 Softmax，得到**注意力权重** $P$。令 $m_i = \max_{1 \le t \le N} S_{it}$ 表示第 $i$ 行的最大值。

$$
P = \operatorname{softmax}_{\mathrm{row}}(S),
\qquad P_{ij} = \frac{\exp(S_{ij}-m_i)}
{\displaystyle\sum_{t=1}^{N}\exp(S_{it}-m_i)}
$$

用 $P$ 的第 $i$ 行对 $V$ 的各行加权求和，得到**输出矩阵** $O$ 的第 $i$ 行。

$$
O = PV, \qquad O_{ic} = \sum_{j=1}^{N} P_{ij}V_{jc}
$$

其中 $S$ 和 $P$ 的大小均为 $M \times N$，$1 \le i \le M$，$1 \le j \le N$，$1 \le c \le d$。

## 接口

```cuda
void solve(const float* Q, const float* K, const float* V, float* output,
           int M, int N, int d);
```

`M` 为查询数，`N` 为键值对数，`d` 为每个向量的维度。所有矩阵均由调用方在 GPU 上分配，按行优先连续存储，数据类型为 FP32，内存区域互不重叠。

## 示意图

<p align="center">
  <img src="assets/self-attention-output.png" width="480" alt="第一个查询与两个键的点积为 112 和 96，除以 8 后按行计算 Softmax，得到权重 0.88 和 0.12，再对两个值向量加权求和。">
</p>

图中 $d_k = d = 64$，第一个查询的分数为 $[112/8, 96/8] = [14, 12]$。输出矩阵 $O$ 的第一行是 $z_1 \approx 0.88v_1 + 0.12v_2$。

## 示例 1

```text
输入：M = 2, N = 2, d = 2
      Q = [[1, 0], [0, 1]]
      K = [[1, 0], [0, 1]]
      V = [[1, 2], [2, 1]]
输出：[[1.330238, 1.669762], [1.669762, 1.330238]]
```

**解释** 第一个查询的分数为 $[1/\sqrt{2}, 0]$，权重约为 $[0.669762, 0.330238]$。第二个查询的两个权重恰好对调。

## 示例 2

```text
输入：M = 1, N = 3, d = 2
      Q = [[1, 1]]
      K = [[2, 0], [1, 1], [0, 2]]
      V = [[2, 10], [4, 4], [6, 1]]
输出：[[4, 5]]
```

**解释** 三个分数均为 $\sqrt{2}$，所以每个权重都是 $1/3$。对 $V$ 的三行取平均，得到 $[4, 5]$。

## 提示

$1 \le M, N \le 10^5$，$1 \le d \le 128$。输入和中间计算结果均在 FP32 的表示范围内。

[LeetGPU 原题](https://leetgpu.com/challenges/softmax-attention) | [PyTorch 对照](../bench_attention.py#L14-L20) | [按行 Softmax](../../02-reduce/04-row-softmax/README.md)
