# Naive Attention / 三步前向

**来源** [LeetGPU Softmax Attention](https://leetgpu.com/challenges/softmax-attention) · 基础

给定单头 Q、K、V，先计算每对 query 与 key 的相似度，再按行归一化，用概率加权求和 V。

$$
S_{ij}=q_i k_j^\top/\sqrt d,\quad
P_{ij}=\frac{\exp(S_{ij}-m_i)}{\sum_t\exp(S_{it}-m_i)},\quad
m_i=\max_j S_{ij},\quad O=PV
$$

## 接口

```cuda
void solve(const float* Q, const float* K, const float* V, float* output,
           int M, int N, int d);
```

| 参数 | 布局和含义 |
|---|---|
| `Q`、`output` | `(M, d)`，每条 query 对应一行输出 |
| `K`、`V` | `(N, d)`，相同的行号对应同一个 token |
| `M`、`N`、`d` | query 数、key 数、头维度 |

## 示例

`Q=[[1]]`、`K=[[0],[ln 3]]`、`V=[[2],[6]]`。概率是 `[1/4,3/4]`，输出 `[[5]]`。若两个 key 相同，输出变成 `[[4]]`。

## 约束与对照

`1 ≤ M,N ≤ 100000`，`1 ≤ d ≤ 128`。输入输出是 GPU 上连续的行优先 FP32 张量，互不别名。假定输入和中间计算在浮点表示范围内。V1–V4 共用这份约定。

PyTorch 对照为 `torch.softmax(q @ k.T / math.sqrt(d), dim=-1) @ v`。前置练习见 [Row Softmax](../../02-reduce/04-row-softmax/README.md)。

## 面试写法

1. `compute_scores` 用一个 warp 计算一个点积，沿 d 归约。只有 lane 0 写出分数。
2. `normalize_scores` 用一个 block 处理一整行。先求最大值，再原地改写为指数，最后除以指数和。
3. `apply_values` 用一个线程计算一列输出。相邻线程读取 V 同一行上的相邻列。

## 追问：分数矩阵放不下怎么办？

`M=N=100000` 时，仅 FP32 分数就需要 40 GB。按 query 分批，题目范围内用 16 MiB 缓冲区容纳 `floor(2^22 / N)` 行。若扩展到单行超过 16 MiB，就申请一整行的空间，保证循环每次至少前进一行。每行仍要将 N 个分数写入显存再读回。[V1](../02-flash-v1/README.md) 继续沿 key 分块，直接将分数用在输出更新中。
