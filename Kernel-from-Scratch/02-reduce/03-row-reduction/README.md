# Row-wise Reduction / 行求和与最大值

**来源：** 面试扩展练习；形状、接口和边界行为由本题明确约定。

**练习层级：** 基础

对矩阵每行同时输出和与最大值，为按行 Softmax、归一化建立基础。

$$
s_i=\sum_j X_{ij},\qquad m_i=\max_j X_{ij}
$$

## 接口

```cuda
void solve(const float* input, float* row_sum, float* row_max, int M, int N);
```

所有指针均指向 **GPU 设备内存**，由调用方分配；标量按值传入。除题面另有说明外，张量按给定形状行优先连续存储，输入和输出不别名。

| 参数 | 含义 |
|---|---|
| `input` | float32 输入，形状 (M, N)。 |
| `row_sum` | float32 输出，长度 M。 |
| `row_max` | float32 输出，长度 M。 |
| `M` | 行数。 |
| `N` | 每行列数。 |

## 示例

input=[[1,2,3],[-1,-2,-3]]，row_sum=[6,-6]，row_max=[3,-1]。

## 约束与对照

M,N≥1；输入有限。重点覆盖 N=1、非 32/256 整数倍，以及长行。

**PyTorch 对照：** `input.sum(dim=1)，input.amax(dim=1)。`

## 面试写法

先看同一轮读取。相邻 lane 读同一行中相邻的列，每个元素只读一次，同时更新线程自己的和与最大值。读完后，warp 用 shuffle 合并这两个统计量。即使行宽不足 32，没有读到元素的 lane 也会带着初值 `0` 和 `-∞` 参加归约。

- **短行（`N ≤ 128`）**：一个 warp 负责一行，每个 lane 最多读 4 个元素。归约后 lane 0 直接写回。一个 128 线程的 block 可以独立处理 4 行。
- **长行（`N > 128`）**：一个 block 负责一行。4 个 warp 各自把一对部分结果放进共享内存，整个 block 同步一次。第一个 warp 合并这 4 对结果，由 lane 0 写回。

128 是这份实现选用的分界。实际调优时，可以对同一组 `(M, N)` 分别计时两种 kernel，再按目标 GPU 和常见形状选择阈值。

前置练习见 [Reduction](../01-reduction/README.md)。
