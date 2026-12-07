# Row-wise Softmax / 按行 Softmax

**来源：** 面试扩展练习；形状、接口和边界行为由本题明确约定。

**练习层级：** 一维 Softmax 的面试追问

将一维 Softmax 应用于矩阵的每一行。每行分别计算最大值和指数和。

$$
m_i=\max_jX_{ij},\qquad Y_{ij}=\frac{\exp(X_{ij}-m_i)}{\sum_k\exp(X_{ik}-m_i)}
$$

## 接口

```cuda
void solve(const float* input, float* output, int M, int N);
```

所有指针均指向 **GPU 设备内存**，由调用方分配；标量按值传入。除题面另有说明外，张量按给定形状行优先连续存储，输入和输出不别名。

| 参数 | 含义 |
|---|---|
| `input` | float32 输入，形状 (M, N)。 |
| `output` | float32 输出，形状 (M, N)。 |
| `M` | 行数。 |
| `N` | 每行归一化的元素个数。 |

## 示例

input=[[0,0],[1,1]]，output=[[0.5,0.5],[0.5,0.5]]。

## 约束与对照

M,N≥1，输入有限。每行独立使用减最大值的稳定计算。

**PyTorch 对照：** `torch.softmax(input, dim=1)`

## 面试写法

用 `blockIdx.x` 选行，一个 block 完成该行的三步计算。先求最大值，再求减最大值后的指数和，最后归一化写回。每线程按 `blockDim.x` 跨列，同一轮的相邻线程读相邻地址。

这道追问考的是如何把归约范围限定在一行。公式和一维 Softmax 相同，变化在于行索引和 block 的分工。这个版本读输入三遍。行能放进寄存器时，可以缓存局部值，将输入读取减为一遍。

前置练习见 [Row Reduction](../03-row-reduction/README.md) 和 [Softmax](../02-softmax/README.md)。 [融合 Softmax 访存分析](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
