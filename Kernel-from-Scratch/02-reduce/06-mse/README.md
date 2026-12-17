# Mean Squared Error / 均方误差

**LeetGPU：** Medium · [官方题目与参考](https://github.com/AlphaGPU/leetgpu-challenges/tree/main/challenges/medium/27_mean_squared_error)

**练习层级：** 基础

融合逐点平方差和全局平均。

$$
mse=\frac1N\sum_i(predictions_i-targets_i)^2
$$

## 接口

```cuda
void solve(const float* predictions, const float* targets, float* mse, int N);
```

所有指针均指向 **GPU 设备内存**，由调用方分配；标量按值传入。除题面另有说明外，张量按给定形状行优先连续存储，输入和输出不别名。

| 参数 | 含义 |
|---|---|
| `predictions` | float32 预测值，长度 N。 |
| `targets` | float32 目标值，长度 N。 |
| `mse` | float32 输出，长度 1。 |
| `N` | 元素个数。 |

## 示例

predictions=[1,3]，targets=[0,1]，mse=2.5。

## 约束与对照

1≤N≤1e8；输入值在 [-1000,1000]。官方计时 N=50000000。

**PyTorch 对照：** `torch.nn.functional.mse_loss(predictions, targets)`

## 面试写法

1. **每个线程累加自己的平方差。** 从全局线程编号 `first` 开始，按整个 grid 的线程数 `stride` 遍历元素。每次读取一对预测值和目标值，用 `fmaf(error, error, thread_sum)` 把平方差直接累加到寄存器。两组输入各读一次。
2. **每个 block 合并一次。** 所有线程调用 `block_sum(thread_sum)` 得到本块的平方和 `block_sum_sq`。线程 0 用它除以总元素数 `N`，得到该块对最终均值的贡献。
3. **合并为一个标量。** 单个 block 直接写回。多个 block 时，`solve` 先清零输出，再由每个 block 原子加一次。整个过程只需要一个输出标量。

例如 `N = 257`、每块 256 个线程时，第一个 block 处理 256 个元素，第二个只处理 1 个。两块的平方和都除以 257，再相加即为全局均值。这也是代码里 `contribution` 的含义。

前置练习见 [Reduction](../01-reduction/README.md)。
