# Categorical Cross Entropy / 分类交叉熵

**LeetGPU：** Medium · [官方题目与参考](https://github.com/AlphaGPU/leetgpu-challenges/tree/main/challenges/medium/25_categorical_cross_entropy_loss)

**练习层级：** 基础

输入为未归一化 logits 和整数类别标签，输出 batch 平均损失。

$$
loss=\frac1N\sum_i\left(\mathrm{LogSumExp}(logits_{i:})-logits_{i,label_i}\right)
$$

## 接口

```cuda
void solve(const float* logits, const int* true_labels, float* loss, int N, int C);
```

所有指针均指向 **GPU 设备内存**，由调用方分配；标量按值传入。除题面另有说明外，张量按给定形状行优先连续存储，输入和输出不别名。

| 参数 | 含义 |
|---|---|
| `logits` | float32 输入，形状 (N, C)；未归一化分数。 |
| `true_labels` | int32 标签，长度 N，每个值满足 0≤label<C。 |
| `loss` | float32 输出，长度 1，保存平均损失。 |
| `N` | 样本数。 |
| `C` | 类别数。 |

## 示例

两个样本均为 logits=[0,0]，标签分别为 0 和 1，loss=log(2)。

## 约束与对照

1≤N≤10000，2≤C≤1000，logits∈[-10,10]。标签上界必须严格小于 C。

**PyTorch 对照：** `torch.nn.functional.cross_entropy(logits, true_labels.long(), reduction='mean')`

## 面试写法

先看一个样本。设目标类别的分数为 `target_logit`，行最大值为 `row_max`，减去最大值后的指数和为 `exp_sum`。由负对数似然可得 `row_loss = (row_max - target_logit) + log(exp_sum)`。所以一行只需要两个统计量和一个目标类别分数，可以省去整张概率矩阵的写回。

1. **行内沿类别归约。** `reduce_logits` 中的 128 个线程合作处理一行。题目最多 1000 类，每线程缓存 8 个位置即可覆盖整行。越过行尾的位置填 `-∞`，在指数和中贡献零。
2. **跨行求 batch 平均。** `cross_entropy` 中每个 block 从自己的行号开始，按 `gridDim.x` 跨行。线程 0 按上式计算行损失，累加为 `block_loss_sum`，最后除以整个 batch 的样本数 `N`。

单个 block 直接写结果。多个 block 时，`solve` 先清零输出，每个 block 只做一次原子加。这样多次调用同一输出地址时，每次得到的都是当前 batch 的损失。

前置练习见 [Row Softmax](../04-row-softmax/README.md)。
