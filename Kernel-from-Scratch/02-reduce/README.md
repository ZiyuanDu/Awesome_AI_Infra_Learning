# Reduce / 归约

| 题目 | 面试时先写 | 继续优化时讲什么 |
|---|---|---|
| [01 Reduction](01-reduction/README.md) | 每线程累加，块内求和，每块一次原子加 | 合并访存、调整 block 数、两阶段归约 |
| [02 Softmax](02-softmax/README.md) | 求最大值、求指数和、归一化 | 寄存器缓存、长向量的分块统计 |
| [03 Row Reduction](03-row-reduction/README.md) | 每行独立求和与最大值 | 一次读取算两个统计量，短行用一个 warp |
| [04 Row Softmax](04-row-softmax/README.md) | 一维 Softmax 的追问，一个 block 处理一行 | 缓存局部值，减少输入读取 |
| [05 Cross Entropy](05-cross-entropy/README.md) | 计算每行的稳定损失，再对 batch 求均值 | 融合行统计与标签读取，减少显存访问和原子操作 |
| [06 MSE](06-mse/README.md) | 把平方差直接送进全局求和 | 不物化平方差，检查带宽和加载效率 |

## 共同的块内写法

[reduce.cuh](reduce.cuh) 提供 `warp_sum`、`warp_max`、`block_sum` 和 `block_max`。求和用 `0` 填充尾部，求最大值用 `-∞`。同一 warp 的全部 lane 要参加 warp shuffle。调用 block 版本时，一维 block 的线程数是 32 的整数倍，全部线程按同一顺序调用。

1. 每个 warp 用 shuffle 合并寄存器里的局部值，lane 0 将结果写到 shared memory。
2. 第一次同步后，warp 0 合并所有 warp 的结果。只需一个 warp 的 block 可以直接返回。
3. 第二次同步把块结果广播给所有线程。只有线程 0 需要结果时，可以用一次同步的专用版本。

全局 Reduce 的多个 block 更新同一个标量，启动前清零，再每块做一次 `atomicAdd`。按行归约时，每行只有一个写入者，直接覆盖结果。FP32 累加的结果可能随归约顺序产生舍入差异。 [CUDA shuffle 和同步规则](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions)

## 验证与计时

每题的 `bench.py` 都先用 PyTorch 验证边界值，再计时。计时包含 Python 调用开销。Row Reduction 对比 PyTorch 的两次独立归约，Cross Entropy 和 MSE 对比对应的 PyTorch 前向函数。CUDA 实现使用当前设备的默认 stream。

从仓库根目录运行：

```bash
python Kernel-from-Scratch/02-reduce/03-row-reduction/bench.py
```

实验需要装有 CUDA 的 PyTorch 和 CUDA Toolkit。benchmark 优先使用 PATH 中的 `clang++`，找不到时使用 `nvcc`。可以用 `CUDACXX` 显式指定支持 CUDA 的编译器，工具链不在默认位置时可设置 `CUDA_HOME`。

附加练习见 [Prefix Sum](../../Kernel-Reference/02_reduce/03_prefix_sum/solve.cu) 和 [Dot Product](../../Kernel-Reference/02_reduce/04_dot_product/solve.cu)。前者保留元素顺序，后者把乘法直接融合进全局求和。
