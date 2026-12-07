# Reduction

**LeetGPU：** Medium · [Reduction](https://leetgpu.com/challenges/reduction)  

$$
\mathrm{out}=\sum_{i=0}^{N-1}x[i]
$$

例：`[1..8] → 36`，`[-2.5,1.5,-1,2] → 0`。

## 接口

```cuda
void solve(const float* input, float* output, int N);
```

所有指针参数均指向 **GPU 设备内存**；数组由调用方分配，尺寸参数和其他标量按值传入。

| 参数 | 含义 |
|---|---|
| `input` | 长度为 N 的只读 float 输入数组。 |
| `output` | 长度为 1 的 float 输出数组，保存所有输入元素的和。 |
| `N` | 输入元素个数。 |

`output` 是 **长度为 1** 的 device 标量。`1 ≤ N ≤ 1e8`，计时 `N=2^{22}`。和必须能放进 float。

## 面试写法

每个线程按整个 grid 的大小走步长循环，在寄存器里累加局部和。同一轮相邻线程访问相邻元素。用 `block_sum` 得到块和，再由各 block 的线程 0 各做一次 `atomicAdd`。启动 kernel 前在同一个 stream 将输出清零。

如果同地址的原子操作成为热点，第一阶段可以把块和写到独立地址，第二阶段再归约这些块和。两阶段需要临时缓冲，是否更快取决于输入规模和 GPU。
