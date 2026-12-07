# Softmax

输入是一条长度为 N 的 FP32 向量，输出同形状的概率向量。先减最大值，再取指数和归一化。

$$
m=\max_i x_i,\qquad y_i=\frac{\exp(x_i-m)}{\sum_j\exp(x_j-m)}
$$

## 接口

```cuda
void solve(const float* input, float* output, int N);
```

指针指向同一 GPU 上的连续数组，输入值有限，`1 ≤ N ≤ 500000`。实现使用默认 CUDA stream。

## 面试写法

先讲一个 block 的实现。每线程把一部分元素读入寄存器，用 `block_max` 得到公共最大值，再用 `block_sum` 得到指数和。指数结果仍保存在寄存器中，归一化时直接写回。单块路径最多 512 个线程，每线程最多处理 16 个元素，限制每个 block 的寄存器用量。

向量太长时切成多个 tile。第一轮只写每个 tile 的最大值 $m_t$ 和相对最大值的指数和 $s_t$。第二轮用全局最大值 $m$ 把每个指数和换到同一尺度，再归一化各 tile。

$$
s=\sum_t s_t\exp(m_t-m)
$$

分块只需要保存两个浮点统计量。第二轮重读输入，省去整条中间指数向量的存储。按行版本见 [Row Softmax](../04-row-softmax/README.md)。 [在线归一化论文](https://arxiv.org/abs/1805.02867)

