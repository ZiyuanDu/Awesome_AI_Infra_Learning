# Attention / 注意力

从基础单头注意力到因果自注意力和分页 KV Cache 解码。

每题包含 `README.md`、`solve.cu` 和 `bench.py`。前置练习见各题题面。

| 题目 | 目录 | 层级 |
|---|---|---|
| Softmax Attention / Naive | [01-naive](01-naive/README.md) | 基础 |
| Softmax Attention / Flash v1 风格 | [02-flash-v1](02-flash-v1/README.md) | 基础 |
| Softmax Attention / Flash v2 | [03-flash-v2](03-flash-v2/README.md) | 基础 |
| Softmax Attention / Flash v3 风格 | [04-flash-v3](04-flash-v3/README.md) | 专项 |
| Causal Self-Attention / 因果自注意力 | [05-causal-attention](05-causal-attention/README.md) | 专项 |
| Paged KV-Cache Attention / 分页解码 | [06-paged-kv-attention](06-paged-kv-attention/README.md) | 专项 |
| RTX PRO 4500 Blackwell | [07-blackwell-pro4500](07-blackwell-pro4500/README.md) | 专项 |

## 面试阅读顺序

1. **Naive** 用三个 kernel 分别计算分数矩阵、逐行 Softmax 和加权求和。分数缓冲按 query 分批，最多 16 MiB。
2. **Flash v1 风格** 一个 block 负责一个 query，多个 warp 分担当前 KV tile 的打分。保存运行中的最大值、指数和与未归一化输出。
3. **Flash v2 风格** 每个 warp 负责一条 query，同一个 block 的 warp 共享 K/V tile。每条 query 独立完成在线归约，最后统一除以指数和。少 query、长 KV 时分段并行，然后合并局部状态。
4. **Causal 与 Paged KV** 分别改变有效 key 范围和 K/V 寻址。因果路径保留对角线，分页路径只读取有效 token 对应的页。

在线更新时，新最大值为 $m'$，先用 $\exp(m-m')$ 将此前的指数和与输出累加值换到新尺度，再累加当前 tile。两个 Flash 题是 FP32 CUDA 教学实现，展示数据流和 warp 分工。 [FlashAttention-2 论文](https://arxiv.org/abs/2307.08691)

## 在 H100 上验证

在任一题目目录运行 `python bench.py`。脚本按当前 GPU 选择编译架构，在 H100 上为 `sm_90`。每题先与 PyTorch FP64 参考比对，再计时。分页测试包含打乱的物理页、未使用的页、无效页表尾部和跨页长度。

benchmark 复用 Reduce 的构建工具。可用 `CUDACXX=nvcc` 指定 NVCC，用 `CUDA_HOME` 指定 CUDA Toolkit。

## 四版对比

在本目录运行 `python compare.py`。脚本在当前 GPU 上编译 V1、V2、V3 和 V4500，共享同一组 FP32 输入与输出缓冲，先对照 FP64 结果，再报告同步调用耗时的中位数（含 Python 调用开销）。

V3 展示异步预取和双缓冲，V4500 展示 warp 内多 key 并行与头维度特化。两者均为 FP32 CUDA Core 实现。RTX PRO 4500 的计算能力是 12.0，编译目标为 `sm_120`。 [NVIDIA GPU 计算能力](https://developer.nvidia.com/cuda/gpus)
