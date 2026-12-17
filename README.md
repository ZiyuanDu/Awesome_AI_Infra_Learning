<p align="center">
  <img src="assets/kernel-mark.svg" width="72" height="72" alt="">
</p>

<h1 align="center">CUDA Kernel from Scratch</h1>

从向量加法到 FlashAttention，按模块练习 CUDA 算子。每道题的 `README.md` 说明接口与约束，`solve.cu` 提供实现或练习模板，已完成的题目可用 `bench.py` 对照 PyTorch 验证并计时。

## 练习目录

| 模块 | 练习内容 |
|---|---|
| [01 Element-wise](Kernel-from-Scratch/01-element-wise/README.md) | 向量化访存、激活函数、RoPE、反量化与 AdamW |
| [02 Reduce](Kernel-from-Scratch/02-reduce/README.md) | 块内归约、行归约、Softmax 与损失函数 |
| [03 Attention](Kernel-from-Scratch/03-attention/README.md) | Naive、FlashAttention V1–V4、Causal 与 Paged KV · [双卡实测](Kernel-from-Scratch/03-attention/BENCHMARKS.md) |
| [04 GEMM](Kernel-from-Scratch/04-gemm/README.md) | 矩阵乘、矩阵向量乘、低精度与融合计算 |
| [05 Indexing](Kernel-from-Scratch/05-indexing/README.md) | Gather、Scatter Add 与 Embedding |
| [06 Normalization](Kernel-from-Scratch/06-normalization/README.md) | LayerNorm、RMSNorm 与 BatchNorm |
| [07 Permute](Kernel-from-Scratch/07-permute/README.md) | 数组反转、矩阵转置与交错合并 |
| [08 Sort](Kernel-from-Scratch/08-sort/README.md) | Top-K、Top-p 采样与 MoE 路由 |

## 运行示例

准备好 NVIDIA GPU、CUDA Toolkit 和 CUDA 版 PyTorch 后，在仓库根目录运行以下命令。

```bash
python Kernel-from-Scratch/02-reduce/04-row-softmax/bench.py
python Kernel-from-Scratch/03-attention/compare.py --all
```

## 参考资料

- [LeetGPU 官方题库](https://github.com/AlphaGPU/leetgpu-challenges)
- [Triton 官方基础算子教程](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [FlashInfer 算子文档](https://docs.flashinfer.ai/)
