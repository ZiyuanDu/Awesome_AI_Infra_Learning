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

## CUDA 13.0 一键验证

在 Linux GPU 节点的仓库根目录运行。需要 NVIDIA 驱动、CUDA 13.0 Toolkit、兼容的 GCC/G++ 和计算能力 8.0 及以上的 GPU。默认使用 `/usr/local/cuda-13.0/bin/nvcc`，已设置的 `CUDA_HOME` 优先。

```bash
./cuda13.sh
```

脚本用 uv 创建独立的 `.venv-cu130`，安装 Python 3.12 和 [PyTorch 2.11.0 cu130](https://pytorch.org/get-started/previous-versions/#v2110)，然后用同一个 `nvcc` 编译并验证向量加法、行 Softmax 和七种 Attention 实现。首次运行需要联网下载依赖。若没有 uv，脚本会用 `python3 -m pip` 将 uv 安装到项目的 `.cache/uv`。无需激活环境，也不会修改 Shell 启动文件。

```bash
./cuda13.sh --setup                                      # 登录节点只准备依赖
CUDA_HOME=/opt/cuda-13.0 CUDA_VISIBLE_DEVICES=0 ./cuda13.sh  # 自定义路径和 GPU
./cuda13.sh Kernel-from-Scratch/03-attention/compare.py --all --long
```

## 使用已有环境

准备好 NVIDIA GPU、CUDA Toolkit 和 CUDA 版 PyTorch 后，在仓库根目录运行以下命令。

```bash
python Kernel-from-Scratch/02-reduce/04-row-softmax/bench.py
python Kernel-from-Scratch/03-attention/compare.py --all
```

## 参考资料

- [LeetGPU 官方题库](https://github.com/AlphaGPU/leetgpu-challenges)
- [Triton 官方基础算子教程](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [FlashInfer 算子文档](https://docs.flashinfer.ai/)
