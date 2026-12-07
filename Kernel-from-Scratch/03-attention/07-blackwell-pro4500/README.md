# Attention / RTX PRO 4500 Blackwell

接口和 FP32 输入约束沿用 [V2](../03-flash-v2/README.md)。一个 warp 仍负责一条 query，打分时分成四个 8-lane 组，同时计算四个 key。随后恢复整 warp 的在线 Softmax 和输出累加。

`d=64` 和 `d=128` 使用编译期特化。query 较少时复用 V1 的一个 block 一行路径，增加独立 block 数。其余形状由四个 warp 共享一块 KV tile。形状阈值根据本机测量选择。这版采用 CUDA Core FP32，便于和 V1–V3 保持相同精度。

在上一级目录运行 `python compare.py` 查看四版同场计时。 [NVIDIA Blackwell 调优指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/)
