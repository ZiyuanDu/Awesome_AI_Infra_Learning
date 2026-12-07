# Attention / Flash v3 风格

接口、布局与 FP32 输入约束沿用 [V2](../03-flash-v2/README.md)。在 split-Q 基础上增加两块共享内存缓冲。warp 计算当前 KV tile 时，线程用 `cp.async` 把下一个 tile 搬进另一块缓冲。切换前等待异步拷贝完成，并让整个 block 同步。

16 字节对齐的 K/V 和 4 的整数倍头维使用异步路径，其他输入复用 V2 的标量加载。此版本展示搬运与计算重叠，使用 FP32 CUDA Core。FlashAttention-3 论文的 Hopper 实现还使用 TMA、异步 Tensor Core 指令和 warp specialization。 [FlashAttention-3 论文](https://arxiv.org/abs/2407.08608)
