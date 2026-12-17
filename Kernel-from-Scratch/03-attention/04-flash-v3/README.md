# FlashAttention V3 / 搬运与计算重叠

**练习层级** 从 [V2](../03-flash-v2/README.md) 继续追问内存等待

## 接口

```cuda
void solve(const float* Q, const float* K, const float* V, float* output,
           int M, int N, int d);
```

`Q, output` 为 `(M,d)`，`K,V` 为 `(N,d)`。输出仍为 $\mathrm{softmax}(QK^\top/\sqrt d)V$。

## 面试写法

先画出一个 block 的时间线，再写 [pipeline.cuh](pipeline.cuh)。K 和 V 各有一块独立的 shared memory。先预取第一块 K，循环中的两次 `wait_tile()` 分别保护两块缓冲。

| 时间段 | 发出的异步拷贝 | 同时执行的计算 | 下一次同步保证什么 |
|---|---|---|---|
| 起步 | 第 0 块 K | 把 Q 留在片上 | Q 和 K 可读 |
| 第 t 块的前半段 | 第 t 块 V | $QK_t^\top$ | V 可读，所有 warp 读完当前 K |
| 第 t 块的后半段 | 第 t+1 块 K | 在线 Softmax 和 $P_tV_t$ | 下一块 K 可读，所有 warp 读完当前 V |

`cp.async.wait_group 0` 等待当前线程发出的拷贝。`__syncthreads()` 让所有线程到达同一位置，随后才可读其他线程搬来的元素，或复用刚读完的区域。末轮省去预取下一块 K。

## 示例

`M=33, N=65, d=128` 时，单段内有三块 KV，最后一块只有一个有效 key。无效行用异步拷贝的零填充避免越界，分数还要置为 $-\infty$。如果只将 K 清零，零点积仍会给分母加上非零权重。

## 访存与分工

每个 lane 对应一个 key，一次读取 4 个 FP32，复用于该 warp 的多行 Q。直接按 `K[lane][i]` 读取时，行距为 64 或 128 个 float，相同列落入相同的 bank。读写都调用 `key_column`，采用 `i ^ ((lane % 8) * 4)` 置换列组，保留 16 字节对齐。计算 PV 时，lane 广播自己的权重，各线程连续读取 V 的不同列。

[pipeline.cuh](pipeline.cuh) 中的 `Rescale` 在每轮修正历史分子和分母。V4 的通用路径与它共用分块、分段和异步拷贝。[SM 12.0 专项](../05-flash-v4/README.md) 另有 64×64 的 FP32 实现。`d=128` 且每个 warp 处理 8 行时，Q、K、V 各占 16 KiB，一个 block 合计 48 KiB。增大分块会压缩能同时驻留的 block 数。

## 约束与对照

沿用 [FP32 约定与 PyTorch 对照](../01-naive/README.md)。异步路径要求 `d ∈ {64,128}` 且 K、V 的起始地址均按 16 字节对齐，其他输入走 V2。

[FlashAttention-3 论文](https://arxiv.org/abs/2407.08608) 还讨论 Hopper 上的 TMA、WGMMA、warp 专门分工以及矩阵乘与 Softmax 的重叠。本地实现用 `cp.async` 演示其中的搬运与计算重叠。
