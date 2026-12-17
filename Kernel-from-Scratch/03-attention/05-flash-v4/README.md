# FlashAttention V4 / 条件重缩放与 Tensor Core

**练习层级** [V3](../04-flash-v3/README.md) 的性能追问

## 接口

```cuda
void solve(const float* Q, const float* K, const float* V, float* output,
           int M, int N, int d);
template <typename T>  // half 或 __nv_bfloat16
void solve(const T* Q, const T* K, const T* V, T* output,
           int M, int N, int d);
```

`Q, output` 为 `(M,d)`，`K,V` 为 `(N,d)`。同一次调用的输入和输出类型一致。三种精度均用 FP32 累加并维护 Softmax 状态。

| 精度 | 支持的 d | PRO 4500 整块路径 | 计算指令 |
|---|---|---|---|
| FP32 | 1–128 | d=128，64 行 Q × 64 行 KV | `fmaf` |
| FP16 / BF16 | 64、128 | 128 行 Q × 64 行 KV | `mma.sync.m16n8k16` |

从 [solve.cu](solve.cu) 看入口，[config.cuh](config.cuh) 负责 SM 12.0 检测、KV 分段和边界。运行 `python 05-flash-v4/bench.py` 可分别对照同精度的 PyTorch 直写版与 SDPA。

## 面试写法

Softmax 对整行加减同一个常数不敏感。已读部分可以用任意合适的参考值 $b$ 表示。

$$
\ell=\sum_j e^{s_j-b},\qquad a=\sum_j e^{s_j-b}v_j,\qquad o=a/\ell
$$

[ConditionalRescale](solve.cu) 只在新块最大值超过 $b+4$ 时更新参考值。更新时用 $e^{b-b'}$ 同时修正 $\ell$ 和 $a$。若保留旧参考值，当前块也必须按旧参考值算指数。第一块从 $-\infty$ 开始，必定会更新。

阈值 4 以自然对数为单位，令单个权重最多约为 $e^4=54.6$。这是本题的取值。阈值过大可能让中间量溢出，过小会增加向量修正次数。分段时，合并公式里的 $m_s$ 也要用该段实际采用的参考值。

## 示例

前一块参考值为 2，新块最大值为 5。继续使用 2，新块最大权重为 $e^3$。下一块最大值升到 7，超过 `2+4`，历史分子和分母一起乘 $e^{-5}$，再加入新块。若跳过历史修正却把参考值偷偷更新到 5，新旧权重比例就会出错。

## RTX PRO 4500 的 FP32 快路径

[blackwell.cuh](blackwell.cuh) 针对本机 SM 12.0 调优。入口检查 `d=128`、`M≥256`、`N≥1024`、M 和 N 均为 64 的倍数，且 Q、K、V、输出按 16 字节对齐。需要每个 block 96 KiB 的动态共享内存。条件不满足时，继续使用原来的通用流水线。4090 D 使用通用路径。

### 从主循环读起

一个 block 的 8 个 warp 各算 8 行。先看 `forward` 的执行顺序，再读三个计算步骤。

1. `score_tile` 计算 $QK^T$。一个 lane 负责两个 key，8 行 Q 复用同一对 K。K 写入和读出都用 `key_col` 做相同的异或置换。
2. `softmax_tile` 维护参考值和分母，原地把分数变为未归一化权重。输出分子在换尺度时一起修正。
3. `apply_values` 计算 $PV$。分工由 key 切到输出列，每个 lane 累加 4 列。两次调用各处理 32 个 key，段尾才归约分母。

单段直接得到输出，多段写出分子、参考值和分母，交给 [merge_splits](../attention.cuh) 统一尺度并归一化。4K FP32 的五段选择、峰值估算和 Nsight Compute 采样见 [性能分析](../BENCHMARKS.md#pro-4500-的-v4-离上限有多远)。

### 为什么 96 KiB 能放下

Q、K、V 各占 `64 × 128 × 4 = 32 KiB`。Softmax 权重按两个半块消费，只复用已经读完的空间。

| 阶段 | 计算 | 同时搬运和复用 |
|---|---|---|
| `score_tile` | 一个 lane 用同一组 Q 算第 lane 和 lane+32 个 key 的点积 | 预取当前 V |
| 前 32 个 key 的 PV | 每次广播四行权重，复用同一组四列 V | K 前半区存权重，后半区预取下一块 K 的后 32 行 |
| 后 32 个 key 的 PV | 全块同步后，继续累加后半块 | V 前半区存权重，K 前半区预取下一块 K 的前 32 行 |

每个 warp 独占自己的权重区。写完后用 `__syncwarp()` 同步，再由所有 lane 读取相同地址，利用共享内存广播。覆盖 K、V 的某一半之前必须等整个 block 读完该区域。`wait_tile()` 还会等待异步拷贝完成。

### 为什么 4K 选择五段

[choose_segments](config.cuh) 根据当前设备的 SM 数和分块数量估算耗时。FP32 每段至少分到四个 KV 块，最多拆成 64 段，同时限制多段工作区大小。对每个候选段数，按「调度轮数 × 每段最多处理的块数」估算工作量，每轮额外计入半块开销。这是测量后选用的启发式公式。

本机有 82 个 SM。4096 条 query 分成 64 个块，拆五段后共 320 个 block，需要约 4 轮，每段最多处理 13 个 KV 块。只拆四段时，256 个 block 也要约 4 轮，每段却要处理 16 个 KV 块。五段工作区为 `4096 × 5 × (128+2) × 4` 字节，约 10.16 MiB。

## FP16 与 BF16 共用 Tensor Core

[tensor_core.cuh](tensor_core.cuh) 只在 `mma<T>` 和 `pack<T>` 中区分输入格式。数据连续、指针按 16 字节对齐，头维为 64 或 128。

- **整块路径**在 SM 12.0、M≥256、N≥1024 且 N 为 64 的倍数时启用。8 个 warp 复用 64 行 K/V，分段至少含两个 KV 块。末尾不足 128 行的 Q 屏蔽越界写回。
- **通用路径**每轮读取 32 行 K/V，处理短序列、KV 尾块和其他设备。共享此实现的 Causal 仍按每行可见范围掩码。

一个 warp 负责 16 行 Q。第一次 MMA 计算分数，四个相邻 lane 交换行最大值。若组内有行需要修正，整个 warp 一起执行，行分母在段尾归约。权重在第二次 MMA 前才舍入为输入精度，V 由 `ldmatrix.trans` 转置读取。多段的分子、参考值与分母都以 FP32 保存，合并后才转换为输出精度。

## 约束与对照

FP32 沿用 [通用约定](../01-naive/README.md)。各精度对照均将原始输入转为 FP64 计算参考输出，误差阈值见 [横评](../BENCHMARKS.md)。

[FlashAttention-4 作者说明](https://tridao.me/blog/2026/flash4/) 中还包含 B200 的 TMEM、专用修正 warpgroup 和指数计算优化。本题提取条件重缩放，在两张本地卡上提供可运行的 CUDA Core 和 Tensor Core 路径。[PTX 矩阵指令布局](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)
