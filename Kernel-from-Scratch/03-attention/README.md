# Attention / 从按行 Softmax 到 FlashAttention

**[双卡性能图与重构前后实测](BENCHMARKS.md)** · [七路对比入口](compare.py) · [分页测试](bench_paged.py)

前五题练习单头前向，输入为 $Q\in\mathbb R^{M\times d}$、$K,V\in\mathbb R^{N\times d}$。每一行的输出都是 V 的加权平均。面试时可以先写 [Row Softmax](../02-reduce/04-row-softmax/README.md)，再把整行分数拆成若干块。

| 题目 | 面试时先写 | 继续优化时讲什么 | 主要代码 |
|---|---|---| --- |
| [01 Naive](01-naive/README.md) | 点积、按行 Softmax、加权和 | 分数矩阵的读写量与分批上限 | [三个 kernel](01-naive/solve.cu) |
| [02 FlashAttention V1](02-flash-v1/README.md) | 一个 block 一行，每块更新归一化输出 | 新最大值出现时如何保留旧贡献 | [flash_v1](02-flash-v1/solve.cu) |
| [03 FlashAttention V2](03-flash-v2/README.md) | 一个 warp 一行，最后才除分母 | 多行共享 KV，少量 query 时如何合并分段 | [split_q](03-flash-v2/split_q.cuh) |
| [04 FlashAttention V3](04-flash-v3/README.md) | 画出 K、V 的异步搬运时间线 | 两处同步分别保护什么，如何避免 bank 冲突 | [pipeline](04-flash-v3/pipeline.cuh) |
| [05 FlashAttention V4](05-flash-v4/README.md) | 写出保留旧参考值的条件 | PRO 4500 的 64×64 分块、FP16/BF16 Tensor Core 布局 | [精度分派](05-flash-v4/solve.cu) |
| [06 Causal](06-causal-attention/README.md) | 限制每行可见的 key 范围 | 整块跳过未来 KV，边界块逐行掩码 | [掩码](06-causal-attention/solve.cu) |
| [07 Paged KV](07-paged-kv-attention/README.md) | 从逻辑 token 查物理页 | 乱序物理页、变长请求、跨 block 合并 | [页表寻址](07-paged-kv-attention/solve.cu) |

## 从一行推导

假设已处理若干个 key，存着参考值 $m$、分母 $\ell$ 和未归一化的向量 $a$。先把旧状态换到新尺度，再把当前块合进去。

```text
m = -∞, l = 0, a = zeros(d)
for Kt, Vt in KV_tiles:
    s = q @ Kt.T / sqrt(d)
    next = max(m, max(s))
    keep = exp(m - next)
    p = exp(s - next)
    l = keep * l + sum(p)
    a = keep * a + p @ Vt
    m = next
return a / l
```

- **为什么分子和分母都乘 keep？** 旧权重以 $m$ 为原点。参考值改变后，两个量必须一起换尺度才能与新块相加。V1 每块都保存归一化结果，V2 把除法移到最后。
- **一行能交给多个 block 吗？** 每段独立输出 $(m_s,\ell_s,a_s)$。单段直接写结果，多段取 $m=\max_s m_s$，由 [merge_splits](attention.cuh) 对各段乘 $e^{m_s-m}$ 再求和、归一化。
- **长序列省了什么？** 融合省去 $M\times N$ 的分数矩阵。两次矩阵乘仍需约 $4MNd$ 次浮点运算。单步解码只有一条 query，常用 KV 分段增加并行度。

## 接口与范围

每题的 `README.md` 给出接口和推导，`solve.cu` 保留题目入口，`bench.py` 可单独运行。需要复用的 CUDA 实现放在首次引入它的题目下。V2 的按行实现也是通用头维的回退路径，V3 的流水线和 V4 的 Tensor Core 由 Causal 直接复用。

| 场景 | 输入与输出 | 允许的优化 |
|---|---|---|
| Dense 单头前向 | Q、O 为 `(M,d)`，K、V 为 `(N,d)` | 每条 Q 访问完整 KV，按 Q 或 KV 分块 |
| Causal 因果前向 | 四个矩阵均为 `(M,d)` | 第 i 行只保留前 i+1 个 key |
| Paged KV 单步解码 | Q、O 为 `(B,H,d)`，缓存按物理页存放 | 查页表读取有效 KV，一个请求的每个 head 只算一条 Q |

V1–V4 按论文中的前向优化思路组织，针对本地 RTX PRO 4500 和 4090 D 实现。FP32 支持头维 1–128。V3、V4、Causal 的异步路径使用 `d=64,128` 和 16 字节对齐的 K/V。V4 另有 FP16、BF16 Tensor Core 入口，Causal 支持 FP16。低精度入口要求所有指针按 16 字节对齐。Paged KV 使用 FP32，头维可到 256。各题不含反向和 dropout。

## 验证与计时

使用 CUDA 13.0 时，可在仓库根目录运行 [`./cuda13.sh`](../../cuda13.sh) 自动配置和验证。只跑本模块可用 `./cuda13.sh Kernel-from-Scratch/03-attention/compare.py --all`。

已有 CUDA 版 PyTorch 环境时，从仓库根目录执行以下命令。脚本使用当前设备的默认 stream，先以 FP64 校验，再用 CUDA events 计时。

```bash
cd Kernel-from-Scratch/03-attention
python 03-flash-v2/bench.py       # 单题
python compare.py                 # Dense 七路 FP32 横评，另测 FP16、BF16
python compare.py --all           # 加上 Causal 和 Paged KV
python compare.py --all --long    # 增加 8K、16K 前向与最长 128K 的分页解码
python 06-causal-attention/bench.py
python 07-paged-kv-attention/bench.py
```

复用 [Reduce 的编译入口](../02-reduce/bench_utils.py)。需要 CUDA 版 PyTorch、CUDA Toolkit 和支持当前 GPU 的编译器。默认优先使用 `clang++`，也可用 `CUDACXX`、`CUDA_HOME` 指定工具链。按 PCI 顺序选择单张卡，例如 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python compare.py --all --long`。

横评中的 **Eager** 是直接写出的 `(q @ k.T * scale).softmax(-1) @ v`，**SDPA** 是 PyTorch 的 `scaled_dot_product_attention`，**Naive** 是本仓库的三阶段 CUDA 实现。不同精度、掩码和缓存布局分表展示。完整计时口径、显存计算和双卡数据见 [BENCHMARKS.md](BENCHMARKS.md)。
