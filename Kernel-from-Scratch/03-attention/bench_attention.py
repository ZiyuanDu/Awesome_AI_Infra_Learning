"""单头前向共用的 PyTorch 对照、边界校验和 CUDA events 计时。"""
from functools import partial
from pathlib import Path
from statistics import median
import sys

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02-reduce"))
from bench_utils import load_solver


def eager(q, k, v, causal=False, first_row=0):
    """直接写出的 PyTorch 前向，first_row 仅用于分块校验。"""
    scores = q @ k.transpose(-1, -2) * (q.size(-1) ** -0.5)
    if causal:
        future = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(first_row + 1)
        scores = scores.masked_fill(future, float("-inf"))
    return scores.softmax(-1) @ v


def reference(q, k, v, causal=False):
    # 只分 Q 行，保留全量 K/V。FP64 每个分数块最多 32 MiB。
    q, k, v = q.double(), k.double(), v.double()
    rows = max(1, (1 << 22) // k.size(0))
    return torch.cat([eager(q[i:i + rows], k, v, causal, i) for i in range(0, len(q), rows)])


def check(output, expected, *, explicit_eager=False):
    # 直写版还要舍入分数、缩放结果和概率。BF16 比 FP16 少 3 位尾数。
    if output.dtype == torch.bfloat16:
        rtol, atol = 1.6e-2, 1.6e-2 if explicit_eager else 4e-3
    elif output.dtype == torch.float16:
        rtol, atol = 2e-3, 2e-3 if explicit_eager else 5e-4
    else:
        rtol, atol = 3e-4, 3e-5
    torch.testing.assert_close(output.float(), expected.float(), rtol=rtol, atol=atol)


def dense_solver(file, dtype=torch.float32, causal=False):
    kind = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "__nv_bfloat16"}[dtype]
    dims = ("int", "int") if causal else ("int", "int", "int")
    return load_solver(file, *[f"const {kind}*"] * 3, f"{kind}*", *dims)


def inputs(m, n, d, dtype=torch.float32, offset=0):
    return tuple(torch.randn(r * d + offset, device="cuda", dtype=dtype)[offset:].view(r, d)
                 for r in (m, n, n))


def verify(solvers, dtype, causal):
    shapes = [(1, 1, 64), (17, 31, 128), (31, 32, 64), (33, 33, 128),
              (129, 257, 64), (65, 1025, 128), (1, 8192, 128), (257, 513, 64)]
    if causal:
        shapes += [(513, 513, 128), (1025, 1025, 64)]
    if dtype == torch.float32:
        shapes += [(1, 1, 1), (5, 17, 7), (9, 33, 65), (65, 1025, 65)]
        if "Naive" in solvers:
            shapes.append((513, 8192, 1))  # 跨过 16 MiB 分数缓冲区。

    def validate(q, k, v, output_offset=0):
        m, d = q.shape
        shape = (m, d) if causal else (m, k.size(0), d)
        expected = reference(q, k, v, causal)
        for name, solve in solvers.items():
            y = q.new_full((q.numel() + output_offset,), float("nan"))[output_offset:].view_as(q)
            solve(q, k, v, y, *shape)
            try:
                check(y, expected)
            except AssertionError as error:
                raise AssertionError(f"{name} {dtype} {shape}") from error

    for m, n, d in shapes:
        validate(*inputs(m, m if causal else n, d, dtype))
    if dtype == torch.float32:
        validate(*inputs(5, 5 if causal else 17, 64, offset=1))

    if "Naive" in solvers:
        # 一行就超过常规工作区时，分批仍须前进。仅运行 Naive。
        n = (1 << 22) + 1
        q = torch.zeros(1, 1, device="cuda")
        k = torch.zeros(n, 1, device="cuda")
        v = torch.ones_like(k)
        y = torch.full_like(q, torch.nan)
        solvers["Naive"](q, k, v, y, 1, n, 1)
        torch.testing.assert_close(y, torch.ones_like(q))

    if not causal and "V4" in solvers:
        verify_v4(validate, dtype)

    # 第一块的分数全为负，随后小幅上升，最后一个 key 触发大幅换尺度。
    q, k, v = inputs(97, 97, 64, dtype)
    q.zero_()
    q[:, 0] = 8
    k[:, 0] = -100
    k[32:64, 0] = -98
    k[64:96, 0] = -97
    k[-1, 0] = -92
    validate(q, k, v)
    k[-1, 0] = 100
    validate(q, k, v)
    q.zero_()  # 等分数时输出为 V 的均值，尾块补零不能改变分母。
    validate(q, k, v)
    print(f"Correctness passed ({dtype})", flush=True)


def verify_v4(validate, dtype):
    if dtype != torch.float32:
        # SM120 的整块 KV、末尾不满 128 行的 Q，以及需通用掩码的 KV 尾块。
        validate(*inputs(257, 1024, 64, dtype))
        validate(*inputs(257, 1089, 128, dtype))
        q, k, v = inputs(257, 1088, 128, dtype)
        validate(q, k, v)
        # 让同一段的相邻 KV 块分别保留、更新旧参考值。
        q.zero_()
        q[:, 0] = 8
        k[:, 0] = -16
        k[64, 0], k[192, 0] = -14, -4
        validate(q, k, v)
    else:
        # SM 12.0 快路径拆分 17 个 KV 块。非对齐指针和非整块形状应回退。
        q, k, v = inputs(320, 1088, 128)
        validate(q, k, v)
        misaligned_q = torch.empty(q.numel() + 1, device=q.device)[1:].view_as(q)
        validate(misaligned_q.copy_(q), k, v)
        validate(q, k, v, output_offset=1)
        validate(q[:-1], k[:-1], v[:-1])
        q.zero_()
        q[:, 0] = 1
        k[:, 0] = -1024
        validate(q, k, v)
        k[255, 0], k[-1, 0] = -960, -952
        validate(q, k, v)


def measure(functions, repeats):
    """每轮轮换执行顺序，取 9 轮平均单次耗时的中位数，单位为 µs。"""
    samples = {name: [] for name in functions}
    for fn in functions.values():
        for _ in range(min(repeats, 10)):
            fn()
    names = list(functions)
    for _ in range(9):
        for name in names:
            fn = functions[name]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            samples[name].append((start, end))
        names = names[1:] + names[:1]
    # 整轮只同步一次，避免每个计时边界都迫使异步分配器归还空闲页。
    torch.cuda.synchronize()
    return {name: median(a.elapsed_time(b) * 1000 / repeats for a, b in events)
            for name, events in samples.items()}


DENSE = [(512, 256, 64), (1024, 1024, 64), (1024, 1024, 128), (256, 4096, 128),
         (2048, 2048, 128), (4096, 4096, 128), (1, 8192, 128)]
CAUSAL = [(m, m, d) for m, d in [(512, 64), (1024, 128), (2048, 128), (4096, 128)]]


def time_dense(solvers, m, n, d, dtype, causal):
    q, k, v = inputs(m, n, d, dtype)
    expected = reference(q, k, v, causal)
    shape = (m, d) if causal else (m, n, d)
    y = torch.empty_like(q)
    functions = {
        "Eager": partial(eager, q, k, v, causal),
        "SDPA": partial(sdpa, q[None, None], k[None, None], v[None, None], is_causal=causal),
    }
    for name, solve in solvers.items():
        functions[name] = partial(solve, q, k, v, y, *shape)

    # 同一行使用完全相同的输入。计时前逐个验证，包括两个 PyTorch 对照。
    for name in list(functions):
        y.fill_(float("nan"))
        try:
            result = functions[name]()
            actual = y if result is None else result.reshape_as(y)
            check(actual, expected, explicit_eager=name == "Eager")
        except torch.cuda.OutOfMemoryError:
            if name in solvers:
                raise
            del functions[name]
            print(f"{name} {shape} skipped (CUDA OOM)", flush=True)
        except AssertionError as error:
            raise AssertionError(f"{name} {dtype} {shape}") from error

    repeats = 30
    if m * n >= 2048**2:
        repeats = 5
    if m * n >= 8192**2:
        repeats = 1
    return measure(functions, repeats)


def compare_dense(files, dtype=torch.float32, causal=False, long=False):
    torch.manual_seed(0)
    solvers = {name: dense_solver(path, dtype, causal) for name, path in files.items()}
    print("\nCausal" if causal else "\nDense", dtype, "(us)", flush=True)
    verify(solvers, dtype, causal)
    shapes = list(CAUSAL if causal else DENSE)
    if long:
        shapes.extend([(8192, 8192, 128), (16384, 16384, 128)])
        if not causal:
            shapes.append((1, 65536, 128))

    names = ["Eager", "SDPA", *solvers]
    throughput = "  V4 TFLOP/s" if "V4" in files else ""
    print(f"{'M x N x d':>20}" + "".join(f"{name:>12}" for name in names) + "  Score MiB" + throughput)
    for m, n, d in shapes:
        times = time_dense(solvers, m, n, d, dtype, causal)
        cells = "".join(f"{times[name]:12.2f}" if name in times else f"{'OOM':>12}" for name in names)
        score_mib = m * n * dtype.itemsize / 2**20
        rate = f"{4 * m * n * d / times['V4'] / 1e6:12.2f}" if "V4" in files else ""
        shape = f"{m} x {n} x {d}"
        print(f"{shape:>20}{cells}{score_mib:11.2f}{rate}", flush=True)
