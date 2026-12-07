from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02-reduce"))
from bench_utils import compare_time, load_solver


def reference(q, k, v, causal=False):
    scores = q @ k.transpose(-1, -2) * (q.size(-1) ** -0.5)
    if causal:
        future = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    return scores.softmax(-1) @ v


def check(output, expected):
    torch.testing.assert_close(output, expected.float(), rtol=3e-4, atol=3e-5)


def bench_dense(file, causal=False):
    torch.manual_seed(0)
    dimensions = ("int", "int") if causal else ("int", "int", "int")
    solve = load_solver(file, "const float*", "const float*", "const float*", "float*", *dimensions)

    def inputs(m, n, d):
        return tuple(torch.randn(rows, d, device="cuda") for rows in (m, n, n))

    shapes = [(1, 1, 1), (5, 17, 7), (9, 33, 65), (17, 257, 128)]
    if Path(file).parent.name == "01-naive":
        shapes.append((513, 8192, 1))  # Crosses the bounded scores workspace.
    for m, n, d in shapes:
        if causal:
            n = m
        q, k, v = inputs(m, n, d)
        y = torch.full_like(q, float("nan"))
        shape = (m, d) if causal else (m, n, d)
        solve(q, k, v, y, *shape)
        check(y, reference(q.double(), k.double(), v.double(), causal))
    print("Correctness passed")

    for m, n, d in [(512, 256, 64), (1024, 1024, 128)]:
        if causal:
            n = m
        q, k, v = inputs(m, n, d)
        y = torch.empty_like(q)
        shape = (m, d) if causal else (m, n, d)
        compare_time(f"{m}x{n}x{d}", lambda: solve(q, k, v, y, *shape),
                     lambda: reference(q, k, v, causal))


def bench_paged(file):
    torch.manual_seed(0)
    solve = load_solver(file, "const float*", "const float*", "const float*", "const int*",
                        "const int*", "float*", "int", "int", "int", "int", "int")

    def case(lengths, heads, dim, page_size):
        batch = len(lengths)
        max_pages = (max(lengths) + page_size - 1) // page_size + 1
        physical_pages = sum((n + page_size - 1) // page_size for n in lengths)
        permutation = torch.randperm(physical_pages)
        table = torch.full((batch, max_pages), -1, dtype=torch.int32)
        expected = []
        start = 0
        q = torch.randn(batch, heads, dim, device="cuda")
        k = torch.randn(physical_pages + 1, page_size, heads, dim, device="cuda")
        v = torch.randn_like(k)
        k[-1].fill_(float("nan"))
        v[-1].fill_(float("nan"))
        for b, length in enumerate(lengths):
            pages = (length + page_size - 1) // page_size
            ids = permutation[start:start + pages]
            table[b, :pages] = ids
            ids = ids.cuda()
            dense_k = k.index_select(0, ids).flatten(0, 1)[:length].transpose(0, 1).double()
            dense_v = v.index_select(0, ids).flatten(0, 1)[:length].transpose(0, 1).double()
            expected.append(reference(q[b, :, None].double(), dense_k, dense_v).squeeze(1))
            start += pages
        output = torch.full_like(q, float("nan"))
        return (q, k, v, table.cuda(), torch.tensor(lengths, dtype=torch.int32, device="cuda"),
                output, batch, heads, dim, page_size, max_pages), torch.stack(expected)

    for lengths, heads, dim, page_size in [([1, 5, 17], 3, 4, 1),
                                           ([15, 16, 17, 37], 4, 68, 16),
                                           ([65, 257], 3, 256, 64),
                                           ([8192], 1, 32, 32)]:
        args, expected = case(lengths, heads, dim, page_size)
        solve(*args)
        check(args[5], expected)
    print("Correctness passed")

    args, expected = case([1024] * 8, 16, 64, 16)
    solve(*args)
    check(args[5], expected)
    from torch.utils.benchmark import Timer
    elapsed = Timer("solve(*args)", globals={"solve": solve, "args": args}).blocked_autorange().median
    print(f"8 sequences x 16 heads x 1024 tokens: {elapsed * 1e6:.2f} us")
