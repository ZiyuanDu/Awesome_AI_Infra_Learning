"""Paged KV 的输入、乱序物理页验证和单步解码横评。"""
from functools import partial

import torch

from bench_attention import check, eager, load_solver, measure, sdpa


def make_case(lengths, heads, dim, page_size):
    batch = len(lengths)
    counts = [(n + page_size - 1) // page_size for n in lengths]
    max_pages = max(counts) + 1
    table = torch.full((batch, max_pages), -1, dtype=torch.int32)
    ids = torch.randperm(sum(counts))
    q = torch.randn(batch, heads, dim, device="cuda")
    shape = (sum(counts) + 1, page_size, heads, dim)
    k, v = [torch.full(shape, torch.nan, device="cuda") for _ in range(2)]

    # 先在逻辑顺序下算 FP64 答案，再把 KV 打散。尾页空槽和未引用页保留 NaN。
    expected = []
    start = 0
    for b, (n, pages) in enumerate(zip(lengths, counts)):
        physical = ids[start:start + pages]
        table[b, :pages] = physical
        start += pages
        dense = [torch.randn(n, heads, dim, device="cuda") for _ in range(2)]
        key, value = (x.transpose(0, 1).double() for x in dense)
        expected.append(eager(q[b, :, None].double(), key, value).squeeze(1))
        slots = torch.arange(n, device="cuda")
        dest = physical.cuda()[slots // page_size] * page_size + slots % page_size
        for cache, x in zip((k, v), dense):
            cache.flatten(0, 1).index_copy_(0, dest, x)

    args = (q, k, v, table.cuda(), torch.tensor(lengths, dtype=torch.int32, device="cuda"),
            torch.full_like(q, torch.nan), batch, heads, dim, page_size, max_pages)
    return args, torch.stack(expected)


def paged_solver(file):
    return load_solver(file, "const float*", "const float*", "const float*", "const int*",
                       "const int*", "float*", "int", "int", "int", "int", "int")


def compare_paged(solve, batch, heads, n, d, page_size=16):
    args, expected = make_case([n] * batch, heads, d, page_size)
    q, k, v, table, _, output = args[:6]
    query = q.unsqueeze(2)
    ids = table[:, :(n + page_size - 1) // page_size]

    def gather(cache):
        pages = cache.index_select(0, ids.reshape(-1))
        return pages.view(batch, -1, heads, d)[:, :n].transpose(1, 2)

    # 前两项从分页缓存出发。Dense SDPA 单独给出 KV 已按逻辑顺序排好时的成本。
    functions = {
        "Gather+Eager": lambda: eager(query, gather(k), gather(v)),
        "Gather+SDPA": lambda: sdpa(query, gather(k), gather(v)),
        "Dense SDPA": partial(sdpa, query, gather(k), gather(v)),
        "Paged KV": partial(solve, *args),
    }
    for fn in functions.values():
        result = fn()
        check(output if result is None else result.squeeze(2), expected)
    times = measure(functions, repeats=5 if n >= 8192 else 30)
    shape = f"{batch} x {heads} x {n} x {d}"
    print(f"{shape:>25}" + "".join(f"{t:15.2f}" for t in times.values()), flush=True)


def bench_paged(file, long=False):
    torch.manual_seed(0)
    solve = paged_solver(file)
    # 变长请求、跨页、空段和通用头维。短 KV 用于覆盖不分段的直接写回。
    cases = [
        ([1, 5, 17], 3, 4, 1),
        ([15, 16, 17, 37], 4, 68, 16),
        ([65, 257], 3, 256, 64),
        ([8192], 1, 32, 32),
        ([1, 31, 513, 8193], 2, 128, 16),
        ([3, 1025], 5, 64, 8),
    ]
    for lengths, heads, dim, size in cases:
        args, expected = make_case(lengths, heads, dim, size)
        output = args[5]
        solve(*args)
        check(output, expected)
    print("\nPaged KV FP32 (us), correctness passed")
    print(f"{'B x H x N x d':>25}{'Gather+Eager':>15}{'Gather+SDPA':>15}{'Dense SDPA':>15}{'Paged KV':>15}")
    shapes = [(8, 16, 256, 128), (8, 16, 1024, 64), (1, 1, 8192, 128), (4, 8, 8192, 128)]
    if long:
        shapes += [(1, 8, 32768, 64), (1, 1, 65536, 128), (1, 4, 131072, 128)]
    for shape in shapes:
        compare_paged(solve, *shape)
