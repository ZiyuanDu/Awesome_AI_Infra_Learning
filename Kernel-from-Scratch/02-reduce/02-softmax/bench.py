import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver

OFFSETS = range(4)
SENTINEL = -1234.0
BENCH_SIZES = (32, 1024, 4096, 8192, 8193, 16384, 16385, 24576, 24577, 65536, 500000)


def check_input(solve, x, storage):
    n = x.numel()
    expected = torch.softmax(x.double(), dim=0).float()
    for shift in OFFSETS:
        storage.fill_(SENTINEL)
        y = storage[shift:shift + n]
        solve(x, y, n)
        case = f"N={n}, input_offset={x.storage_offset()}, output_offset={shift}"
        torch.testing.assert_close(y, expected, rtol=3e-5, atol=2e-12, msg=lambda msg: f"{case}\n{msg}")
        guards_ok = (storage[:shift] == SENTINEL).all() & (storage[shift + n:] == SENTINEL).all()
        if not guards_ok:
            raise AssertionError(f"{case}: output guard overwritten")


def check_correctness(solve):
    boundaries = {2**p + d for p in range(5, 19) for d in (-1, 0, 1)}
    sizes = sorted(boundaries | {1, 3, 24575, 24576, 24577, 500000})
    for n in sizes:
        storage = torch.empty(n + 6, device="cuda", dtype=torch.float32)
        for offset in OFFSETS:
            x = torch.randn(n + 3, device="cuda", dtype=torch.float32)[offset:offset + n]
            check_input(solve, x, storage)
    print(f"Correctness: {len(sizes) * len(OFFSETS)**2} checks passed")


def benchmark(solve):
    for n in BENCH_SIZES:
        x = torch.empty(n, device="cuda", dtype=torch.float32).uniform_(-10, 10)
        y = torch.empty_like(x)
        compare_time(f"N={n:,}", lambda: solve(x, y, n), lambda: torch.softmax(x, 0, out=y))


if __name__ == "__main__":
    torch.manual_seed(0)
    solve = load_solver(__file__, "const float*", "float*", "int")
    check_correctness(solve)
    benchmark(solve)