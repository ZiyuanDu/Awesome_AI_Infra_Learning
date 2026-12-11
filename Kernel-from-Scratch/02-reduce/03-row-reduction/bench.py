
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver


CORRECTNESS_CASES = [
    (1, 1),
    (3, 31),
    (5, 128),
    (7, 129),
    (9, 257),
    (3, 4097),
]

BENCHMARK_CASES = [
    (4096, 32),
    (2048, 1024),
    (64, 32769),
]


def test_correctness(solve):
    for rows, cols in CORRECTNESS_CASES:
        x = torch.randn(rows, cols, device="cuda")

        sums = x.new_full((rows,), float("nan"))
        maxima = torch.empty_like(sums)

        solve(x, sums, maxima, rows, cols)

        torch.testing.assert_close(
            sums, x.sum(dim=1), rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            maxima, x.amax(dim=1), rtol=0, atol=0
        )

    print("Correctness passed")


def benchmark(solve):
    for rows, cols in BENCHMARK_CASES:
        x = torch.randn(rows, cols, device="cuda")
        sums = torch.empty(rows, device="cuda")
        maxima = torch.empty_like(sums)

        def reference():
            torch.sum(x, dim=1, out=sums)
            torch.amax(x, dim=1, out=maxima)

        compare_time(
            f"Row Reduction [{rows} x {cols}]",
            lambda: solve(x, sums, maxima, rows, cols),
            reference,
        )


if __name__ == "__main__":
    torch.manual_seed(0)

    solve = load_solver(
        __file__, "const float*", "float*", "float*", "int", "int"
    )

    test_correctness(solve)
    benchmark(solve)
