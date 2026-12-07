from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver


if __name__ == "__main__":
    torch.manual_seed(0)
    solve = load_solver(__file__, "const float*", "float*", "float*", "int", "int")

    for rows, cols in [(1, 1), (3, 31), (5, 128), (7, 129), (9, 257), (3, 4097)]:
        x = torch.empty(rows * cols + 1, device="cuda")[1:].view(rows, cols).uniform_(-5, 0)
        sums = x.new_full((rows,), float("nan"))
        maxima = torch.empty_like(sums)
        solve(x, sums, maxima, rows, cols)
        torch.testing.assert_close(sums, x.double().sum(1).float())
        torch.testing.assert_close(maxima, x.amax(1), rtol=0, atol=0)
    print("Correctness passed")

    for rows, cols in [(4096, 32), (2048, 1024), (64, 32769)]:
        x = torch.randn(rows, cols, device="cuda")
        sums, maxima = x.new_empty(rows), x.new_empty(rows)

        def reference():
            torch.sum(x, 1, out=sums)
            torch.amax(x, 1, out=maxima)

        compare_time(f"{rows} x {cols}", lambda: solve(x, sums, maxima, rows, cols), reference)
