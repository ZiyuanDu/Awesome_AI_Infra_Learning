from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver


if __name__ == "__main__":
    torch.manual_seed(0)
    solve = load_solver(__file__, "const float*", "float*", "int", "int")

    shapes = [
        (1, 1), (3, 31), (5, 128), (7, 129), (7, 257), (5, 2048), (3, 2049),
        (2, 16383), (2, 16384), (129, 16384),
    ]
    for rows, cols in shapes:
        x = torch.empty(rows * cols + 1, device="cuda")[1:].view(rows, cols)
        x.normal_(mean=1000, std=5)
        y = torch.full_like(x, float("nan"))
        solve(x, y, rows, cols)
        torch.testing.assert_close(y, x.double().softmax(1).float(), rtol=3e-5, atol=2e-8)
        torch.testing.assert_close(y.sum(1), x.new_ones(rows))
    print("Correctness passed")

    for rows, cols in [(4096, 32), (2048, 1024), (64, 32769), (2048, 4096)]:
        x = torch.randn(rows, cols, device="cuda")
        y = torch.empty_like(x)
        compare_time(f"{rows} x {cols}", lambda: solve(x, y, rows, cols),
                     lambda: torch.softmax(x, 1, out=y))
