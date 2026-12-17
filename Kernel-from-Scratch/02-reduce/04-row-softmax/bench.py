from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver


if __name__ == "__main__":
    torch.manual_seed(0)
    solve = load_solver(__file__, "const float*", "float*", "int", "int")

    shapes = [
        (1, 1), (3, 31), (5, 128), (7, 129), (7, 256), (7, 257), (5, 2048), (3, 2049),
        (3, 4096), (3, 4097),
        (2, 16383), (2, 16384), (129, 16384), (64, 32769),
    ]
    for rows, cols in shapes:
        x = torch.empty(rows * cols + 1, device="cuda")[1:].view(rows, cols)
        x.normal_(mean=1000, std=5)
        y = torch.full_like(x, float("nan"))
        solve(x, y, rows, cols)
        torch.testing.assert_close(y, x.double().softmax(1).float(), rtol=3e-5, atol=2e-8)
        torch.testing.assert_close(y.sum(1), x.new_ones(rows))

    # 同偏移的输入和输出走向量写回。把最大值放在首尾，检查标量边界也参与归约。
    rows, cols = 4, 32769
    x = torch.zeros(rows * cols + 1, device="cuda")[1:].view(rows, cols)
    y = x.new_full((rows * cols + 1,), float("nan"))[1:].view_as(x)
    x[:, 0] = 12
    x[:, -1] = 13
    solve(x, y, rows, cols)
    torch.testing.assert_close(y, x.double().softmax(1).float(), rtol=3e-5, atol=2e-8)
    print("Correctness passed")

    for rows, cols in [(4096, 32), (2048, 1024), (64, 32769), (2048, 4096)]:
        x = torch.randn(rows, cols, device="cuda")
        y = torch.empty_like(x)
        compare_time(f"{rows} x {cols}", lambda: solve(x, y, rows, cols),
                     lambda: torch.softmax(x, 1, out=y))
