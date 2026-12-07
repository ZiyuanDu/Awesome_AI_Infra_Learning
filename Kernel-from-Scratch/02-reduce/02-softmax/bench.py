from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver


if __name__ == "__main__":
    torch.manual_seed(0)
    solve = load_solver(__file__, "const float*", "float*", "int")
    boundaries = {(1 << power) + delta for power in range(5, 19) for delta in (-1, 0, 1)}
    sizes = sorted(boundaries | {1, 3, 24575, 24576, 24577, 500000})
    for n in sizes:
        for offset in range(4):
            x = torch.randn(n + 3, device="cuda")[offset:offset + n]
            expected = torch.softmax(x.double(), 0).float()
            for shift in range(4):
                storage = torch.full((n + 6,), -1234.0, device="cuda")
                y = storage[shift:shift + n]
                solve(x, y, n)
                torch.testing.assert_close(y, expected, rtol=3e-5, atol=2e-12)
                assert (storage[:shift] == -1234).all() and (storage[shift + n:] == -1234).all()
    print(f"Correctness: {16 * len(sizes)} checks passed")

    for n in [32, 1024, 4096, 8192, 16384, 16385, 24576, 24577, 65536, 500000]:
        x = torch.empty(n, device="cuda").uniform_(-10, 10)
        y = torch.empty_like(x)
        compare_time(f"N={n:,}", lambda: solve(x, y, n), lambda: torch.softmax(x, 0, out=y))
