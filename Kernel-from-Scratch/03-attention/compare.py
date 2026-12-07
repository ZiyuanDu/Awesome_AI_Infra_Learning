from pathlib import Path

import torch
from torch.utils.benchmark import Timer

from bench_attention import check, load_solver, reference


def time_us(fn):
    timing = Timer("fn()", globals={"fn": fn}).blocked_autorange(min_run_time=0.15)
    return timing.median * 1e6


if __name__ == "__main__":
    torch.manual_seed(0)
    root = Path(__file__).resolve().parent
    folders = {
        "V1": "02-flash-v1",
        "V2": "03-flash-v2",
        "V3": "04-flash-v3",
        "V4500": "07-blackwell-pro4500",
    }
    solvers = {
        name: load_solver(root / folder / "bench.py", "const float*", "const float*",
                          "const float*", "float*", "int", "int", "int")
        for name, folder in folders.items()
    }
    q, k, v = [torch.randn(r * 64 + 1, device="cuda")[1:].view(r, 64) for r in (5, 17, 17)]
    expected = reference(q.double(), k.double(), v.double())
    for solve in solvers.values():
        y = torch.full_like(q, float("nan"))
        solve(q, k, v, y, 5, 17, 64)
        check(y, expected)

    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), flush=True)
    print(f"{'M x N x d':>20}" + "".join(f"{name:>12}" for name in folders), flush=True)
    for m, n, d in [(1, 1, 1), (5, 17, 7), (9, 33, 65), (33, 17, 65), (17, 257, 128),
                    (65, 1025, 65), (512, 256, 64), (1024, 1024, 128), (256, 4096, 128)]:
        q, k, v = [torch.randn(r, d, device="cuda") for r in (m, n, n)]
        y = torch.full_like(q, float("nan"))
        expected = reference(q.double(), k.double(), v.double())
        times = []
        for solve in solvers.values():
            y.fill_(float("nan"))
            solve(q, k, v, y, m, n, d)
            check(y, expected)
            times.append(time_us(lambda: solve(q, k, v, y, m, n, d)))
        print(f"{f'{m} x {n} x {d}':>20}" + "".join(f"{t:9.2f} us" for t in times), flush=True)
    print("Correctness passed")
