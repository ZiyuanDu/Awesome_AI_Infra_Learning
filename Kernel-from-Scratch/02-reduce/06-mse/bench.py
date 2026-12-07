from pathlib import Path
import sys

import torch
from torch.nn.functional import mse_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver


if __name__ == "__main__":
    torch.manual_seed(0)
    solve = load_solver(__file__, "const float*", "const float*", "float*", "int")

    for n in [1, 3, 255, 256, 257, 131073, 2**22]:
        prediction = torch.empty(n + 1, device="cuda")[1:].uniform_(-1000, 1000)
        target = torch.empty_like(prediction).uniform_(-1000, 1000)
        expected = mse_loss(prediction.double(), target.double()).float()
        loss = prediction.new_full((), 123.0)
        for _ in range(2):
            solve(prediction, target, loss, n)
            torch.testing.assert_close(loss, expected, rtol=3e-5, atol=1e-7)
    print("Correctness passed")

    for n in [2**12, 2**22, 50000000]:
        prediction = torch.rand(n, device="cuda")
        target = torch.rand_like(prediction)
        loss = prediction.new_empty(())
        compare_time(f"N={n:,}", lambda: solve(prediction, target, loss, n),
                     lambda: mse_loss(prediction, target))
