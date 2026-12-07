from pathlib import Path
import sys

import torch
from torch.nn.functional import cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver


if __name__ == "__main__":
    torch.manual_seed(0)
    solve = load_solver(__file__, "const float*", "const int*", "float*", "int", "int")

    for rows, cols in [(1, 2), (7, 33), (511, 129), (513, 129), (10000, 1000)]:
        x = torch.empty(rows, cols, device="cuda").uniform_(-10, 10)
        labels = torch.randint(cols, (rows,), dtype=torch.int32, device=x.device)
        labels[0] = cols - 1
        expected = cross_entropy(x.double(), labels.long()).float()
        loss = x.new_full((), 123.0)
        for _ in range(2):
            solve(x, labels, loss, rows, cols)
            torch.testing.assert_close(loss, expected, rtol=3e-5, atol=1e-6)
    print("Correctness passed")

    for rows, cols in [(512, 32), (4096, 128), (10000, 1000)]:
        x = torch.empty(rows, cols, device="cuda").uniform_(-10, 10)
        labels = torch.randint(cols, (rows,), dtype=torch.int32, device=x.device)
        labels64 = labels.long()
        loss = x.new_empty(())
        compare_time(f"{rows} x {cols}", lambda: solve(x, labels, loss, rows, cols),
                     lambda: cross_entropy(x, labels64))
