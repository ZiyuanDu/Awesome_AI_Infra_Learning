from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import compare_time, load_solver


if __name__ == "__main__":
    torch.manual_seed(0)
    solve = load_solver(__file__, "const float*", "float*", "int")
    
    x = torch.rand(2**22, device="cuda", dtype=torch.float32)
    out = x.new_empty(())
    for values in (x[:1], x[1:1028], x.new_tensor([-2.5, 1.5, -1, 2]), x):
        solve(values, out, values.numel())
        torch.testing.assert_close(out, values.sum(), rtol=1e-5, atol=1e-5)

    print("Correctness passed")
    compare_time(f"N={x.numel():,}", lambda: solve(x, out, x.numel()),
                 lambda: torch.sum(x, 0, out=out))
