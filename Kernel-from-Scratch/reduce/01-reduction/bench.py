from pathlib import Path

import torch
from torch.utils.benchmark import Timer
from torch.utils.cpp_extension import load_inline


if __name__ == "__main__":
    source = Path(__file__).resolve().with_name("solve.cu")
    custom = load_inline(
        name="custom_reduction",
        cpp_sources="void run(torch::Tensor, torch::Tensor);",
        cuda_sources=source.read_text() + """
void run(torch::Tensor x, torch::Tensor out) {
    solve(x.data_ptr<float>(), out.data_ptr<float>(), x.numel());
}
""",
        functions="run",
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=["-O3"],
    ).run

    x = torch.rand(2**22, device="cuda", dtype=torch.float32)
    out = x.new_empty(())
    for values in (x[:1], x[1:1028], x.new_tensor([-2.5, 1.5, -1, 2]), x):
        custom(values, out)
        torch.testing.assert_close(out, values.sum(), rtol=1e-5, atol=1e-5)

    print(f"N={x.numel():,}  correctness passed")
    for stmt in ("custom(x, out)", "torch.sum(x, 0, out=out)"):
        us = Timer(stmt, globals=globals()).blocked_autorange().median * 1e6
        print(f"{stmt}: {us:.2f} us")
