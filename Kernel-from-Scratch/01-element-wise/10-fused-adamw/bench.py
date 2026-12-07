
from pathlib import Path
from tempfile import gettempdir

import torch
from torch.utils.benchmark import Timer
from torch.utils.cpp_extension import load_inline


cuda = Path(__file__).with_name("solve.cu").read_text() + r"""
void run(torch::Tensor p, torch::Tensor g, torch::Tensor m, torch::Tensor v,
         float lr, float beta1, float beta2, float eps, float decay, int t) {
    solve(p.data_ptr<float>(), g.data_ptr<float>(), m.data_ptr<float>(),
          v.data_ptr<float>(), p.numel(), lr, beta1, beta2, eps, decay, t);
}
"""

build = Path(gettempdir()) / "custom_fused_adamw"
build.mkdir(exist_ok=True)

custom = load_inline(
    name="custom_fused_adamw",
    cpp_sources="void run(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                "float, float, float, float, float, int);",
    cuda_sources=cuda,
    functions="run",
    extra_cuda_cflags=["-O3"],
    build_directory=str(build),
).run


def make_optimizer(p, g, m, v, step):
    parameter = torch.nn.Parameter(p)
    parameter.grad = g

    optimizer = torch.optim.AdamW(
        [parameter],
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=decay,
        fused=True,
    )

    optimizer.state[parameter] = {
        "step": torch.tensor(step, device="cuda", dtype=torch.float32),
        "exp_avg": m,
        "exp_avg_sq": v,
    }

    return optimizer


if __name__ == "__main__":
    torch.manual_seed(42)

    n, t = 2**24, 1000
    lr, beta1, beta2, eps, decay = 0.1, 0.9, 0.999, 1e-8, 0.01

    p, g, m, v = (
        torch.empty(n, device="cuda").uniform_(lo, hi)
        for lo, hi in ((-2, 2), (-1, 1), (-0.5, 0.5), (0.01, 0.5))
    )

    # 1. 正确性验证
    state = (p, m, v)
    initial = tuple(x.clone() for x in state)

    optimizer = make_optimizer(p, g, m, v, t - 1)

    optimizer.step()
    expected = tuple(x.clone() for x in state)

    for dst, src in zip(state, initial):
        dst.copy_(src)

    args = (p, g, m, v, lr, beta1, beta2, eps, decay, t)
    custom(*args)

    torch.testing.assert_close(state, expected, rtol=1e-4, atol=1e-5)
    print("Correctness: PASS")

    # 2. 独立的 CUDA Benchmark
    p_cuda, m_cuda, v_cuda = (x.clone() for x in initial)
    g_cuda = g.clone()

    cuda_args = (p_cuda, g_cuda, m_cuda, v_cuda,
                 lr, beta1, beta2, eps, decay, t)

    # 3. 独立的 PyTorch Benchmark
    p_torch, m_torch, v_torch = (x.clone() for x in initial)
    g_torch = g.clone()

    optimizer_bench = make_optimizer(
        p_torch, g_torch, m_torch, v_torch, t - 1
    )

    # 4. Warmup
    for _ in range(10):
        custom(*cuda_args)
        optimizer_bench.step()

    torch.cuda.synchronize()

    # 5. Benchmark
    for name, stmt in (
        ("CUDA", "custom(*cuda_args)"),
        ("PyTorch", "optimizer_bench.step()"),
    ):
        timer = Timer(
            stmt,
            globals=globals(),
        )

        us = timer.blocked_autorange(min_run_time=1.0).median * 1e6
        print(f"{name}: {us:.2f} us")
