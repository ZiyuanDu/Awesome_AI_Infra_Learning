from pathlib import Path
from statistics import median

import torch
from torch.utils.benchmark import Timer
from torch.utils.cpp_extension import load_inline


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required to run this benchmark.")

    custom = load_inline(
        name="custom_fused_adamw",
        cpp_sources="void run(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                    "float, float, float, float, float, int);",
        cuda_sources=Path(__file__).with_name("solve.cu").read_text() + r"""
void run(torch::Tensor p, torch::Tensor g, torch::Tensor m, torch::Tensor v,
         float lr, float beta1, float beta2, float eps, float decay, int t) {
    solve(p.data_ptr<float>(), g.data_ptr<float>(), m.data_ptr<float>(),
          v.data_ptr<float>(), p.numel(), lr, beta1, beta2, eps, decay, t);
}
""",
        functions="run",
        extra_cuda_cflags=["-O3"],
    ).run

    torch.manual_seed(42)
    n, t = 2**24, 1000
    lr, beta1, beta2, eps, decay = 0.1, 0.9, 0.999, 1e-8, 0.01
    p, g, m, v = (
        torch.empty(n, device="cuda", dtype=torch.float32).uniform_(lo, hi)
        for lo, hi in ((-2, 2), (-1, 1), (-0.5, 0.5), (0.01, 0.5))
    )
    state = (p, m, v)
    initial = tuple(x.clone() for x in state)
    parameter = torch.nn.Parameter(p)
    parameter.grad = g
    optimizer = torch.optim.AdamW(
        [parameter], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=decay, fused=True
    )
    step = torch.tensor(t - 1, device="cuda", dtype=torch.float32)
    optimizer.state[parameter] = dict(step=step, exp_avg=m, exp_avg_sq=v)

    def reset():
        for dst, src in zip(state, initial):
            dst.copy_(src)
        step.fill_(t - 1)

    optimizer.step()
    expected = tuple(x.clone() for x in state)
    reset()
    args = (p, g, m, v, lr, beta1, beta2, eps, decay, t)
    custom(*args)
    torch.testing.assert_close(state, expected, rtol=1e-4, atol=1e-5)

    print(f"{torch.cuda.get_device_name()} | N={n:,} | t={t}")
    for name, stmt in (("CUDA", "custom(*args)"), ("PyTorch fused", "optimizer.step()")):
        timer = Timer(stmt, setup="reset()", globals=globals())
        latency_us = median(timer.timeit(1).median for _ in range(15)) * 1e6
        print(f"{name:>14}: {latency_us:8.2f} us")
