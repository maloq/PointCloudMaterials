"""Compare contact values and gradients, including periodic crossings."""

import torch
from pathlib import Path
from .bench import inputs
from .neighbors import radius_graph
from .model import contact_step


def check():
    torch.manual_seed(777)
    x, _ = inputs(Path("r20"), 4, 16)
    q = (x[:, 16, :-1, :3] / x[:, 16, -1:, :3]).detach().requires_grad_()
    idx, over = radius_graph(q)
    assert not over
    for scale in (0.05, 0.2, 0.6):
        d = (scale * torch.randn_like(q)).requires_grad_()
        upstream = torch.randn_like(q)
        results = []
        for fast in (False, True):
            y = contact_step(q, idx, d, fast)
            grad = torch.autograd.grad(y, (q, d), upstream)
            results.append([y, *grad])
        for k, r, s in zip(("forward", "q", "delta"), *results):
            s, r = s.detach(), r.detach()
            rel = (s - r).norm() / r.norm()
            print(scale, k, float(rel), float((r - s).abs().max()), flush=True)
            assert rel < 2.0e-4
    for fast in (False, True):

        def step():
            y = contact_step(q, idx, d, fast)
            torch.autograd.grad(y, (q, d), upstream)

        for _ in range(3):
            step()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(100):
            step()
        b.record()
        b.synchronize()
        print("contact fast", fast, "ms", a.elapsed_time(b) / 100)


if __name__ == "__main__":
    check()
