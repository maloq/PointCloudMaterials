"""Check the GPU radius kernel against the reference before benchmarking."""

from pathlib import Path
import numpy as np
import torch

from .data import load, records
from .neighbors import radius_graph, image, gather


def check(folder, batch=4):
    rows = records(folder, "train")[:batch]
    frames = np.stack([load(folder, r)[16] for r in rows])
    x = torch.as_tensor(frames, device="cuda")
    q = (x[:, :-1, :3] / x[:, -1:, :3]).contiguous()
    for pos in (q, (q + 0.251).remainder(1)):
        ref, fail = radius_graph(pos, False)
        fast, bad = radius_graph(pos)
        assert not bad and not fail
        if not torch.equal(ref, fast):

            def distances(idx):
                d = image(gather(pos, idx) - pos[:, :, None]).norm(dim=-1)
                return d.sort(-1).values

            torch.testing.assert_close(distances(ref), distances(fast))
        print("Graph parity", pos.shape, "ok", flush=True)
    for fast in [False, True]:
        times = []
        for i in range(24):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            radius_graph(q, fast)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        print("Graph fast", fast, "median ms", np.median(times[4:]))
    assert radius_graph(torch.zeros_like(q))[1].item()


if __name__ == "__main__":
    check(Path("r20"))
