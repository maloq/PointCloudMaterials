"""Audit only: apply the same external meters to genuine future molecular fields."""

import json
from pathlib import Path
import sys
import os
import numpy as np
import torch
from fibwm.data import check_clock
from fibwm.fields import estimate_r0, grid
from fibwm.geometry import geometry
from tools.dynamics.panel import field
from tools.fate.atoms import save, N
from tools.information.atoms import RAW
from tools.information.lj import TEST
from tools.paired_md.lj import validate_clock, START
from ttt.meter import Meter
from fibwm import timing


def files():
    src = RAW / "thermal_ttt_slopes_010ps"
    paths = [p for m in ("Ni", "Al") for p in sorted((src / m).glob("*.npz"))]
    for k in TEST:
        paths.extend(sorted((RAW / "lj_spheres_010tau/test").glob(f"lj2048-T{k:03d}-p*.npz"))[:16])
    assert len(paths) == 232
    return paths


def meters():
    result = []
    for src in ("metal", "lj"):
        for j in (0, 1):
            ck = torch.load(
                f"information/readers/{src}-{j}.pt", map_location="cpu", weights_only=True
            )
            model = Meter(bool(j))
            model.load_state_dict(ck["model"])
            result.append((model.eval(), set(ck["sources"])))
    return result


@torch.inference_mode()
def run(path, heads):
    lj = path.parent.name == "test"
    start = START if lj else 200
    n = 600 if lj else 960
    with np.load(path) as a:
        m = json.loads(str(a["metadata"]))
        seed = m["seed"]
        dest = Path(os.environ["IB_OUT"]) / f"{seed}.npz"
        if dest.exists():
            return
        assert m["split"] == "test" and all(seed not in s for _, s in heads)
        sl = slice(start, start + 17 + n)
        if lj:
            validate_clock(a["md_step"], a["time_tau"])
            q = a["positions_sigma"][sl]
            b = np.broadcast_to(a["box_sigma"], (len(q), 3))
        else:
            check_clock(a["md_step"], m.get("dt", m.get("md_step_ps")))
            q = a["positions_A"][sl]
            b = a["box_A"][sl].astype(float)
        ticks = a["md_step"][sl]
    assert len(q) == 17 + n
    r = estimate_r0(q[16], b[16])
    g, pitch = grid(b[16], r)
    assert g == 8
    geo = geometry(g, torch.tensor([pitch], dtype=torch.float32), 3.6, 2.8, 0.75)
    data = []
    for offset in range(17, len(q), 32):
        x = torch.tensor(
            np.stack([field(q, b, r, g, k) for k in range(offset, min(len(q), offset + 32))]),
            dtype=torch.float32,
        )[None]
        values = [
            head(x, N, geo if i % 2 else None)[0, ..., 2]
            for i, (head, _) in enumerate(heads[: 4 if lj else 2])
        ]
        data.append(torch.stack(values))
    out = torch.cat(data, 1)
    assert torch.isfinite(out).all()
    # Save the mass trace and maps needed by the first-onset rule, no raw future frames.
    mass = out.sum(-1)
    eligible = (mass >= 30).unfold(1, 5, 1).all(-1)
    times = torch.where(eligible.any(1), eligible.byte().argmax(1) + 1, n - 3)
    peak = mass.unfold(1, 5, 1).mean(-1).argmax(1)
    j = torch.where(eligible.any(1), times - 1, peak)
    site = torch.stack([r[i : i + 5].mean(0) for i, r in zip(j, out)])
    save(
        dest,
        parent=seed,
        ticks=ticks,
        site=site.numpy(),
        mass=mass.numpy(),
        events=times.numpy(),
        **timing(16, n, unit="tau" if lj else "ps"),
    )
    print("OBS", dest.name, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    paths = files()
    models = meters()
    for arg in sys.argv[1:]:
        run(paths[int(arg)], models)
