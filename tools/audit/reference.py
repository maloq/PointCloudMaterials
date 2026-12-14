"""Audit frozen readers on the exact same test starts, without model rollout."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from fibwm import data, timing
from fibwm.geometry import geometry
from tools.growth.reference import COLUMNS
from tools.liquid import v3_suite as v3

from .panel import panel
from .roll import atomic, components, details, measure, ordered, readers


def read_md(r):
    x, m, t = data.load(v3.field(r))
    with np.load(v3.packet(r)) as a:
        if (
            a["initial"] != r["initial"]
            or a["seed"] != r["parent"]
            or m["seed"] != r["parent"]
            or m["split"] != "test"
        ):
            raise ValueError("Manifest mismatch")
        if tuple(a["columns"]) != tuple(COLUMNS):
            raise ValueError("Labels")
        data.check_clock(a["target_ticks"], a["md_step_ps"])
        np.testing.assert_array_equal(t[0], a["timesteps"])
        k = r.get("hold_index", 200)
        np.testing.assert_array_equal(t[0], a["target_ticks"][k : k + 977])
        y = a["targets"][k + 17 : k + 977]
        local = a["local"][16:]
        np.testing.assert_array_equal(y[:, 0], local[..., 0].sum(-1))
    return x[0], m["pitch_r0"], y, local


@torch.inference_mode()
def run():
    rows = panel()
    selected = details(rows)
    dest = Path("results/MD")
    dest.mkdir(exist_ok=True, parents=True)
    growth, graph = readers(rows, "cuda")
    todo = [r for r in ordered(rows) if not (dest / f"{r['parent']}.npz").exists()]
    start = time.monotonic()
    while todo:
        ready = [r for r in todo if v3.field(r).exists()]
        if not ready:
            if "follow" not in sys.argv:
                break
            if time.monotonic() - start > 3000:
                raise TimeoutError("Fields")
            time.sleep(12)
        for r in ready:
            x, p, truth, local = read_md(r)
            raw = torch.as_tensor(x, dtype=torch.float32, device="cuda")[None]
            geo = geometry(8, raw.new_tensor([p]), 3.6, 2.8, 0.75)
            pred, links = [], []
            for i in range(16, 976, 48):
                _, counts, nodes = measure(
                    raw[:, i - 4 : i], raw[:, i : i + 48], geo, growth, graph
                )
                pred.append(counts)
                links.append(nodes)
            nodes = torch.cat(links, 1).cpu().numpy()
            if not np.isfinite(nodes).all():
                raise ValueError("Invalid reader")
            extra = {}
            if r["parent"] in selected:
                extra["node"] = nodes[0, :, :, :3].astype("f2")
            atomic(
                dest / f"{r['parent']}.npz",
                **timing(16, 960),
                **extra,
                parent=r["parent"],
                truth=truth,
                peak=local[..., 1].argmax(1),
                counts=torch.cat(pred, 1).cpu().numpy(),
                graph=components(nodes),
                local_mae=np.abs(local[:, :, 0] - nodes[0, :, :, 0]).mean(),
                prefix_mass=x[-1, :, 0, 28:41].astype("f4"),
                mobility=x[-1, :, 0, 2].astype("f4"),
            )
            todo.remove(r)
            print(len(todo), "remaining", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
