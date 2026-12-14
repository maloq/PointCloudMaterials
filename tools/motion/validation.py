"""Matched initial windows. Dev melts never appear in a training batch or in blind tests."""

import csv
from pathlib import Path
import numpy as np
import torch
from fibwm.data import check_clock
from fibwm.train import distance
from tools.paired_md.lj import MELT, START, STRIDE


def dev_paths(source):
    rows = []
    for p in sorted(Path("information/check").glob("*.npz")):
        with np.load(p) as z:
            if z["blind"] or (str(z["material"]) == "LJ") != (source == "lj"):
                continue
            if source == "lj":
                np.testing.assert_array_equal(z["ticks"], MELT + (START + np.arange(97)) * STRIDE)
                assert z["step_tau"] == 0.1
            else:
                check_clock(z["ticks"], z["md_step_ps"])
            assert z["x"].shape == (96, 512, 2, 44) and len(z["ticks"]) == 97
            rows.append((p, int(z["parent"]), str(z["material"]), float(z["pitch"])))
    assert len(rows) == len(set(r[1] for r in rows)) == (32 if source == "lj" else 80)
    return rows


def material(name):
    if name.startswith("lj"):
        return "LJ"
    return "Ni" if name.lower().startswith("ni") else "Al"


def decode_series(model, series, geometry):
    """Bound temporary decoder memory without changing draws or forecast timesteps."""
    return torch.cat([model.decoder(part, geometry) for part in series.split(8, 1)], 1)


class Monitor:
    def __init__(self, path, source, *, long_check=False):
        self.path = path
        self.source = source
        self.long_check = long_check

    def deployment(self, *args):
        from tools.motion.selection import deploy

        deploy(self, *args)

    def prepare(self, groups, meta):
        assert list(groups) == [8]
        items = groups[8]
        self.ids = [("train", int(a["seed"]), material(a["source"])) for a in meta["sources"]]
        windows = [x[0, :96].float() for x, _ in items]
        pitch = [p for _, p in items]
        last = []
        for p, parent, mat, r in dev_paths(self.source):
            with np.load(p) as z:
                windows.append(torch.tensor(z["x"], device=windows[0].device, dtype=torch.float32))
                if meta.get("coupling") or self.long_check:
                    from tools.motion.selection import endpoint

                    last.append(endpoint(p, self.source, z))
            self.ids.append(("dev", parent, mat))
            pitch.append(r)
        assert len(set(r[1] for r in self.ids)) == len(self.ids)
        self.x = torch.stack(windows)
        self.pitch = self.x.new_tensor(pitch)
        if last:
            self.last = self.x.new_tensor(np.stack(last))

    @torch.inference_mode()
    def record(self, model, update, epoch, j, n, steps):
        if self.x.is_cuda:
            torch.cuda.manual_seed(90071)
        else:
            torch.manual_seed(90071)
        y = []
        for x, p in zip(self.x.split(12), self.pitch.split(12)):
            state = model.initialize(x[:, :16].repeat(2, 1, 1, 1, 1), p.repeat(2))[0]
            series = torch.stack([r.z for r, _ in model.rollout(state, 80)], 1)
            a, b = decode_series(model, series, state.geometry).chunk(2)
            target = model.normalize(x[:, 16:])
            score = 0.5 * (distance(a, target) + distance(b, target) - distance(a, b))
            mean = (a + b) * 0.5
            mse = (mean - target).square().mean((2, 3, 4))
            spread = (a - b).square().mean((1, 2, 3, 4)) * 0.5
            y.append(
                torch.stack(
                    [
                        score[:, :16].mean((1, 2)),
                        score.mean((1, 2)),
                        mse[:, :16].mean(1).sqrt(),
                        mse.mean(1).sqrt(),
                        spread.sqrt(),
                    ],
                    1,
                )
            )
        values = torch.cat(y)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite validation")
        with self.path.open("a", newline="") as f:
            out = csv.writer(f)
            if not f.tell():
                out.writerow(
                    "epoch update step_in_epoch steps_in_epoch training_horizon split parent material score16 score80 rmse16 rmse80 spread".split()
                )
            for key, nums in zip(self.ids, values.tolist()):
                out.writerow([epoch, update, j, n, steps, *key, *nums])
        print(
            "CHECK",
            epoch,
            update,
            "train/dev 80",
            values[:18, 1].mean().item(),
            values[18:, 1].mean().item(),
            flush=True,
        )
