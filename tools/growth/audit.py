"""Compare both frozen readers on MD, reconstructions, one-step predictions and free runs."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

from fibwm import timing
from fibwm.data import check_clock
from fibwm.train import restore
from fibwm.collective import restore_collective, measure
from fibwm.geometry import geometry
from tools.growth import readout
from tools.growth.reference import ROOT, N, COLUMNS
from tools.motion.evaluate import files_for, parents, first_steps
from tools.information.simulate import roll, read_prefix, DRAWS
from tools.dynamics.evaluate import read_meters

OUT = Path("growth/observations")
ARMS = ("ib16", "ib64", "vector_loss")
STEPS = 960
KEYS = ("spatial",) + COLUMNS


def save(path, values, parent, stage, arm, seed):
    data = values.float().cpu().numpy()
    assert data.shape == (1 if stage == "md" else DRAWS, STEPS, len(KEYS))
    assert np.isfinite(data).all() and data.min() >= 0 and data.max() <= N + 0.1
    assert np.allclose(data[..., 1], data[..., 3] + data[..., 4], atol=1e-4)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, counts=data, columns=KEYS, parent=parent, stage=stage, arm=arm,
                        seed=seed, **timing(16, STEPS))
    tmp.replace(path)


def weights(arm, seed):
    if seed == 42:
        root = Path("prior") / arm
        path = root / "local"
    else:
        folder = "motion/twelve" if arm == "vector_loss" else "field/full"
        p = Path(folder) / f"metals-{arm}-{seed}"
        work = p / json.loads((p / "ready.json").read_text())["attempt"]
        path = work / "local" if arm == "vector_loss" else work
    local = path / "weights.pt"
    model, ck = restore(local, "cuda")
    assert ck["seed"] == seed and ck["step_ps"] == 0.1 and ck["epochs_completed"] == 12
    assert ck["history_fields"] == 16 and ck["trained_steps"] == 80
    slow, sc = None, {"sources": []}
    if arm == "vector_loss":
        slow, sc = restore_collective(path.parent / "global/weights.pt", "cuda", local)
        assert sc["seed"] == seed and sc["step_ps"] == 0.1
    return model, ck, slow, sc


class Capture:
    """Passive observer called by the original simulator after decoding each 16-step chunk."""
    def __init__(self, past, spatial, structural):
        self.past = past[:, -4:].clone()
        self.spatial = spatial
        self.structural = structural
        self.chunks = []

    def __call__(self, x, n, geo):
        r = self.spatial(x, n, geo)
        counts = self.structural(readout.descriptors(torch.cat((self.past, x), 1), geo))
        self.chunks.append(torch.cat((r[..., 1].sum(-1, keepdim=True), counts), -1))
        self.past = x[:, -4:].clone()
        return r

    def series(self):
        return torch.cat(self.chunks, 1)


def observed(past, series, pitch, spatial, structural):
    cap = Capture(past, spatial, structural)
    geo = geometry(8, pitch.expand(len(past)), 3.6, 2.8, 0.75)
    for chunk in series.split(32, dim=1):
        cap(chunk, N, geo)
    return cap.series()


def assimilated(model, slow, x, pitch):
    # Window 0 ends at the last prefix field, window 960 at the last future field.
    # Reconstruction uses windows 1..960. One-step forecasts use windows 0..959.
    assert x.shape == (16 + STEPS, 512, 2, 44)
    decoded, predicted = [], []
    for frames in x.unfold(0, 16, 1).movedim(-1, 1).split(16):
        h = frames.repeat_interleave(DRAWS, dim=0)
        state, _, _ = model.initialize(h, pitch.expand(len(h)))
        decoded.append(model.decode(state))
        drive = None
        if slow is not None:
            start = slow.initialize(measure(h))[0]
            drive = slow.drive(slow.advance(start, 1)[0])[:, 0]
        next_state = model.step(state, driving=drive)[0]
        predicted.append(model.decode(next_state))
    def stack(items):
        return torch.cat(items).unflatten(0, (STEPS + 1, DRAWS)).transpose(0, 1)
    return stack(decoded)[:, 1:], stack(predicted)[:, :-1]


def path_for(stage, arm, seed, parent):
    tag = "md" if stage == "md" else f"{arm}-{seed}/{stage}"
    return OUT / tag / f"{parent}.npz"


@torch.inference_mode()
def local_checks(arm, seed=42, limit=None):
    raw = arm == "md"
    model, ck, slow, sc = weights("ib16" if raw else arm, seed)
    spatial = read_meters(ck)[1]
    structural = readout.restore("cuda", ck["sources"])
    group = parents(False).query("blind").copy()
    assert not set(group.parent) & {s["seed"] for s in ck["sources"] + sc["sources"]}
    group["priority"] = ~((group.material=="Ni") & group.temperature.isin([125,1075,1175]))
    group = group.sort_values(["priority","material","temperature","parent"])
    assert len(group) == 104
    for i, row in enumerate(group.head(limit or len(group)).itertuples()):
        parent = row.parent
        target = path_for("md" if raw else "one", arm, seed, parent)
        if target.exists():
            continue
        p = ROOT / "test" / f"{parent}.npz"
        with np.load(p) as ref:
            assert ref["split"] == "test" and int(ref["parent"]) == parent
            check_clock(ref["ticks"], ref["md_step_ps"])
            assert ref["forecast_steps"] == STEPS and len(ref["ticks"]) == STEPS + 17
            pitch = torch.tensor([float(ref["pitch"])], device="cuda")
        x = torch.as_tensor(np.load(p.with_suffix(".npy")), device="cuda", dtype=torch.float32)
        assert x.shape == (976, 512, 2, 44)
        if raw:
            y = observed(x[None, :16], x[None, 16:], pitch, spatial, structural)
            saved = Path("../field_v1/field/readout_audit_1315") / p.name
            with np.load(saved) as old:
                delta = np.abs(y[0,:,0].cpu().numpy()/N - old["mass"][:,1])
            assert delta.max() < 2e-5, (p, delta.max())
            save(target, y, parent, "md", "md", -1)
        else:
            torch.manual_seed(84037 + int(parent))
            rec, step = assimilated(model, slow, x, pitch)
            for name, sequence in [("recon", rec), ("one", step)]:
                y = observed(x[None, :16].expand(DRAWS,-1,-1,-1,-1), sequence, pitch,
                             spatial, structural)
                save(path_for(name, arm, seed, parent), y, parent, name, arm, seed)
            del rec, step, sequence
        print("LOCAL", arm, parent, i+1, flush=True)


@torch.inference_mode()
def free(arm, seed, original=None):
    model, ck, slow, sc = weights(arm, seed)
    joint, spatial = read_meters(ck)
    structural = readout.restore("cuda", ck["sources"])
    g = parents(False)
    assert set(g.forecast_steps) == {STEPS} and not set(g.parent) & {
        s["seed"] for s in ck["sources"] + sc["sources"]}
    size = 40 if arm == "vector_loss" else 16
    files = files_for(g)
    if original is not None:
        reference = pd.read_csv(original).query("blind and reader=='metal_spatial'")
    completed = 0
    diffs = 0
    for offset in range(0, len(g), size):
        rows = g.iloc[offset:offset+size]
        if not rows.blind.any():
            continue
        x, pitch, ids = read_prefix(files[offset:offset+size], ck, sc)
        assert ids == rows.parent.tolist()
        capture = Capture(x[:, -4:].repeat_interleave(DRAWS, 0), spatial, structural)
        out = roll(model, slow, [joint, capture], x, pitch, 71942+offset, STEPS, growth=True)
        measured = capture.series().unflatten(0, (len(x), DRAWS))
        torch.testing.assert_close(measured[...,0] / N, out["growth"][...,1])
        for i, parent in enumerate(ids):
            if not rows.blind.iloc[i]:
                continue
            if original is not None:
                saved = reference[reference.parent==parent].sort_values("cut")
                old = saved[[f"onset_{j}" for j in range(DRAWS)]].values.T
                new = first_steps(measured[i,...,0].cpu().numpy()/N)
                assert old.shape == new.shape
                diffs += int((old != new).sum())
            save(path_for("free",arm,seed,parent), measured[i], parent, "free", arm, seed)
            completed += 1
        print("FREE", arm, seed, offset, completed, flush=True)
        del out, measured, capture
    assert completed == 104
    meta = dict(arm=arm, seed=seed, stage="free", draws=DRAWS, parents=completed,
                repeated_onset_disagreements=diffs if original is not None else None,
                **timing(16, STEPS))
    (OUT / f"{arm}-{seed}/free/done.json").write_text(json.dumps(meta, indent=2))
    print("COMPLETE", meta, flush=True)


if __name__ == "__main__":
    index = int(sys.argv[1])
    if index == 0:
        local_checks("md")
    elif 1 <= index <= 3:
        local_checks(ARMS[index-1])
    elif 4 <= index <= 6:
        free(ARMS[index-4], 42)
    else:
        raise ValueError(index)
