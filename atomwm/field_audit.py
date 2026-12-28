"""Frozen Field 4.2 graph readers on projected MD. No Atom or Field dynamics."""

import hashlib
import json
from pathlib import Path
import sys
import time

import pandas as pd
import torch

from fibwm import gpu_fields
from fibwm.geometry import geometry
from tools.growth.report import temperature_table
from tools.liquid import meter
from tools.liquid.local_70_30 import _onsets

from . import HISTORY, HORIZON, STEP_PS, CLOCK
from .data import load, records


@torch.inference_mode()
def audit(root, run, out):
    folder = root / "results/r20/v42_full-777"
    refs = {r["parent"]: r for r in json.loads((folder / "manifest.json").read_text())["rows"]}
    train = {r["parent"] for r in records(run, "train")}
    if train != {r["parent"] for r in refs.values() if r["split"] == "train"}:
        raise ValueError("Field/Atom train split mismatch")
    models = {}
    truth = {}
    tic = time.perf_counter()
    for source, tail in (("ptm", "_ptm_readers"), ("steinhardt", "")):
        ck = torch.load(folder / f"v42_full{tail}.pt", map_location="cpu", weights_only=True)
        if train != {r["parent"] for r in ck["train_rows"]}:
            raise ValueError("Reader has different training parents")
        models[source] = meter.Meter().cuda().eval()
        models[source].load_state_dict(ck["graph"])
        df = pd.read_csv((folder / "ptm" if source == "ptm" else folder) / "parents.csv")
        truth[source] = df[df.meter == "graph"].set_index(["parent", "event"])
    result = []
    test = records(run, "test")
    if set(refs) - train != {r["parent"] for r in test}:
        raise ValueError("Field/Atom test split mismatch")
    out.mkdir(exist_ok=True)
    for i, r in enumerate(test, 1):
        parent = r["parent"]
        data = load(run, r)
        digest = hashlib.sha256(data[0, :-1, :3].tobytes() + data[0, -1, :3].tobytes()).hexdigest()
        if refs[parent]["coordinate_hash"] != digest or refs[parent]["side"] != 8:
            raise ValueError("Field geometry mismatch")
        x = torch.tensor(data[HISTORY - 4 :], device="cuda", dtype=torch.double)
        q, box = x[:, :-1, :3], x[:, -1, :3]
        r0 = gpu_fields.estimate_r0(q[4], box[4])
        pitch = (box[4].prod() ** (1 / 3) / (8 * r0)).float().reshape(1)
        geo = geometry(8, pitch, 3.6, 2.8, 0.75, atoms=r["n"])
        signal = gpu_fields.project_trajectory(q, box, r0=r0, side=8, velocities=x[:, :-1, 3:])
        signal = signal[None, ..., :44].half().float()
        preds = {k: [] for k in models}
        for t in range(0, HORIZON, 64):
            features = models["ptm"].inputs(signal[:, t : t + 68], geo)
            for k, model in models.items():
                preds[k].append(model.observe_features(features)[1].half())
        for k, maps in preds.items():
            curves = meter.components_gpu(torch.cat(maps, 1), 8)[0, :, :3]
            if curves.shape != (HORIZON, 3) or not torch.isfinite(curves).all():
                raise ValueError("Invalid graph output")
            for event, s in _onsets(curves, r["n"]).items():
                row = truth[k].loc[(parent, event)]
                hit = int(s)
                result.append(
                    dict(
                        parent=parent,
                        material=r["material"],
                        temperature=r["T"],
                        meter="graph",
                        event=event,
                        truth_ps=row.truth_ps,
                        truth=row.truth,
                        estimate_ps=(hit if hit > 0 else HORIZON - 4) * STEP_PS,
                        pred=int(hit > 0),
                        fp=int(hit > 0 and not row.truth),
                        miss=int(hit < 0 and row.truth),
                        first=int(hit == 1),
                        field_ps=row.estimate_ps,
                        label_source=k,
                        **CLOCK,
                    )
                )
        if i % 10 == 0 or i == 1:
            print(i, "of", len(test), time.perf_counter() - tic, flush=True)
    df = pd.DataFrame(result)
    df.to_csv(out / "parents.csv", index=False)
    for k in models:
        cut = df[df.label_source == k]
        pts, stats = temperature_table(cut)
        pts.to_csv(out / f"{k}_points.csv", index=False)
        stats.to_csv(out / f"{k}_scores.csv", index=False)
        print(k, stats[stats.event == "core30"].to_string(index=False), flush=True)


if __name__ == "__main__":
    audit(*(Path(x) for x in sys.argv[1:]))
