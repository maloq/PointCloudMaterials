"""Matched noise on the old unconstrained controls, with and without slow feedback."""

import json
import torch
import numpy as np
import pandas as pd
from fibwm.train import restore
from fibwm.collective import restore_collective
from tools.motion.modes import ROOT
from tools.information.noise import batch, rollout, summarize
from tools.motion.learning import write


@torch.inference_mode()
def run():
    records = []
    for p in sorted((ROOT / "fits").glob("*/ready.json")):
        r = json.loads(p.read_text())
        lj = r["source"] == "lj"
        unit = "tau" if lj else "ps"
        base = p.parent / r["attempt"]
        loc = base / "local/weights.pt"
        model, ck = restore(loc, "cuda", unit=unit)
        slow, sc = restore_collective(base / "global/weights.pt", "cuda", loc, unit=unit)
        assert not any(ck["beta"].values()) and sc["beta"] == 0 and ck["updates"] == 520
        excluded = {a["seed"] for a in ck["sources"] + sc["sources"]}
        files = []
        for path in sorted((ROOT.parent / "information/check").glob("*.npz")):
            with np.load(path) as a:
                if (str(a["material"]) == "LJ") == lj:
                    assert int(a["parent"]) not in excluded
                    files.append(path)
        for i in range(0, len(files), 8):
            x, pitch, w, attrs = batch(files[i : i + 8])
            if not any(row["blind"] for row in attrs):
                continue
            for active in (False, True):
                sim, md, _ = rollout(model, slow, x, pitch, w, 218009 + i + 42, feedback=active)
                meta = dict(
                    arm=r["arm"],
                    seed=r["seed"],
                    step=0.1,
                    history_fields=16,
                    history=1.6,
                    horizon=8.0,
                    forecast_steps=80,
                    unit=unit,
                )
                records.extend(summarize(sim, attrs, **meta, kind="coupled" if active else "local"))
                if active:
                    records.extend(summarize(md, attrs, **meta, kind="md"))
        print("PILOT", p.parent.name, flush=True)
    data = pd.DataFrame(records)
    data = data[data.blind]
    write(data, "pilot_parents")
    write(
        data.groupby(["arm", "material", "kind", "channel"], as_index=False).mean(
            numeric_only=True
        ),
        "pilot_physics",
    )


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.16)
    run()
