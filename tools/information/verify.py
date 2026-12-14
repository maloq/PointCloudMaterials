"""Audit completeness, clocks, separation of data and agreement between tables."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tools.information.fit import AUDIT, MODES, REPORT, ROOT, SEEDS, paths
from tools.information.native import local_paths, NATIVE
from tools.information.predict import parents, truth, PROBES, SAMPLES
from tools.information.summary import write
from tools.information.noise import CHECK
from tools.information.compare import PRIMARY


def audit():
    assert len(list(SAMPLES.glob("*.npz"))) == 273
    assert len(list(PROBES.glob("*_30.csv.gz"))) == 17
    assert len(list(CHECK.glob("*.npz"))) == 45
    assert len(list((ROOT / "crossover").glob("*.npz"))) == 15
    frames = pd.read_csv(REPORT / "scores.csv")
    cross = pd.read_csv(REPORT / "crossover.csv")
    for row in cross[cross.model == "native"].itertuples():
        d = frames.query(
            "material=='LJ' and model=='native' and level==@row.level and draw=='mean4'"
        )
        assert len(d) == 1
        for key in ["site", "predicted", "mae", "brier"]:
            np.testing.assert_allclose(d[key], getattr(row, key))
    panels = [parents(lj) for lj in (False, True)]
    ids = set(pd.concat(panels).parent)
    assert len(ids) == 584
    records = []
    for g in panels:
        for m, v in g.groupby("material"):
            for k in (8, 30, 60):
                risk, hit, lag, _ = truth(v, k)
                for blind in (False, True):
                    found = v.blind.to_numpy() == blind
                    mask = found & risk
                    records.append(
                        dict(
                            material=m,
                            blind=blind,
                            size=k,
                            total=found.sum(),
                            eligible=mask.sum(),
                            events=(mask & hit).sum(),
                            early=(mask & hit & (lag <= 320)).sum(),
                            temperatures=" ".join(
                                str(t) for t in sorted(v[found].temperature.unique())
                            ),
                        )
                    )
            models = (*NATIVE, "hard_all", "all") if m == "LJ" else AUDIT
            q = frames[
                (frames.material == m)
                & (frames.level == "4_state")
                & (frames.lag == 320)
                & ~frames.physical
                & (frames.draw == "mean4")
            ]
            assert set(q.model) == set(models)
            assert q.site.notna().all()
            assert PRIMARY[m] in models
    write(pd.DataFrame(records), "cohorts")
    runs = []
    for tag in (*MODES, *NATIVE):
        lj = tag in NATIVE
        unit = "tau" if lj else "ps"
        for seed in SEEDS:
            x, y = (local_paths if lj else paths)(tag, seed)
            ck, sc = [torch.load(p, map_location="cpu", weights_only=True) for p in (x, y)]
            for h, expected in [(ck, 18), (sc, 18 if lj else 58)]:
                assert h["step_" + unit] == 0.1 and h["seed"] == seed
                sources = {r["seed"] for r in h["sources"]}
                assert len(sources) == len(h["sources"]) == expected and not ids & sources
                for src in h["sources"]:
                    parts = src["source"].split("-")
                    mat = {"ni2048": "Ni", "Al": "Al", "lj2048": "LJ"}[parts[0]]
                    temp = int(parts[-2].removeprefix("T")) / (1000 if lj else 1)
                    panel = panels[int(lj)]
                    assert temp not in set(panel[(panel.material == mat) & panel.blind].temperature)
                assert all(torch.isfinite(t).all() for t in h["model"].values())
            rec = pd.DataFrame(
                json.loads(s) for s in (x.parent / "metrics.jsonl").read_text().splitlines()
            )
            assert rec["update"].iloc[-1] == 520 and ck["trained_steps"] == 80
            assert np.isfinite(rec[["grad", "loss", "op_bpc_step"]]).all().all()
            assert rec.op_bpc_step.max() <= 16.001
            assert (rec["step_" + unit] == 0.1).all()
            assert (rec.forecast_steps == np.where(rec["update"] <= 400, 16, 80)).all()
            runs.append(
                dict(
                    model=tag,
                    fit=seed,
                    unit=unit,
                    step=0.1,
                    history_fields=16,
                    history=1.6,
                    steps=80,
                    horizon=8,
                    updates=520,
                    local_n=len(ck["sources"]),
                    slow_n=len(sc["sources"]),
                    max_op=rec.op_bpc_step.max(),
                    loss=rec.loss.iloc[-1],
                )
            )
    write(pd.DataFrame(runs), "training")
    for i, src in enumerate(
        [
            Path("study/meter-joint.pt"),
            Path("rate/spatial.pt"),
            ROOT / "lj/meter-0.pt",
            ROOT / "lj/meter-1.pt",
        ]
    ):
        name = ("metal" if i < 2 else "lj") + f"-{i % 2}.pt"
        assert src.read_bytes() == (ROOT / "readers" / name).read_bytes()
    print(
        "OK", len(runs), "new pairs,", len(ids), "independent parents,", len(frames), "score rows"
    )


if __name__ == "__main__":
    audit()
