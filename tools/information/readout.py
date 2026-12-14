"""Event errors of the measurement procedure alone and of the complete rollouts."""

from pathlib import Path
import numpy as np
import pandas as pd
from tools.information.predict import parents, truth, spatial_auc
from tools.information.summary import write, concordance
from tools.fate.stages import first


def evaluate():
    rows = []
    for lj in (False, True):
        g = parents(lj)
        risk, event, t, mask = truth(g)
        for i, k in g.loc[g.blind].iterrows():
            if not risk[i]:
                continue
            with np.load(Path("fate/observed") / k.path.name) as z:
                assert z["parent"] == k.parent
                assert z["forecast_steps"] == k.forecast_steps
                with np.load(Path("fate/lj_audit" if lj else "fate/audit") / k.path.name) as raw:
                    np.testing.assert_array_equal(z["ticks"], raw["ticks"][: len(z["ticks"])])
                for j, trace in enumerate(z["mass"]):
                    hit = first(trace >= 30.0)
                    seen = hit >= 0
                    cap = int(k.forecast_steps) - 4
                    assert z["events"][j] == (hit + 1 if seen else cap + 1)
                    s = spatial_auc(z["site"][j][None], mask[i : i + 1])[0]
                    rows.append(
                        dict(
                            material=k.material,
                            parent=k.parent,
                            meter=("joint", "spatial")[j % 2],
                            source="native" if j >= 2 else "metal",
                            temperature=k.temperature,
                            event=int(event[i]),
                            p=float(seen),
                            estimate=0.1 * (hit + 1 if seen else cap),
                            time=0.1 * t[i],
                            site=s if event[i] else np.nan,
                            hit32=seen and hit + 1 <= 320,
                            early=event[i] and t[i] <= 320,
                        )
                    )
    d = pd.DataFrame(rows)
    d["brier"] = (d.p - d.event) ** 2
    d["ae"] = abs(d.estimate - d.time)
    d["tp"] = (d.event == 1) & (d.p == 1)
    d["fp"] = (d.event == 0) & (d.p == 1)
    d["fn"] = (d.event == 1) & (d.p == 0)
    write(d, "readout_parents")
    by = ["material", "source", "meter"]
    out = []
    for group, g in d.groupby(by):
        c, n = concordance(g)
        out.append(
            dict(
                zip(by, group),
                n=len(g),
                events=g.event.sum(),
                seen=g.p.sum(),
                tp=g.tp.sum(),
                fp=g.fp.sum(),
                fn=g.fn.sum(),
                brier=g.brier.mean(),
                mae=g.ae.mean(),
                site=g.site.mean(),
                site_hit=g[g.tp].site.mean(),
                pairs=n,
                concordance=c,
            )
        )
    write(pd.DataFrame(out), "readout")


if __name__ == "__main__":
    evaluate()
