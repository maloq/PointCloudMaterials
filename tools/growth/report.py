"""Report phase times by melt, temperature and model, with the original censoring rule."""
from pathlib import Path
import numpy as np
import pandas as pd

from tools.growth.reference import ROOT, N, COLUMNS
from tools.motion.evaluate import CUTS, first_steps

OBS = Path("growth/observations")
REPORT = Path("growth/report")


def endpoints(traces, columns):
    """Return one-based onsets, including a common-core condition over five future frames."""
    def channel(name):
        return traces[..., columns.index(name)]
    out = {}
    for meter, name in (("spatial","spatial"), ("structural","total")):
        if name in columns:
            first = first_steps(channel(name) / N)
            for i, cut in enumerate(CUTS):
                out[meter, f"{100*cut:.0f}%"] = first[..., i]
    if "largest" in columns:
        big = np.lib.stride_tricks.sliding_window_view(channel("largest") >= 30,5,axis=-1).all(-1)
        core = channel("core5")[...,4:] >= 30
        for label, hits in [("largest30",big),("core30",core)]:
            out["structural",label] = np.where(hits.any(-1),hits.argmax(-1)+1,-1)
    return out


def temperature_table(frame):
    keys = ["material", "meter", "event"]
    points = frame.groupby(keys + ["temperature"],as_index=False).agg(
        n=("parent","size"),md=("truth_ps","mean"),estimate=("estimate_ps","mean"),
        true_rate=("truth","mean"),rate=("pred","mean"),first=("first","mean"),
        false_positive=("fp","sum"),miss=("miss","sum"))
    stats = []
    for key, group in points.groupby(keys):
        x, y = group.md.to_numpy(), group.estimate.to_numpy()
        def nose(v):
            return group.temperature.iloc[v.argmin()] if np.isclose(v,v.min()).sum()==1 else np.nan
        stats.append(dict(zip(keys, key), n=group.n.sum(), md_rate=group.true_rate.mean(),
                          rate=group.rate.mean(), shape_ps=np.std(y-x), flat_ps=np.std(x),
                          correlation=np.corrcoef(x,y)[0,1] if min(np.ptp(x),np.ptp(y))>1e-6 else np.nan,
                          rmse_ps=np.mean((x-y)**2)**0.5, md_min=nose(x), sim_min=nose(y),
                          md_range_ps=np.ptp(x), sim_range_ps=np.ptp(y)))
    return points,pd.DataFrame(stats)


def summarize(tag, *, reference=False):
    items = sorted((OBS/tag).glob("[0-9]*.npz"))
    assert len(items) == 104, (tag,len(items))
    rec = []
    passage = []
    with np.load("motion/motion_truth.npz") as bank:
        for p in items:
            with np.load(p) as data, np.load(Path("fate/audit")/p.name) as meta:
                parent = int(p.stem)
                assert data["parent"] == meta["parent"] == parent and meta["blind"]
                assert data["step_ps"] == .1 and data["forecast_steps"] == 960
                assert data["history_fields"] == 16 and data["forecast_ps"] == 96
                params = dict(parent=parent, material=str(meta["material"]), temperature=float(meta["temperature"]),
                              stage=str(data["stage"]),arm=str(data["arm"]),seed=int(data["seed"]))
                pred = endpoints(data["counts"], data["columns"].tolist())
            total = bank[p.stem][17:]
            assert len(total) == 960
            if reference:
                with np.load(ROOT/"test"/p.name) as ref:
                    assert tuple(ref["columns"]) == COLUMNS and ref["parent"] == parent
                    atom = ref["targets"][16:]
                    np.testing.assert_array_equal(atom[:,0],total)
                truth = endpoints(atom, COLUMNS)
            else:
                truth = endpoints(total[:,None], ["total"])
            for (meter,event), v in pred.items():
                if ("structural",event) not in truth:
                    continue
                actual = int(truth["structural",event])
                rec.append(dict(**params,meter=meter,event=event,truth=int(actual>0),
                    truth_ps=.1*(actual if actual>0 else 956),pred=(v>0).mean(),
                    estimate_ps=.1*np.where(v>0,v,956).mean(),first=(v==1).mean(),
                    fp=float((v>0).mean()*(actual<0)),miss=float((v<0).mean()*(actual>0))))
            for meter in ("spatial","structural"):
                for draw,(a,b,c) in enumerate(zip(*(pred[meter,k] for k in ("1%","5%","10%")))):
                    assert b<0 or 0<a<=b
                    assert c<0 or 0<b<=c
                    passage.append(dict(**params,meter=meter,draw=draw,step1=a,step5=b,step10=c,
                        lag15_ps=.1*(b-a) if b>0 else np.nan, lag510_ps=.1*(c-b) if c>0 else np.nan))
    dest = REPORT/tag
    dest.mkdir(exist_ok=True,parents=True)
    by_parent = pd.DataFrame(rec)
    points, summary = temperature_table(by_parent)
    meta = by_parent.iloc[0][["stage","arm","seed"]].to_dict()
    for name,table in (("parents",by_parent),("passage",pd.DataFrame(passage)),
                       ("points",points.assign(**meta)),("summary",summary.assign(**meta))):
        temp = dest/(name+".tmp")
        table.to_csv(temp,index=False)
        temp.replace(dest/(name+".csv"))
    print("SCORED",tag,len(items),flush=True)


if __name__ == "__main__":
    summarize("md",reference=True)
    for arm in ("ib16","ib64","vector_loss"):
        for stage in ("recon","one","free"):
            summarize(f"{arm}-42/{stage}",reference=True)
