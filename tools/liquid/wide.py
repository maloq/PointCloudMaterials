"""Evaluate the frozen liquid_v1 pilots at extra temperatures, keeping legacy scores intact."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from fibwm.data import check_clock
from fibwm.train import restore
from tools.dynamics.histories import CACHE
from tools.growth.reference import groups, COLUMNS
from tools.liquid.evaluate import CLOCK, OBS, P, labels, point, readers, simulate, temperature_table

OUT = P / "wide"
ARMS = ("both", "direction", "base", "cap", "white", "lags", "prior", "gaunt", "moments", "micro")
DRAWS = 4


def panel():
    records = json.loads((P/"archive.json").read_text())
    available = [r for r in records if r["pool"] in ("shape", "slopes") or r["take"]]
    for key in ("parent", "hash"):
        assert len({r[key] for r in available}) == len(available) == 418
    extra = [r for r in available if r["pool"] == "shape"]
    assert len(extra) == 160 and not any(r["take"] for r in extra)
    assert set(Counter((r["material"],r["T"]) for r in extra).values()) == {8}
    return sorted(extra, key=lambda r: r["parent"])


def truth(r):
    """Same connected atom identities as growth_v1. Reject unobserved, censored tails."""
    name = Path(r["path"]).name
    with np.load(Path("fate/groups") / name) as a, np.load(Path("fate/audit")/f"{r['parent']}.npz") as b:
        assert bool(a["checked"]) and not bool(b["blind"])
        for f in (a,b):
            assert f["parent"] == r["parent"] and f["material"] == r["material"]
            assert f["temperature"] == r["T"] and f["step_ps"] == .1
            if "n_atoms" in f:
                assert f["n_atoms"] == 2048
            check_clock(f["ticks"], f["md_step_ps"])
            assert f["ticks"][0]*f["md_step_ps"] == 20. and len(f["ticks"]) >= 977
        np.testing.assert_array_equal(a["ticks"], b["ticks"])
        mass, offs, sizes, ids = a["mass"], a["offsets"], a["size"], a["ids"]
    assert len(mass) >= 977 and offs[-1] == len(sizes)
    edges = np.r_[0, np.cumsum(sizes, dtype=int)]
    assert edges[-1] == len(ids)
    n = min(len(offs)-1, 977)
    ref = np.zeros((960,len(COLUMNS)), np.int32)
    ref[:,0] = mass[17:977,1]
    recent = deque(maxlen=5)
    for i in range(17,n):
        obs = groups((ids[edges[j]:edges[j+1]] for j in range(offs[i],offs[i+1])),recent)
        assert obs[0] == ref[i-17,0]
        ref[i-17] = obs
    hits = labels(ref,COLUMNS)
    # The archived group IDs can end 8 ps after 10%. The full mass trace is present.
    # No late core time can be imputed when the tracked component was never observed.
    if n < 977:
        for event in ("largest30","core8","core15","core30"):
            if int(hits["structural",event]) < 0:
                raise ValueError(f"Need further MD labels for {name} {event}")
    return {k:int(h) for (_,k),h in hits.items()}


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    records = []
    for r in panel():
        records.append(dict(parent=r["parent"],material=r["material"],temperature=r["T"],
                            **truth(r),**CLOCK))
    tmp = OUT/"reference.tmp"
    pd.DataFrame(records).to_csv(tmp,index=False)
    tmp.replace(OUT/"reference.csv")
    print("Validated MD events",len(records),flush=True)


def inputs():
    # Simulator inputs stop after 1.6 ps. No phase measurements or temperatures.
    result = []
    for r in panel():
        with np.load(CACHE/Path(r["path"]).name) as z:
            assert z["parent"] == r["parent"] and z["material"] == r["material"]
            assert z["temperature"] == r["T"]
            x = z["start"]
            assert x.shape == (16,512,2,44) and np.isfinite(x).all()
            result.append((r["parent"],None,None,x,float(z["pitch"])))
    return result


def long_reference(seed):
    """Keep the preliminary structural-only export separate from the full training queue."""
    from tools.liquid.evaluate import evaluate
    src = P/"long"/f"dense18-both-{seed}"
    done = json.loads((src/"done.json").read_text())
    assert done["step_ps"] == .1 and done["forecast_steps"] == 960 and done["seed"] == seed
    tag = f"long18-{seed}"
    evaluate(tag,src/"weights.pt",panel="legacy",draws=DRAWS,connected=False)
    torch.cuda.empty_cache()
    return tag


def predict(tag, data, size):
    dest = OUT/tag
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"predicted.csv").exists():
        return
    old = json.loads((P/"eval"/tag/"legacy"/"done.json").read_text())
    model, ck = restore(old["checkpoint"],"cuda")
    assert ck["step_ps"] == old["step_ps"] == .1 and ck["history_fields"] == 16
    assert old["draws"] == DRAWS and old["forecast_steps"] == 960 and ck["seed"] == int(tag.split("-")[-1])
    assert ck["trained_steps"] == (960 if tag.startswith("long18-") else 80)
    assert not {v[0] for v in data} & {s["seed"] for s in ck["sources"]}
    spatial, structural = readers(ck,"cuda")
    start = time.monotonic()
    rows = []
    for offset in range(0,len(data),size):
        group = data[offset:offset+size]
        counts, prices, _ = simulate(model,group,spatial,structural,None,DRAWS,176294+offset,"cuda")
        for (parent,*_), values, price in zip(group,counts,prices):
            events = labels(values,OBS)
            for draw in range(DRAWS):
                rows.append(dict(parent=parent,arm=tag,draw=draw,step_bits=price[2],
                                  **{k:int(a[draw]) for (m,k),a in events.items() if m=="structural"},**CLOCK))
        print(tag,offset+len(group),round(time.monotonic()-start,1),flush=True)
    tmp = dest/"predicted.tmp"
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest/"predicted.csv")


def combine(tag):
    dest = OUT/tag
    predictions = pd.read_csv(dest/"predicted.csv")
    ref = pd.read_csv(OUT/"reference.csv").set_index("parent",verify_integrity=True)
    assert len(ref) == 160 and set(predictions.parent) == set(ref.index)
    legacy = pd.read_csv(P/"eval"/tag/"legacy"/"parents.csv")
    legacy = legacy[legacy.meter=="structural"]
    assert legacy.parent.nunique() == 104 and not set(legacy.parent) & set(ref.index)
    rows = []
    for parent,v in predictions.groupby("parent"):
        assert len(v) == DRAWS and v.draw.nunique() == DRAWS
        info = ref.loc[parent]
        meta = dict(parent=parent,material=info.material,temperature=int(info.temperature),
                    arm=tag,seed=int(tag.split("-")[-1]),panel="shape",draws=DRAWS,**CLOCK)
        for event in legacy.event.unique():
            rows.append(point(meta,"structural",event,v[event].to_numpy(),int(info[event])))
    new = pd.DataFrame(rows)
    assert not set(zip(legacy.material,legacy.temperature)) & set(zip(new.material,new.temperature))
    merged = pd.concat([legacy.drop(columns=["strict"]),new],ignore_index=True)
    pts, scores = temperature_table(merged)
    pts = pts.merge(merged[["material","temperature","panel"]].drop_duplicates(),
                    on=["material","temperature"],validate="many_to_one")
    assert (pts.n==8).all() and len(pts)==33*len(legacy.event.unique())
    for name,df in (("parents",merged),("scores",scores),("points",pts)):
        tmp = dest/(name+".tmp")
        df.to_csv(tmp,index=False)
        tmp.replace(dest/(name+".csv"))
    print("COMBINED",tag,merged.parent.nunique(),flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task",choices=["prepare","predict","combine","long"])
    ap.add_argument("--seed",type=int,choices=(777,137))
    ap.add_argument("--arms",nargs="+",default=ARMS,choices=ARMS)
    ap.add_argument("--batch",type=int,default=32)
    args = ap.parse_args()
    if args.task == "prepare":
        prepare()
    elif args.seed is None:
        ap.error("Select a model seed with --seed")
    elif args.task == "long":
        torch.cuda.set_per_process_memory_fraction(.13)
        tag = long_reference(args.seed)
        predict(tag,inputs(),args.batch)
        combine(tag)
    else:
        if args.task=="predict":
            torch.cuda.set_per_process_memory_fraction(.13)
            starts = inputs()
        for arm in args.arms:
            tag = f"{arm}-{args.seed}"
            if args.task=="predict":
                predict(tag,starts,args.batch)
                torch.cuda.empty_cache()
            if (OUT/"reference.csv").exists():
                combine(tag)
