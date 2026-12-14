"""Reduce per-parent trajectories to tables. Compare on matched, independent parents."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .events import (
    CLOCK,
    distribution,
    graph_times,
    group_skill,
    kinetic,
    spatial,
    times,
    transitions,
)
from .split import DEST

ROOT = Path("results")
GROUP = ["material", "cool", "T"]
PANEL = ["tag", "material", "cool"]


def writer(path, frames):
    path.mkdir(parents=True, exist_ok=True)
    for k, data in frames.items():
        frame = pd.DataFrame(data)
        frame.to_csv(path / (k + ".csv"), index=False, float_format="%.8g")


def grouped_interval(x, seed=71):
    # Single independent unit per melt. No replication by voxel, draw or MD frame.
    x = np.array(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    return np.percentile(x[rng.integers(len(x), size=(2000, len(x)))].mean(1), [2.5, 97.5])


def reduce_events(per):
    scores = []
    dist = []
    curves = []
    full = []
    cal = []
    for keys, rows in per.items():
        base = dict(zip(PANEL + ["event"], keys))
        truth = np.array([row[2] for row in rows], int)
        pred = np.stack([row[3] for row in rows])
        stat, curve = distribution(truth, pred)
        dist.append(dict(**base, n=len(rows), **stat))
        curves.extend(
            dict(**base, step=j + 1, ps=0.1 * (j + 1), S_md=s, S_model=a, h_md=h, h_model=b)
            for j, (s, a, h, b) in enumerate(curve)
        )
        temps = np.array([row[1] for row in rows])
        # Exact within-T permutations. LOO smoothed baseline excludes the target melt.
        for horizon in CLOCK:
            y = ((truth > 0) & (truth <= horizon)).astype(int)
            p = ((pred > 0) & (pred <= horizon)).mean(1)
            meta = dict(**base, steps=horizon, ps=0.1 * horizon)
            parts = []
            for temp in np.unique(temps):
                ix = np.flatnonzero(temps == temp)
                if len(ix) < 2:
                    continue
                skill = group_skill(y[ix], p[ix], pred.shape[1])
                for j, i in enumerate(ix):
                    parts.append(
                        dict(parent=rows[i][0], T=temp, **{k: v[j] for k, v in skill.items()})
                    )
            if not parts:
                continue
            full.extend(dict(**meta, **r) for r in parts)
            values = pd.DataFrame(parts)
            avg = values.drop(columns=["T", "parent"]).mean().to_dict()
            # Bootstrap melt groups to retain dependence induced by the permutation.
            gain = values.groupby("T").gain.agg(["sum", "size"])
            rng = np.random.default_rng(42)
            ii = rng.integers(0, len(gain), (2000, len(gain)))
            ci = gain["sum"].values[ii].sum(1) / gain["size"].values[ii].sum(1)
            lo, hi = np.percentile(ci, [2.5, 97.5]) if len(gain) > 1 else (np.nan, np.nan)
            scores.append(dict(**meta, **avg, n=len(parts), gain_low=lo, gain_high=hi))
            for idx, grp in values.groupby((values.p * 5).clip(upper=4).astype(int)):
                cal.append(dict(**meta, bin=idx, n=len(grp), pred=grp.p.mean(), freq=grp.y.mean()))
    return {
        "probability": scores,
        "distribution": dist,
        "survival": curves,
        "per_melt": full,
        "calibration": cal,
    }


def table(tag, partial=False):
    test = [r for r in json.loads(DEST.read_text()) if r["split"] == "test"]
    out = Path("tables") / tag
    per = defaultdict(list)
    mats = defaultdict(lambda: np.zeros((7, 7), dtype=np.int64))
    kinetics = []
    places = []
    meters = []
    prices = []
    seen = []
    sha = set()
    for r in test:
        ref = ROOT / "MD" / f"{r['parent']}.npz"
        file = ROOT / tag / ref.name
        if not (file.exists() and ref.exists()):
            if partial:
                continue
            raise FileNotFoundError(file)
        with np.load(ref) as a, np.load(file) as u:
            if (
                a["parent"] != r["parent"]
                or u["parent"] != r["parent"]
                or u["step_ps"] != 0.1
                or u["forecast_steps"] != 960
            ):
                raise ValueError("Wrong alignment")
            if tag != "MD":
                sha.add(str(u["sha"]))
                if len(sha) > 1:
                    raise ValueError("Mixed weights")
            real = a["truth"][None].astype(float)
            counts = u["counts"]
            if counts.shape[1:] != (960, 7) or not np.isfinite(counts).all():
                raise ValueError(file)
            graph = u["graph"]
            events = times(counts)
            events.update(graph_times(graph))
            exact = times(real)
            k = (tag, r["material"], r.get("cooling_ps", 20))
            meta = dict(
                zip(PANEL, k),
                parent=r["parent"],
                T=r["T"],
                strict=bool(r["strict"]),
                pre8=bool(r["pre8"]),
            )
            seen.append(meta)
            if tag != "MD":
                prices.append(
                    dict(
                        **meta,
                        state=u["state_bits"].mean(),
                        env=u["env_bits"].mean(),
                        operator=u["bits"].mean(),
                        trained_steps=int(u["trained_steps"]),
                    )
                )
            for event, t in events.items():
                y = exact[
                    {"graph30": "core30", "double30": "core30", "graph5": "p5"}.get(event, event)
                ][0]
                per[k + (event,)].append((r["parent"], r["T"], y, t))
            t = exact["core30"][0]
            target = int(a["peak"][max(t - 1, 0)])
            places.append(
                dict(**meta, **spatial(graph, target, t, a["prefix_mass"], a["mobility"]))
            )
            for label, c in (("md", real), ("prediction", counts)):
                kinetics.append(dict(**meta, kind=label, **kinetic(c)))
                for lag in (1, 16, 80):
                    mats[k + (label, lag)] += transitions(c[..., 4], lag)
            if tag == "MD":
                meters.append(
                    dict(
                        **meta,
                        local_mass_mae=float(a["local_mae"]),
                        largest_mae=np.abs(counts[..., 4] - real[..., 4]).mean(),
                        graph_core_mae=np.abs(graph[..., 2] - real[..., 6]).mean(),
                        structural_core_mae=np.abs(counts[..., 6] - real[..., 6]).mean(),
                    )
                )
    if not seen:
        raise ValueError("No matching test melts")
    # Weights per trajectory, then per melt, for estimates conditional on reaching a cut.
    matrix = []
    for key, m in mats.items():
        for i, j in np.ndindex(7, 7):
            n = m[i].sum()
            matrix.append(
                dict(
                    zip(PANEL + ["source", "lag"], key),
                    origin=i,
                    end=j,
                    n=n,
                    probability=m[i, j] / n if n else np.nan,
                )
            )
    values = reduce_events(per)
    values.update(kinetics=kinetics, transitions=matrix, location=places, coverage=seen)
    if prices:
        values["prices"] = prices
    if meters:
        values["reader"] = meters
    for name in ("location", "kinetics"):
        df = pd.DataFrame(values[name])
        idx = PANEL + (["kind"] if name == "kinetics" else [])
        means = df.groupby(idx)[[k for k in df if k not in idx + ["T", "parent"]]].mean()
        if name == "kinetics":
            for k in means:
                w = (
                    k.split("_")[0] + "_" + k.split("_")[1] + "_at_risk"
                    if k.count("_") >= 2
                    else ""
                )
                if w in means and k != w:
                    den = df.groupby(idx)[w].sum()
                    means[k] = (df[k] * df[w]).groupby([df[z] for z in idx]).sum() / den
        values[name + "_mean"] = means.reset_index()
    writer(out, values)
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "tag": tag,
                "parents": len(seen),
                "sha": list(sha),
                "step_ps": 0.1,
                "history_fields": 16,
                "history_ps": 1.6,
                "forecast_steps": 960,
                "forecast_ps": 96.0,
                "partial": len(seen) != len(test),
            }
        )
    )
    print(tag, len(seen), flush=True)


def effects(tag):
    rows = []
    for file in sorted((Path("interventions") / tag).glob("*.npz")):
        with np.load(file) as a:
            y = a["counts"]
            names = list(a["arms"])
            if names[0] != "base":
                raise ValueError(file)
            ps = times(y)["core30"]
            m = y[..., -1, 0].mean(-1) / 2048
            for i, parent in enumerate(a["parents"]):
                ref = ROOT / "MD" / f"{parent}.npz"
                if not ref.exists():
                    continue
                with np.load(ref) as b:
                    actual = times(b["truth"][None, :240])["core30"][0] > 0
                for j, name in enumerate(names):
                    p = np.mean(ps[j, i] > 0)
                    base = np.mean(ps[0, i] > 0)
                    rows.append(
                        {
                            "tag": tag,
                            "arm": name,
                            "parent": int(parent),
                            "material": str(a["material"]),
                            "T": int(a["T"]),
                            "cool": int(a["cool"]),
                            "p": p,
                            "md": actual,
                            "base": base,
                            "change_abs": abs(p - base),
                            "delta_bs": (p - actual) ** 2 - (base - actual) ** 2,
                            "mass": m[j, i],
                            "delta_mass": m[j, i] - m[0, i],
                        }
                    )
    if rows:
        agg = []
        for arm, f in pd.DataFrame(rows).groupby("arm"):
            lo, hi = grouped_interval(f.delta_bs)
            agg.append(
                {
                    "arm": arm,
                    "n": len(f),
                    "p": f.p.mean(),
                    "change": f.change_abs.mean(),
                    "delta_bs": f.delta_bs.mean(),
                    "low": lo,
                    "high": hi,
                    "delta_mass": f.delta_mass.mean(),
                }
            )
        writer(Path("tables") / tag, {"effects": rows, "effect_mean": agg})


def large():
    from fibwm.data import check_clock

    records = []
    for r in json.loads(Path("audit_split8192.json").read_text()):
        if r["split"] != "test":
            continue
        with np.load(Path("liquid_v3/packets") / f"{r['parent']}.npz") as a:
            check_clock(a["target_ticks"], a["md_step_ps"])
            check_clock(a["timesteps"], a["md_step_ps"])
            if a["n_atoms"] != 8192 or a["initial"] != r["initial"]:
                raise ValueError(r["parent"])
            start = int(a["forecast_origin"]) + 1
            targets = a["targets"][start : start + 960][None]
            np.testing.assert_array_equal(
                a["target_ticks"][start : start + 960], a["timesteps"][17:]
            )
            records.append(
                dict(
                    material=r["material"],
                    T=r["T"],
                    parent=r["parent"],
                    **{key: int(t[0]) for key, t in times(targets, 8192).items()},
                )
            )
    writer(Path("tables") / "large", {"events8192": records})


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        if tag == "--partial":
            continue
        if tag == "large":
            large()
        elif tag.startswith("effect:"):
            effects(tag.split(":")[1])
        else:
            table(tag, "--partial" in sys.argv)
