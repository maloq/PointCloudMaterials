"""Preserve the previous evaluation order: average maps and temperatures before scoring."""

import numpy as np
import pandas as pd
from tools.rate.train import FITS, folder


def pooled_times(events, n):
    keys = ["tag", "material", "density", "n_atoms", "level", "meter", "T_K", "parent"]
    sub = events[events.fit.isin(FITS[:n])]
    counts = sub.groupby("tag").fit.nunique()
    sub = sub[sub.tag.isin(counts[counts == n].index)]
    if not len(sub):
        return None
    groups = sub.groupby(keys)
    assert (groups.size() == n).all() and (groups.md_ps.std().fillna(0) < 1.0e-6).all()
    return groups[["md_ps", "pred_ps", "md_p", "pred_p"]].mean().reset_index().assign(fit=n)


def pooled_sites(tag, n, capture):
    dirs = [folder(tag, seed) for seed in FITS[:n]]
    records = []
    for group in ("dev", "blind", "near16", "near80"):
        for p in sorted((dirs[0] / group).glob("*.npz")):
            maps = []
            for d in dirs:
                with np.load(d / group / p.name) as a:
                    if not maps:
                        if not a["mass"].sum():
                            break
                        history = a["history"]
                        mass = a["mass"]
                        key = int(a["parent"])
                    else:
                        np.testing.assert_array_equal(mass, a["mass"])
                        np.testing.assert_allclose(history, a["history"], atol=2.0e-6)
                    maps.append(a["site"])
            if not maps:
                continue
            assert len(maps) == n
            c = capture(np.mean(maps, axis=0), mass)
            h = capture(history, mass)
            records.append(
                dict(
                    tag=tag,
                    fit=n,
                    group=group,
                    parent=key,
                    window=group[4:] if group.startswith("near") else "free",
                    order=c[0],
                    joint=c[1],
                    spatial=c[2],
                    history=h[0],
                    joint_gain=c[1] - h[0],
                    spatial_gain=c[2] - h[0],
                )
            )
    assert len(records) == 115
    return pd.DataFrame(records)


def ensemble(kind, dest, events, write, curve_scores, capture):
    tables = []
    sites = []
    for n in (3, 10):
        pooled = pooled_times(events, n)
        if pooled is None:
            continue
        tables.append(pooled)
        if kind == "main":
            for tag in pooled.tag.unique():
                path = dest / "parts" / f"ensemble-{tag}-{n}.csv"
                if not path.exists() or any(
                    (folder(tag, s) / "done.json").stat().st_mtime > path.stat().st_mtime
                    for s in FITS[:n]
                ):
                    write(pooled_sites(tag, n, capture), path)
                sites.append(pd.read_csv(path, dtype={"window": str}))
    if tables:
        curves, scores = curve_scores(pd.concat(tables, ignore_index=True))
        for name, d in (("ensemble_curves", curves), ("ensemble_scores", scores)):
            write(d.rename(columns={"fit": "models"}), dest / f"{name}.csv")
    if sites:
        all_sites = pd.concat(sites, ignore_index=True).rename(columns={"fit": "models"})
        write(all_sites, dest / "ensemble_sites.csv")
        keys = ["tag", "models", "window"]
        agg = all_sites.groupby(keys)[
            ["order", "joint", "spatial", "history", "joint_gain", "spatial_gain"]
        ].mean()
        write(agg.reset_index(), dest / "ensemble_localization.csv")
