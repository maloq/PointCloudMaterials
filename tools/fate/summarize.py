"""Join per-path measurements to the held-out PTM, then aggregate by melt and temperature."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from fibwm.data import check_clock
from tools.fate.atoms import ROOT, N
from tools.fate.lineage import analyze, disorientation
from tools.fate.stages import events

OUT = ROOT / "report"
KEY = ["material", "temperature", "band", "unit", "parent"]
SERIES = ["mode", "meter"]
NAMES = ["joint", "spatial"]


def band(mat, temp):
    if mat == "LJ":
        return "cold" if temp <= 0.12 else "hot" if temp >= 0.595 else "middle"
    lo, hi = (350, 1200) if mat == "Ni" else (240, 850)
    return "cold" if temp < lo else "hot" if temp > hi else "middle"


def collect(p):
    with np.load(p) as g:
        mat, temp, parent, unit = [
            g[k].item() for k in ("material", "temperature", "parent", "unit")
        ]
        n = int(g["forecast_steps"])
        ticks = g["ticks"]
        if mat == "LJ":
            assert np.all(np.diff(ticks) == 25) and g["step_tau"] == 0.1 and n == 600
        else:
            check_clock(ticks, g["md_step_ps"])
            assert g["checked"] and g["step_ps"] == 0.1
        assert len(ticks) == n + 17
        meta = dict(
            material=mat,
            temperature=temp,
            parent=parent,
            unit=unit,
            band=band(mat, temp),
            history_fields=16,
            history_time=1.6,
            forecast_steps=n,
            forecast_time=n * 0.1,
            step=0.1,
        )
        mass = g["mass"]
        trace, attempts = analyze(g)
        atom = {
            **meta,
            **trace,
            "initial_pct": 100 * mass[16, 1] / N,
            "initial5": int((mass[12:17, 1] >= 0.05 * N).all()),
        }
    rows = [dict(**meta, mode="md", meter="PTM", fit=0, draw=0, **events(mass[17:] / N))]
    if mat != "LJ":
        with np.load(ROOT / "real" / p.name) as a:
            assert a["parent"] == parent and a["meters"].tolist() == NAMES
            np.testing.assert_array_equal(a["ticks"], ticks)
            np.testing.assert_array_equal(a["truth"], mass[:, 1])
            y = a["flow"]
            assert y.shape == (n + 16, 2, 4)
            for j, name in enumerate(NAMES):
                rows.append(
                    dict(**meta, mode="read", meter=name, fit=0, draw=0, **events(y[16:, j]))
                )
        tags = ["base", "time16", "flat16", "thermal16"] if meta["band"] != "middle" else ["base"]
        for tag in tags:
            for fit in (42, 137, 777):
                with np.load(ROOT / "free" / tag / str(fit) / f"{parent}.npz") as a:
                    assert a["tag"] == tag and a["fit"] == fit and a["meters"].tolist() == NAMES
                    assert (
                        a["parent"] == parent and a["temperature"] == temp and a["material"] == mat
                    )
                    np.testing.assert_array_equal(a["ticks"], ticks[:17])
                    np.testing.assert_array_equal(a["truth"], mass[17:, 1] / N)
                    y = a["flow"]
                    assert y.shape == (8, n, 2, 4)
                    for i in range(len(y)):
                        for j, name in enumerate(NAMES):
                            rows.append(
                                dict(
                                    **meta,
                                    mode=tag,
                                    meter=name,
                                    fit=fit,
                                    draw=i,
                                    **events(y[i, :, j]),
                                )
                            )
    return atom, attempts, rows


def angles(trials):
    """Match between-parent controls at the same temperature within each PTM phase."""
    subs = trials[trials.orient_type.fillna(0) > 0].copy()
    rng = np.random.default_rng(12811)
    result = []
    for (_, _, kind), d in subs.groupby(["material", "temperature", "orient_type"]):
        a, b = [d[[f"{name}{i}" for i in range(4)]].to_numpy(float) for name in "ab"]
        d = d.copy()
        d["angle"] = disorientation(a, b, kind)
        ctrl = np.full(len(d), np.nan)
        parents = d.parent.to_numpy()
        if len(set(parents)) > 1:
            for who in set(parents):
                use = parents == who
                candidates = np.flatnonzero(~use)
                sample = rng.choice(candidates, size=use.sum(), replace=True)
                ctrl[use] = disorientation(a[use], b[sample], kind)
        d["other_angle"] = ctrl
        result.append(d[KEY + ["index", "orient_type", "angle", "other_angle"]])
    return pd.concat(result, ignore_index=True)


def summary(d):
    f = d[d.complete]
    u = d[d.t5 > 0]
    h = d[d.t10 > 0]
    conflict = f.first_exit.value_counts()
    return pd.Series(
        dict(
            parents=d.parent.nunique(),
            paths=len(d),
            t1=int((d.t1 > 0).sum()),
            large=int((d.large > 0).sum()),
            persistent=int((d.persistent > 0).sum()),
            t5=len(u),
            t10=len(h),
            p5=len(u) / len(d),
            p10=len(h) / len(d),
            complete=len(f),
            censored=len(u) - len(f),
            hit8=int(f.hit8.sum()),
            p_hit8=f.hit8.mean(),
            early_partial_hits=int((u[~u.complete].up >= 0).sum()),
            stay16=u.stay16.mean(),
            stay80=f.stay80.mean(),
            delta8=f.delta8.median(),
            rise=conflict.get("rise", 0),
            drop=conflict.get("drop", 0),
            between=conflict.get("between", 0),
            drop8=int(f.drop8.sum()),
            return8=int(f.return8.sum()),
            at5_big=f.at5_big.mean(),
            at5_aged=f.at5_aged.mean(),
            early4=d.early4.mean(),
            early30=d.early30.mean(),
            median5=u.t5.median() * 0.1,
            median10=h.t10.median() * 0.1,
            lag=((h.t10 - h.t5) * 0.1).median(),
            delayed=int(((h.t10 - h.t5) > 80).sum()),
        )
    )


def trials_summary(atom, trials):
    out = []
    for key, a in atom.groupby(KEY[:2]):
        d = trials[trials.parent.isin(a.parent) & (trials.start_size < 30)]
        first = d.sort_values(["frame", "index"]).drop_duplicates("parent")
        for sample, f in [
            ("all", d),
            ("first", first),
            ("8-11", d[d.start_size <= 11]),
            ("12-19", d[d.start_size.between(12, 19)]),
            ("20-29", d[d.start_size >= 20]),
        ]:
            seen = f[f.hit30.notna()]
            out.append(
                dict(
                    material=key[0],
                    temperature=key[1],
                    sample=sample,
                    melts=len(a),
                    observed=f.parent.nunique(),
                    trials=len(f),
                    birth4_rate=a.birth4.sum() / (a.exposure.sum() * 0.1),
                    entry8_rate=a.entry8.sum() / (a.exposure.sum() * 0.1),
                    loss4_rate=a.loss4.sum() / (a.exposure.sum() * 0.1),
                    merge4_rate=a.merge4.sum() / (a.exposure.sum() * 0.1),
                    alive4=f.alive4.mean(),
                    alive16=f.alive16.mean(),
                    alive80=f.alive80.mean(),
                    core16=f.core16.mean(),
                    local16=f.local16.mean(),
                    ctrl=f.control16.mean(),
                    disjoint=f.site_disjoint.mean(),
                    broken=f.core_back.count(),
                    back=f.core_back.mean(),
                    vacant=f.site_back.count(),
                    site_back=f.site_back.mean(),
                    eligible=len(seen),
                    hit=int(seen.hit30.sum()),
                    growth=seen.hit30.mean(),
                    via_merge=seen.via_merge.mean(),
                    merged=seen["merge"].mean(),
                    split=seen.split.mean(),
                    direct30=a.direct30.sum(),
                )
            )
    return pd.DataFrame(out)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    files = sorted((ROOT / "groups").glob("*.npz"))
    assert len(files) == 352
    atoms, trials, rows = [], [], []
    with ProcessPoolExecutor(max_workers=16) as pool:
        for a, tr, r in pool.map(collect, files):
            atoms.append(a)
            if tr:
                trials.append(pd.DataFrame(tr).assign(**{k: a[k] for k in KEY}))
            rows.extend(r)
            if len(atoms) % 25 == 0:
                print(len(atoms), flush=True)
    atom = pd.DataFrame(atoms)
    trials = pd.concat(trials, ignore_index=True)
    assert atom.parent.nunique() == len(atom)
    turns = angles(trials)
    trials = trials.drop(columns=[f"{x}{i}" for x in "ab" for i in range(4)])
    d = pd.DataFrame(rows)
    assert not d.duplicated(["parent", "mode", "meter", "fit", "draw"]).any()
    assert len(d) == 352 + 320 + 1056 * 8 * 2
    for name, val in [
        ("atoms", atom),
        ("orientations", turns),
        ("events", d),
        ("trials", trials),
        ("kinetics", trials_summary(atom, trials)),
    ]:
        val.to_csv(
            OUT / (name + ".csv" + (".gz" if name in ("events", "trials") else "")), index=False
        )
    for name, keys in [
        ("temperature", ["temperature"]),
        ("branches", ["band"]),
        ("seeds", ["band", "fit"]),
    ]:
        table = d.groupby(["material", *keys, *SERIES]).apply(summary, include_groups=False)
        table.to_csv(OUT / f"{name}.csv", float_format="%.8g")
    print("END", len(d), len(trials), len(turns), flush=True)


if __name__ == "__main__":
    main()
