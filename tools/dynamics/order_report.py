"""Audit pre-order in MD and in frozen codes with the melt as the sampling unit."""

from pathlib import Path
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from fibwm.data import check_clock
from tools.dynamics.precursor import OUT, ROOT

REPORT = Path("dynamics/report")
K = ["material", "temperature", "parent"]


def ci(sample):
    x = np.asarray(sample)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    return tuple(np.quantile(x, [0.025, 0.975]))


def indices(n):
    return np.random.default_rng(4519).integers(n, size=(3000, n))


def average(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0)
    lo, hi = ci(a[indices(len(a))].mean(1))
    return dict(n=len(a), mean=a.mean(), lo=lo, hi=hi, positive=(a > 0).mean())


def paired(table, by, kind, a, b, metrics, n=1):
    out = []
    for group, g in table.groupby(by):
        left = g[(g[kind] == a) & (g.n >= n)].set_index("parent")
        right = g[(g[kind] == b) & (g.n >= n)].set_index("parent")
        matched = left.index.intersection(right.index)
        if not len(matched):
            continue
        assert left.index.is_unique and right.index.is_unique
        for key in metrics:
            x, y = left.loc[matched, key], right.loc[matched, key]
            out.append(
                dict(
                    zip(by, group),
                    metric=key,
                    first=x.mean(),
                    other=y.mean(),
                    minimum=n,
                    **average(x - y),
                )
            )
    return pd.DataFrame(out)


def tables():
    raw = defaultdict(list)
    for p in sorted(OUT.glob("*.npz")):
        with (
            np.load(p) as z,
            np.load(ROOT / "groups" / p.name) as g,
            np.load(ROOT / "front" / p.name) as f,
        ):
            assert z["parent"] == g["parent"] == f["parent"]
            check_clock(z["ticks"], z["md_step_ps"])
            np.testing.assert_array_equal(z["ticks"], f["ticks"])
            np.testing.assert_array_equal(z["ticks"], g["ticks"])
            attrs = {k: z[k].item() for k in K}
            marks = json.loads(str(z["marks"]))
            off, size = g["offsets"], g["size"]

            def maximum(t):
                return int(size[off[t] : off[t + 1]].max(initial=0))

            raw["cohort"].append(dict(**attrs, **marks))
            for key, source in (
                ("before", z),
                ("shells", z),
                ("cover", z),
                ("layers", f),
                ("front", f),
            ):
                for d in json.loads(str(source[key])):
                    if key == "before":
                        t = marks[str(d["level"])] - d["lag"]
                        d["largest"] = maximum(t)
                    raw[key].append(dict(**attrs, **d))
            for t, lag, pop, key, np_, nt, fp, ft in json.loads(str(z["prospective"])):
                raw["landmarks"].append(
                    dict(
                        **attrs,
                        time=t,
                        largest=maximum(t),
                        lag=lag,
                        pop=pop,
                        key=key,
                        exposed=np_,
                        eligible=nt,
                        hits=fp,
                        events=ft,
                    )
                )
    return {k: pd.DataFrame(r) for k, r in raw.items()}


def risk(d, by):
    # Mantel-Haenszel risk ratio. Each row is a time within a parent (and a radial bin on the surface).
    out = []
    for group, g in d.groupby(by):
        p, q, a, b = (g[k] for k in ("exposed", "eligible", "hits", "events"))
        assert ((b >= a) & (q >= p) & (p >= a) & (q - p >= b - a)).all()
        w = (p / q.clip(lower=1)).to_numpy()
        v = g.assign(num=a * (1 - w), den=(b - a) * w, expected=b * w)
        cols = ["exposed", "eligible", "hits", "events", "num", "den", "expected"]
        t = v.groupby("parent")[cols].sum()
        s = t.sum()
        if not s.exposed or not (s.eligible - s.exposed):
            continue
        res = t[["num", "den"]].values[indices(len(t))].sum(1)
        lo, hi = ci(res[res[:, 1] > 0, 0] / res[res[:, 1] > 0, 1])
        out.append(
            dict(
                zip(by, group),
                parents=len(t),
                active=int((t.events > 0).sum()),
                strata=len(g),
                **s.to_dict(),
                fraction=s.hits / s.exposed,
                other=(s.events - s.hits) / (s.eligible - s.exposed),
                rr=s.num / s.den if s.den > 0 else np.nan,
                lo=lo,
                hi=hi,
                enrichment=s.hits / s.expected if s.expected > 0 else np.nan,
            )
        )
    return pd.DataFrame(out)


def write(d, name):
    REPORT.mkdir(exist_ok=True, parents=True)
    d.to_csv(REPORT / (name + ".csv"), index=False, float_format="%.8g")


def md():
    a = tables()
    assert a["cohort"].parent.nunique() == 160
    REPORT.mkdir(exist_ok=True, parents=True)
    for name, d in a.items():
        d.to_csv(REPORT / (name + ".csv.gz"), index=False, float_format="%.8g")
    fields = ["pre", "strict", "relaxed", "masked", "score", "clean_score", "mobile"]
    b = a["before"]
    by = ["material", "level", "lag", "pop"]
    write(
        pd.concat(
            [
                paired(x, by, "group", "future", "rest", fields, n).assign(scope=scope)
                for scope, x in [("all", b), ("under8", b[b.largest < 8])]
                for n in (1, 3)
            ]
        ),
        "before_pairs",
    )
    write(paired(a["shells"], ["material", "level"], "layer", 0, 4, fields), "shell_pairs")
    write(
        paired(a["layers"], ["material", "age"], "group", "near", "far", fields[:2] + fields[3:6]),
        "front_pairs",
    )
    v = a["cover"]
    write(
        pd.DataFrame(
            [
                dict(
                    material=m,
                    level=l,
                    key=k,
                    surface=g.covered.mean(),
                    null=g.null.mean(),
                    **average(g.covered - g.null),
                )
                for (m, l, k), g in v.groupby(["material", "level", "metric"])
            ]
        ),
        "surface",
    )
    u = a["landmarks"]
    write(
        pd.concat(
            [
                risk(x, ["material", "pop", "key", "lag"]).assign(scope=scope)
                for scope, x in [
                    ("all", u),
                    ("under8", u[u.largest < 8]),
                    ("under4", u[u.largest < 4]),
                ]
            ]
        ),
        "forward",
    )
    write(risk(a["front"], ["material", "age", "key", "lag"]), "incorporation")
    print("ORDER", [(k, len(d)) for k, d in a.items()], flush=True)


def read(name, expected):
    files = sorted(Path("dynamics", name).glob("*.csv.gz"))
    assert len(files) == expected, (name, len(files))
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def maps():
    by = ["material", "signal", "mode", "point", "source", "code"]
    for folder in ("maps_blind", "maps"):
        data = read(folder, 18)
        assert data.fit.nunique() == 3 and data.parent.nunique() == 160
        d = data.groupby(by + ["parent", "temperature"], as_index=False)[
            ["auc", "shell", "site", "atoms"]
        ].mean()
        d.to_csv(REPORT / (folder + ".csv.gz"), index=False, float_format="%.8g")
        rows = []
        for group, g in d.groupby(by):
            for key in ["auc", "site", "shell"]:
                if g[key].notna().any():
                    rows.append(dict(zip(by, group), metric=key, **average(g[key])))
        write(pd.DataFrame(rows), folder + "_summary")
        r = (
            d[(d.point == "core") & (d.code == "decode")]
            .pivot(index=["material", "mode", "signal", "parent"], columns="source", values="auc")
            .dropna()
            .reset_index()
        )
        write(
            pd.DataFrame(
                [
                    dict(material=m, mode=t, signal=s, source=k, **average(g[k] - g["copy"]))
                    for (m, t, s), g in r.groupby(["material", "mode", "signal"])
                    for k in ("rollout", "ensemble", "current")
                ]
            ),
            folder + "_effects",
        )
    print("MAPS", len(d), flush=True)


def changes():
    d = read("changes", 18)
    by = ["material", "mode", "region", "source"]
    keys = ["loss", "persistence", "skill", "alignment", "auc", "shell_auc"]
    g = d.groupby(by + ["parent", "temperature"], as_index=False)[keys].mean()
    g.to_csv(REPORT / "changes.csv.gz", index=False, float_format="%.8g")
    rows = []
    for group, x in g.groupby(by):
        mat, mode, region, source = group
        ref = g[
            (g.material == mat) & (g["mode"] == mode) & (g.region == region) & (g.source == "copy")
        ].set_index("parent")
        x = x.set_index("parent")
        for key in ["skill", "alignment", "auc", "shell_auc"]:
            value = x[key]
            if key.endswith("auc"):
                paired = value - ref[key]
                value = value[paired.notna()]
                rows.append(dict(zip(by, group), metric=key + "_diff", **average(paired)))
            rows.append(dict(zip(by, group), metric=key, **average(value)))
    write(pd.DataFrame(rows), "changes_summary")
    print("CHANGES", len(g), flush=True)


if __name__ == "__main__":
    import sys

    for cmd in sys.argv[1:] or ("md", "maps", "changes"):
        {"md": md, "maps": maps, "changes": changes}[cmd]()
