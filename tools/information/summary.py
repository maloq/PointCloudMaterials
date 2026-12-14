"""Report parent-level and within-temperature accuracy, paired effects and residuals."""

import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from tools.information.fit import REPORT, SEEDS
from tools.information.predict import PROBES, parents
from tools.information.noise import CHECK, OBS

IDS = ["material", "model", "level", "lag", "draw", "physical", "size"]
META = [
    "parent",
    "temperature",
    "event",
    "event32",
    "time",
    "unit",
    "max0",
    "age",
    "history",
    "history_fields",
    "step",
    "forecast_steps",
    "horizon",
    "elapsed",
]


def write(x, path):
    REPORT.mkdir(exist_ok=True, parents=True)
    x.to_csv(REPORT / (path + ".csv"), index=False, float_format="%.8g")


def ci(a):
    x = np.asarray(a)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    bits = np.random.default_rng(11673).integers(len(x), size=(3000, len(x)))
    return np.quantile(x[bits].mean(1), [0.025, 0.975])


def auc(y, v):
    y = y.astype(bool)
    n = y.sum()
    return (
        (rankdata(v)[y].sum() - n * (n + 1) * 0.5) / (n * (len(y) - n))
        if 0 < n < len(y)
        else np.nan
    )


def concordance(g):
    num = cnt = 0
    for _, v in g.groupby("temperature"):
        t, p = v.time.to_numpy(), v.estimate.to_numpy()
        i, j = np.where(t[:, None] < t[None, :])
        num += sum((p[i] < p[j]) + 0.5 * (p[i] == p[j]))
        cnt += len(i)
    return (num / cnt if cnt else np.nan), cnt


def metrics(x, by=IDS):
    rows = []
    for group, g in x.groupby(by):
        v = g[g.event == 1]
        early = g[g.time > 32]
        concord, pairs = concordance(g)
        lo, hi = ci(v.site)
        rows.append(
            dict(
                zip(by, group),
                n=len(g),
                events=len(v),
                early=g.event32.sum(),
                unit=g.unit.iloc[0],
                site=v.site.mean(),
                site_lo=lo,
                site_hi=hi,
                top10=v.top10.mean(),
                late_site=early.site.mean(),
                late_events=early.event.sum(),
                late_n=len(early),
                late_brier=((early.p - early.event) ** 2).mean(),
                late_mae=(early.estimate - early.time).abs().mean(),
                brier32=((g.p32 - g.event32) ** 2).mean(),
                brier=((g.p - g.event) ** 2).mean(),
                auc=auc(g.event.to_numpy(), g.p.to_numpy()),
                auc32=auc(g.event32.to_numpy(), g.p32.to_numpy()),
                mae=(g.estimate - g.time).abs().mean(),
                mae_hits=(v.estimate - v.time).abs().mean(),
                rmse=np.sqrt(((g.estimate - g.time) ** 2).mean()),
                pair_concordance=concord,
                pairs=pairs,
                observed=g.event.mean(),
                predicted=g.p.mean(),
                observed_time=g.time.mean(),
                predicted_time=g.estimate.mean(),
            )
        )
    return pd.DataFrame(rows)


def scores():
    paths = sorted(PROBES.glob("*_30.csv.gz"))
    raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    # A single run and a four-draw ensemble are separate estimands. Report mean loss
    # across trained models, never count fits as new experimental parents.
    assert not raw.duplicated(IDS + ["parent", "fit"]).any()
    assert (raw[raw.model != "input"].groupby(IDS).fit.nunique() == 3).all()
    raw["brier"] = (raw.event - raw.p) ** 2
    raw["brier32"] = (raw.event32 - raw.p32) ** 2
    raw["ae"] = abs(raw.estimate - raw.time)
    byfit = metrics(raw, IDS + ["fit"])
    write(byfit, "scores_fits")
    mean = raw.groupby(IDS + META, as_index=False)[
        ["p", "p32", "estimate", "site", "top10", "ae", "brier", "brier32"]
    ].mean()
    mean.to_csv(REPORT / "parents.csv.gz", index=False)
    overview = metrics(mean)
    # For p and time, separate errors of the ensemble across training fits from mean fit errors.
    overall = byfit.groupby(IDS, as_index=False)[
        ["brier32", "brier", "mae", "auc", "pair_concordance"]
    ].mean()
    write(overview.merge(overall, on=IDS, suffixes=("", "_mean_fit")), "scores")
    breakdown = mean.groupby(IDS + ["temperature"], as_index=False)[
        ["event", "p", "time", "estimate", "site", "top10", "ae"]
    ].mean()
    write(breakdown, "temperatures")
    effects(mean)
    rates = sorted(PROBES.glob("*_rates.csv"))
    if rates:
        r = pd.concat([pd.read_csv(x) for x in rates], ignore_index=True)
        write(
            r[r.blind]
            .groupby(["material", "model"], as_index=False)[
                [
                    "init_s",
                    "init_e",
                    "init_m",
                    "op_s",
                    "op_e",
                    "op_m",
                    "state",
                    "op",
                    "env",
                    "slow_state",
                    "slow_env",
                ]
            ]
            .mean(),
            "rates",
        )
    print("SCORES", len(mean), flush=True)


def effects(mean):
    scores = mean[(~mean.physical) & mean.draw.isin(["static", "mean4"])]
    rows = []
    for m, d in scores.groupby("material"):
        base = d[d.level == "2_fields"].set_index("parent")
        ref = "native" if m == "LJ" else "hard_all"
        for (tag, level, k), q in d.groupby(["model", "level", "lag"]):
            if not len(base):
                continue
            g = q.set_index("parent")
            comparisons = {"spheres": base}
            if level == "4_state":
                comparisons["initial"] = d[(d.model == tag) & (d.level == "3_state")].set_index(
                    "parent"
                )
            if level == "5_decode":
                comparisons["state"] = d[
                    (d.model == tag) & (d.level == ("4_state" if k else "3_state")) & (d.lag == k)
                ].set_index("parent")
            if level.startswith("6_"):
                comparisons["decoded32"] = d[
                    (d.model == tag) & (d.level == "5_decode") & (d.lag == 320)
                ].set_index("parent")
            if tag != "input":
                key = tag.removeprefix("native_")
                prior = ref + ("_fresh" if m == "LJ" else "") if key == "ou" else ref
                if key == "ou" and m != "LJ":
                    prior = "fresh"
                if tag != prior:
                    comparisons[prior] = d[
                        (d.model == prior) & (d.level == level) & (d.lag == k)
                    ].set_index("parent")
            for name, b in comparisons.items():
                if not len(b):
                    continue
                assert set(b.index) == set(g.index)
                for key in ("site", "top10", "brier", "brier32", "ae"):
                    delta = (g[key] - b[key]).dropna()
                    lo, hi = ci(delta)
                    groups = g.loc[delta.index, "temperature"]
                    # Bootstrap all melts within a temperature together as a sensitivity check.
                    bytemp = delta.groupby(groups).agg(["sum", "count"])
                    if len(bytemp):
                        j = np.random.default_rng(8021).integers(
                            len(bytemp), size=(3000, len(bytemp))
                        )
                        v = bytemp.to_numpy()[j].sum(1)
                        a, c = np.quantile(v[:, 0] / v[:, 1], [0.025, 0.975])
                    else:
                        a = c = np.nan
                    rows.append(
                        dict(
                            material=m,
                            model=tag,
                            level=level,
                            lag=k,
                            relative_to=name,
                            metric=key,
                            n=len(delta),
                            mean=delta.mean(),
                            lo=lo,
                            hi=hi,
                            temp_lo=a,
                            temp_hi=c,
                        )
                    )
    write(pd.DataFrame(rows), "effects")


def mse(matrix, w, p, d):
    # Evaluate each held-out parent from its own standardized second moments.
    right = matrix[:, d, d]
    cross = matrix[:, p, d]
    x = matrix[:, p][:, :, p]
    return right - 2 * cross @ w + np.einsum("i,bij,j->b", w, x, w)


def residual_scores(gram, learn, layout):
    n, r, h = layout
    total = n + r + h
    if min(n, r, h) < 1 or gram.shape[-2:] != (total + 6, total + 6):
        raise ValueError("Invalid feature layout in residual test")
    source = gram[learn].mean(0)
    out = {}
    for i, channel in enumerate(OBS):
        col = total + i
        mse0 = gram[~learn, col, col]
        out[channel, "raw"] = mse0
        out[channel, "persistence"] = gram[~learn, col + 3, col + 3]
        for k, last in (("current", n), ("recent", n + r), ("older", total)):
            p = np.arange(last)
            cov = source[:last, :last]
            w = np.linalg.solve(
                cov + 0.01 * np.diag(cov.diagonal().clip(min=1.0e-10)), source[:last, col]
            )
            out[channel, k] = mse(gram[~learn], w, p, col)
    return out


def residual():
    panels = pd.concat([parents(False), parents(True)]).set_index("parent")
    records = []
    for p in sorted(CHECK.glob("*.npz")):
        with np.load(p) as z:
            g = panels.loc[z["parent"]]
            assert g.index.is_unique and np.isfinite(z["gram"]).all()
            for mat in g.material.unique():
                sub = g[g.material == mat]
                a = z["gram"][(g.material == mat).to_numpy()]
                vals = residual_scores(a, ~sub.blind.to_numpy(), z["layout"])
                for key in OBS:
                    for j, parent in enumerate(sub.index[sub.blind]):
                        v = {k: v[j] for (ch, k), v in vals.items() if ch == key}
                        records.append(
                            dict(
                                material=mat,
                                parent=parent,
                                fit=int(z["fit"]),
                                model=str(z["model"]),
                                channel=key,
                                **v,
                            )
                        )
    r = pd.DataFrame(records)
    r.to_csv(REPORT / "residual_parents.csv.gz", index=False)
    by = ["material", "model", "channel"]
    rows = []
    for group, x in r.groupby(by):
        g = x.groupby("parent").mean(numeric_only=True)
        for previous, key in (
            ("persistence", "raw"),
            ("raw", "current"),
            ("current", "recent"),
            ("recent", "older"),
        ):
            j = np.random.default_rng(81).integers(len(g), size=(3000, len(g)))
            lo, hi = np.quantile(
                1 - g[key].to_numpy()[j].mean(1) / g[previous].to_numpy()[j].mean(1), [0.025, 0.975]
            )
            rows.append(
                dict(
                    zip(by, group),
                    n=len(g),
                    previous=previous,
                    next=key,
                    mse=g[key].mean(),
                    gain=1 - g[key].mean() / g[previous].mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    write(pd.DataFrame(rows), "residual")


def noise():
    residual()
    for filename, by in (
        ("noise", ["material", "model", "kind", "channel"]),
        ("time", ["material", "model", "phase"]),
    ):
        d = pd.concat(
            [pd.read_csv(p) for p in sorted(CHECK.glob("*_" + filename + ".csv"))],
            ignore_index=True,
        )
        d = d[d.blind]
        if filename == "time":
            d = d[d.atoms >= 3]
        x = d.groupby(by + ["parent"], as_index=False).mean(numeric_only=True)
        x.to_csv(REPORT / (filename + "_parents.csv.gz"), index=False)
        grouped = x.groupby(by)
        write(
            grouped.mean(numeric_only=True)
            .drop(columns=["parent", "fit", "blind"])
            .join(grouped.size().rename("n"))
            .reset_index(),
            filename,
        )
    print("NOISE", len(x), flush=True)


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True, parents=True)
    for job in sys.argv[1:] or ("scores", "noise"):
        {"scores": scores, "noise": noise}[job]()
