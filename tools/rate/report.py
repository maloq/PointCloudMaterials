"""Report completed paired comparisons only. No selection by the held-out results."""

import json
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from fibwm import timing, STEP_PS
from fibwm.data import check_clock
from tools.rate.ensemble import ensemble
from tools.rate.train import ROOT, FITS, CONFIRM, folder, matrix
from ttt.evaluate import THRESHOLDS

OUT = ROOT / "report"
EXPECTED = {"main": 58, "transfer": 80, "large": 9}
MODES = ("joint", "spatial")


def capture(scores, mass):
    """Fractional tie handling at 51/512 or the analogous count on another grid."""
    size = round(len(mass) * 0.1)
    v = np.partition(scores, -size, axis=-1)[..., -size, None]
    higher = scores > v
    equal = scores == v
    w = (size - higher.sum(-1, keepdims=True)) / np.maximum(1, equal.sum(-1, keepdims=True))
    return ((higher + w * equal) * mass).sum(-1) / mass.sum()


def summarize_site(r, window, meta):
    mass = r["mass"]
    if not mass.sum() > 0:
        raise ValueError("Missing growing nucleus")
    c = capture(r["site"], mass)
    h = capture(r["history"], mass)
    v = r["rate_maps"]
    by_bits = capture(v.sum(-1), mass)
    by_mem = capture(v[..., 2], mass)
    out = dict(
        **meta,
        window=window,
        random=round(len(mass) * 0.1) / len(mass),
        order=c[0],
        joint=c[1],
        spatial=c[2],
        history=h[0],
        joint_history=h[1],
        spatial_history=h[2],
        joint_gain=c[1] - h[0],
        spatial_gain=c[2] - h[0],
        order_gain=c[0] - h[0],
        meter_gain=c[2] - c[1],
        by_initial_bits=by_bits[0],
        by_initial_memory=by_mem[0],
        by_final_bits=by_bits[-1],
        by_final_memory=by_mem[-1],
    )
    if window == "free":
        for i, k in enumerate((80, 16, 1)):
            if meta["onset"] > k:
                out[f"bits_before_{k}"] = by_bits[5 + i]
                out[f"memory_before_{k}"] = by_mem[5 + i]
    return out


def evaluate_fit(tag, seed, kind):
    root = folder(tag, seed)
    data = json.loads((root / "ready.json").read_text())
    mark = json.loads((root / ("done.json" if kind == "main" else kind + ".json")).read_text())
    cfg = data["config"]
    rows, events, sites, lags = [], [], [], []
    for group in mark["groups"]:
        for p in sorted((root / group).glob("*.npz")):
            with np.load(p) as r:
                n = int(r["forecast_steps"])
                check_clock(r["ticks"], float(r["step_md_ps"]))
                np.testing.assert_allclose(np.diff(r["time_ps"]), STEP_PS, atol=1.0e-10)
                assert all(r[k] == v for k, v in timing(16, n).items())
                assert tuple(r["levels"]) == THRESHOLDS and r["tag"] == tag and r["fit"] == seed
                n_atoms = int(r["n_atoms"])
                origin = dict(
                    tag=tag,
                    fit=seed,
                    group=group,
                    material=str(r["material"]),
                    density=float(r["density"]),
                    T_K=int(r["T_K"]),
                    parent=int(r["parent"]),
                    n_atoms=n_atoms,
                    **timing(16, n),
                )
                side = int(r["side"])
                nc = side**3
                rates = r["op"]
                cost = rates.sum(-1)
                state = r["initial"].sum(-1).mean()
                ctx = r["env"].mean()
                g = r["global_state_bits"].mean() + r["global_env_bits"].mean()
                counts = r["counts"] / n_atoms
                flow = r["flow"]
                window = r["lags"]
                md = r["md_correlation"]
                model = r["correlation"].mean(0)
                offset = float((state + (ctx + g) / nc))
                bank = r["bank"]
                measures = dict(
                    state_bpc=state,
                    env_bits=ctx,
                    collective_bits=g,
                    op_bpc=cost.mean(),
                    scalar_bpc=rates[:, 0].mean(),
                    fast_bpc=rates[:, 1].mean(),
                    memory_bpc=rates[:, 2].mean(),
                    first_bpc=cost[0],
                    time_sd_bpc=cost.std(),
                    bank_change_sd=np.diff(bank, axis=1).std(1).mean(),
                    max_bank=bank.max(),
                    avg_bank=bank.mean(),
                    op_80=cost[:80].mean(),
                    total_bpc_80=offset + cost[:80].sum(),
                    total_per_atom=(offset + cost.sum()) * nc / n_atoms,
                    peak10_share=r["op_peak_share"].mean(),
                    end_bank=r["bank"][:, -1].mean(),
                    corr_mae=np.abs(model - md).mean(),
                    corr_local_mae=np.abs(model[:, 0] - md[:, 0]).mean(),
                    corr_persist_local_mae=np.abs(1.0 - md[:, 0]).mean(),
                    small_md=counts[:, 2].mean(),
                    enter_md=counts[:, 3].mean(),
                    exit_md=counts[:, 4].mean(),
                )
                for j, name in enumerate(MODES):
                    small = flow[:, j, 0]
                    measures[f"{name}_small"] = small.mean()
                    measures[f"{name}_small_mae"] = np.abs(small - counts[:, 2]).mean()
                    measures[f"{name}_small_change_mae"] = np.abs(
                        np.diff(small) - np.diff(counts[:, 2])
                    ).mean()
                    measures[f"{name}_md_bulk_mae"] = np.abs(
                        r["md_meter"][:, j, 1] - counts[window - 1, 0]
                    ).mean()
                rows.append(
                    dict(
                        **origin,
                        **measures,
                        allocation=cfg.get("allocation", "none"),
                        target_bpc=cfg.get("bits", np.nan)
                        if cfg.get("allocation", "none") != "none"
                        else np.nan,
                    )
                )
                for i, k in enumerate(window):
                    diff = np.abs(model[i] - md[i])
                    lags.append(
                        dict(
                            **origin,
                            lag_steps=k,
                            lag_ps=k * STEP_PS,
                            local_mae=diff[0].mean(),
                            inner_mae=diff[1].mean(),
                            wide_mae=diff[2].mean(),
                            persistence_local_mae=np.abs(1.0 - md[i, 0]).mean(),
                            order6_md=md[i, 0, 1, 8],
                            order6=model[i, 0, 1, 8],
                        )
                    )
                limit = (n - 4) * STEP_PS
                tm = r["t_md"]
                pred = r["t_pred"]
                for i, lev in enumerate(THRESHOLDS):
                    for j, name in enumerate(MODES):
                        x = pred[i, j]
                        events.append(
                            dict(
                                **origin,
                                level=lev,
                                meter=name,
                                censor_ps=limit,
                                md_ps=np.nan_to_num(tm[i], nan=limit),
                                md_p=float(np.isfinite(tm[i])),
                                pred_ps=np.nan_to_num(x, nan=limit).mean(),
                                pred_p=np.isfinite(x).mean(),
                            )
                        )
                if kind == "main" and int(r["onset"]) > 0:
                    onset = int(r["onset"])
                    info = dict(
                        **origin, onset=onset, onset_ps=onset * STEP_PS, shared=int(r["shared"])
                    )
                    sites.append(summarize_site(r, "free", info))
                    for steps in (16, 80):
                        if onset < steps:
                            continue
                        with np.load(root / f"near{steps}" / p.name) as a:
                            assert a["parent"] == origin["parent"] and a["fit"] == seed
                            assert all(a[k] == v for k, v in timing(16, steps).items())
                            np.testing.assert_array_equal(
                                a["history_ticks"], r["ticks"][onset - steps : onset - steps + 17]
                            )
                            np.testing.assert_allclose(a["mass"], r["mass"], atol=1.0e-6)
                            near = dict(info, **timing(16, steps))
                            sites.append(summarize_site(a, str(steps), near))
    assert (
        sorted(row["parent"] for row in rows) == sorted(mark["parents"])
        and len(rows) == EXPECTED[kind]
    )
    if kind == "main":
        assert len(sites) == 39 + 39 + 37
    return dict(melts=rows, events=events, sites=sites, lags=lags)


def curve_scores(data):
    keys = ["tag", "fit", "material", "density", "n_atoms", "level", "meter"]
    curves = (
        data.groupby(keys + ["T_K"])[["md_ps", "pred_ps", "md_p", "pred_p"]].mean().reset_index()
    )
    result = []
    for group, s in curves.groupby(keys):
        x = s.pred_ps.to_numpy()
        y = s.md_ps.to_numpy()
        result.append(
            dict(
                zip(keys, group),
                mae_ps=np.abs(x - y).mean(),
                shape=np.corrcoef(x, y)[0, 1] if min(x.std(), y.std()) > 1.0e-6 else np.nan,
                md_min=s.T_K.iloc[y.argmin()] if np.ptp(y) > 1.0e-6 else np.nan,
                model_min=s.T_K.iloc[x.argmin()] if np.ptp(x) > 1.0e-6 else np.nan,
                prob_mae=np.abs(s.md_p - s.pred_p).mean(),
                bias_ps=np.mean(x - y),
            )
        )
    return curves, pd.DataFrame(result)


def paired(d, keys, metrics):
    rng = np.random.default_rng(5153)
    records = []
    for group, x in d.groupby(keys):
        if not isinstance(group, tuple):
            group = (group,)
        for metric, direction in metrics.items():
            table = x.pivot(index="fit", columns="tag", values=metric)
            for ref in ("base", "flat16", "time16"):
                if ref not in table:
                    continue
                for tag in table:
                    if tag == ref:
                        continue
                    v = (table[tag] - table[ref]).dropna()
                    n = len(v)
                    if n not in (3, 10):
                        continue
                    arr = v.to_numpy()
                    q = rng.integers(n, size=(5000, n))
                    lo, hi = np.quantile(arr[q].mean(1), [0.025, 0.975])
                    p = wilcoxon(arr).pvalue if np.any(arr) else 1.0
                    records.append(
                        dict(
                            zip(keys, group),
                            tag=tag,
                            ref=ref,
                            metric=metric,
                            n=n,
                            delta=arr.mean(),
                            lo=lo,
                            hi=hi,
                            wins=int((arr * direction > 0).sum()),
                            p_w=p,
                        )
                    )
    return records


def write(frame, dest):
    tmp = dest.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.9g")
    tmp.replace(dest)


def report(kind):
    dest = OUT / kind
    dest.mkdir(parents=True, exist_ok=True)
    table = {k: [] for k in ("melts", "events", "sites", "lags")}
    complete = 0
    for tag, seed in matrix():
        if kind != "main" and (seed not in FITS[:3] or tag not in CONFIRM):
            continue
        path = folder(tag, seed) / ("done.json" if kind == "main" else kind + ".json")
        if not path.exists():
            continue
        cache = dest / "parts" / f"{tag}-{seed}"
        cache.mkdir(parents=True, exist_ok=True)
        if (
            not (cache / "ok-v2").exists()
            or (cache / "ok-v2").stat().st_mtime < path.stat().st_mtime
        ):
            for k, rows in evaluate_fit(tag, seed, kind).items():
                if rows:
                    write(pd.DataFrame(rows), cache / f"{k}.csv")
            (cache / "ok-v2").touch()
        for k in table:
            file = cache / f"{k}.csv"
            if file.exists():
                table[k].append(pd.read_csv(file, dtype={"window": str}))
        complete += 1
    if not complete:
        return 0
    for k in table:
        if table[k]:
            table[k] = pd.concat(table[k], ignore_index=True)
            write(table[k], dest / f"{k}.csv")
    curves, scores = curve_scores(table["events"])
    write(curves, dest / "curves.csv")
    write(scores, dest / "scores.csv")
    keys = ["material", "density", "n_atoms"]
    tests = paired(scores, keys + ["meter", "level"], dict(shape=1, mae_ps=-1, prob_mae=-1))
    melts = table["melts"].drop(columns=["T_K", "parent"])
    mean = melts.groupby(["tag", "fit"] + keys).mean(numeric_only=True).reset_index()
    write(mean, dest / "rates.csv")
    tests += paired(mean, keys, dict(corr_mae=-1, joint_small_mae=-1, spatial_small_mae=-1))
    if kind == "main":
        x = table["sites"]
        pooled = pd.concat([x, x.assign(material="both")], ignore_index=True)
        pooled = pooled.drop(columns=["T_K", "parent", "shared"])
        by = (
            pooled.groupby(["tag", "fit", "material", "window"])
            .mean(numeric_only=True)
            .reset_index()
        )
        write(by, dest / "localization.csv")
        tests += paired(
            by, ["material", "window"], dict(joint_gain=1, spatial_gain=1, order_gain=1)
        )
        rng = np.random.default_rng(812)
        boot = []
        for (tag, win), part in x.groupby(["tag", "window"]):
            if part.fit.nunique() not in (3, 10):
                continue
            for cohort, sub in (("all", part), ("no_shared", part[part.shared == 0])):
                if cohort != "all" and win != "free":
                    continue
                for metric in ("order_gain", "joint_gain", "spatial_gain", "meter_gain"):
                    values = sub.groupby("parent")[metric].mean().to_numpy()
                    if not len(values):
                        continue
                    ix = rng.integers(len(values), size=(10000, len(values)))
                    lo, hi = np.quantile(values[ix].mean(1), [0.025, 0.975])
                    boot.append(
                        dict(
                            tag=tag,
                            window=win,
                            cohort=cohort,
                            metric=metric,
                            parents=len(values),
                            fits=part.fit.nunique(),
                            delta=values.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
        if boot:
            write(pd.DataFrame(boot), dest / "vs_history.csv")
    if tests:
        write(pd.DataFrame(tests), dest / "paired.csv")
    ensemble(kind, dest, table["events"], write, curve_scores, capture)
    print(kind, complete, flush=True)
    return complete


if __name__ == "__main__":
    while True:
        counts = [report(k) for k in EXPECTED]
        if "--watch" not in sys.argv or counts == [len(list(matrix())), 12, 12]:
            break
        if all(
            (ROOT / f"{k}{i}.log").exists()
            and (ROOT / f"{k}{i}.log").read_text().rstrip().endswith(f"END {k} {i}")
            for k, i in (("evaluate", 0), ("evaluate", 1), ("transfer", 1), ("large", 0))
        ):
            break
        time.sleep(120)
