"""Check the cost of spatial interventions for full-hold TTT. Evaluation only."""

import sys
import numpy as np
import pandas as pd
import torch
from fibwm import timing, STEP_PS
from fibwm.simulate import simulate
from fibwm.data import check_clock
from tools.spatial.replay import DRAWS, ROOT, load_fit, output
from tools.spatial.retention import TRACE, batch_tensors
from tools.spatial.trace import MeanControl, windows
from tools.spatial.score import FITS
from ttt.evaluate import crossings


@torch.inference_mode()
def run(fit, condition):
    model, ck, slow, sc, meter, holds = load_fit(fit)
    operator = MeanControl(model, condition)
    sources = {x["seed"] for x in sc["sources"] + ck["sources"]}
    for seed, cases, n, stop, bs, chunk in windows("free", ck):
        torch.manual_seed(seed)
        for start in range(0, len(cases), bs):
            batch = cases[start : start + bs]
            assert not ({a["seed"] for _, a, _ in batch} & sources)
            x, pitch = batch_tensors(batch)
            values = []
            for y, _, _, _ in simulate(
                operator,
                x,
                pitch,
                n,
                draws=DRAWS,
                chunk=chunk,
                collective=slow,
                collective_seed=(seed ^ 0x5854) + start,
            ):
                values.append((meter(y, 2048)[..., 1].sum(-1) / 2048).cpu())
            series = torch.cat(values, 2).numpy()
            assert np.isfinite(series).all()
            for (_, a, t), pred in zip(batch, series):
                output(
                    TRACE / "ttt" / condition / str(fit) / f"{a['seed']}.npz",
                    **timing(16, n),
                    history_ticks=t,
                    seed=a["seed"],
                    source=a["source"],
                    fit=fit,
                    draw_seed=seed,
                    generated=pred,
                    time_ps=np.arange(1, n + 1) * STEP_PS,
                )
        print(fit, condition, n, len(cases), flush=True)


def paired_changes(d):
    """Keep the T grid fixed and resample whole melts within each bin."""
    rng = np.random.default_rng(815)
    rows = []
    for (mat, level), group in d.groupby(["material", "level"]):
        pooled = group.pivot_table(index=["T_K", "parent"], columns="method", values="time")
        assert not pooled.isna().any().any()
        resampled_means = []
        for _, x in pooled.groupby(level="T_K"):
            indices = rng.integers(len(x), size=(10000, len(x)))
            resampled_means.append(np.vstack((x.mean().values, x.to_numpy()[indices].mean(1))))
        curves = dict(zip(pooled.columns, np.stack(resampled_means, axis=-1).transpose(1, 0, 2)))
        truth = curves["md"]

        def unit(v):
            centered = v - v.mean(1, keepdims=True)
            norm = np.linalg.norm(centered, axis=1, keepdims=True)
            return centered / np.where(norm > 1.0e-8, norm, np.nan)

        def scores(v):
            return {
                "mae_ps": np.abs(v - truth).mean(1),
                "shape": (unit(v) * unit(truth)).sum(1),
            }

        base = scores(curves["full"])
        for method in ("mean_start", "mean_steps"):
            for metric, series in scores(curves[method]).items():
                change = series - base[metric]
                lo, hi = np.nanquantile(change[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        material=mat,
                        level=level,
                        method=method,
                        metric=metric,
                        delta=change[0],
                        lo=lo,
                        hi=hi,
                        n=len(pooled),
                        resamples=np.isfinite(change[1:]).sum(),
                    )
                )
    return pd.DataFrame(rows)


def summarize():
    rows = []
    for fit in FITS:
        local = "dense" if fit == 42 else f"dense-{fit}"
        folder = ROOT.parent / "slow" / f"coupled-{fit}" / ("local-" + local) / "holds"
        for group in ("dev", "blind"):
            for mat in ("Ni", "Al"):
                with np.load(folder / group / (mat + ".npz")) as stored:
                    cases = stored["parents"]
                    ordinary = stored["generated"]
                    sources = stored["source"]
                for key, source, pred in zip(cases, sources, ordinary):
                    with np.load(f"continuous/{group}/{mat}/{source}/truth.npz") as truth:
                        assert truth["seed"] == key
                        temp = int(truth["T_K"])
                        md = truth["fraction"][None]
                        check_clock(truth["ticks"], float(truth["md_step_ps"]))
                        start = truth["ticks"][0]
                    all_series = dict(full=pred)
                    if fit == FITS[0]:
                        all_series["md"] = md
                    for method in ("mean_start", "mean_steps"):
                        with np.load(TRACE / "ttt" / method / str(fit) / f"{key}.npz") as r:
                            assert r["source"] == source and r["history_ticks"][-1] == start
                            assert all(r[k] == v for k, v in timing(16, md.shape[-1]).items())
                            np.testing.assert_allclose(np.diff(r["time_ps"]), STEP_PS, atol=1.0e-10)
                            all_series[method] = r["generated"]
                    for method, trace in all_series.items():
                        assert trace.shape[-1] == md.shape[-1]
                        for level in (0.05, 0.10, 0.20):
                            when = crossings(trace, level)
                            cap = (trace.shape[-1] - 4) * STEP_PS
                            rows.append(
                                dict(
                                    group=group,
                                    method=method,
                                    material=mat,
                                    T_K=temp,
                                    fit=fit if method != "md" else 0,
                                    **timing(16, trace.shape[-1]),
                                    parent=key,
                                    level=level,
                                    paths=len(when),
                                    events=np.isfinite(when).sum(),
                                    prob=np.isfinite(when).mean(),
                                    censor_ps=cap,
                                    time=np.nan_to_num(when, nan=cap).mean(),
                                    within_sd=np.nan_to_num(when, nan=cap).std(),
                                )
                            )
    d = pd.DataFrame(rows)
    out = TRACE / "report"
    out.mkdir(exist_ok=True, parents=True)
    d.to_csv(out / "ttt_parents.csv", index=False, float_format="%.8g")
    assert d.parent.nunique() == 58
    paired_changes(d).to_csv(out / "ttt_paired.csv", index=False, float_format="%.8g")
    a = (
        d.groupby(["material", "level", "method", "T_K"])[["time", "prob", "within_sd"]]
        .mean()
        .reset_index()
    )
    a.to_csv(out / "ttt.csv", index=False, float_format="%.8g")
    ref = pd.read_csv("comparison/pooled.csv")
    metrics = []
    for (mat, level), m in a.groupby(["material", "level"]):
        compare = ref[(ref.material == mat) & (ref.level == level)].sort_values("T_K")
        for method, s in m.groupby("method"):
            z = s.sort_values("T_K")
            np.testing.assert_array_equal(z.T_K, compare.T_K)
            if method in ("md", "full"):
                np.testing.assert_allclose(
                    z.time, compare.md if method == "md" else compare.coupled, atol=1.0e-4
                )
            x = z.time.to_numpy()
            y = compare.md.to_numpy()
            metrics.append(
                dict(
                    material=mat,
                    level=level,
                    method=method,
                    shape=np.corrcoef(x, y)[0, 1] if x.std() > 1.0e-6 else np.nan,
                    mae_ps=np.abs(x - y).mean(),
                    minimum=z.T_K.iloc[x.argmin()] if np.ptp(x) > 1.0e-6 else np.nan,
                    probability=z.prob.mean(),
                    within_sd=z.within_sd.mean(),
                )
            )
    pd.DataFrame(metrics).to_csv(out / "ttt_scores.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize()
    else:
        torch.cuda.set_per_process_memory_fraction(0.29)
        for fit in FITS:
            run(fit, sys.argv[1])
