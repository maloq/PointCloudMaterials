"""Evaluate the frozen probes and site maps. A statistical unit is a melt."""

import numpy as np
import pandas as pd
import torch
from fibwm import timing, STEP_PS
from fibwm.data import check_clock
from tools.spatial.trace import MAPS, CHANNELS, TRACE, GROW, fraction
from tools.spatial.score import FITS
from tools.spatial.replay import DRAWS

OUT = TRACE / "report"
CONDITIONS = ("full", "local", "mean_start", "mean_steps")
INPUT = ("order", "last", "historical_meter")


def map_r2(pred, ref):
    y = ref.astype(float) - ref.mean(dtype=float)
    a = pred.astype(float)
    return 1 - ((a - a.mean(-1, keepdims=True) - y) ** 2).sum(-1) / (y @ y)


def get_capture(pred, target):
    return fraction(torch.as_tensor(pred), torch.as_tensor(target)).numpy()


def gather(condition, test, key):
    with np.load(GROW / "md" / f"{key}.npz") as r:
        attrs = {k: r[k].item() for k in ("material", "T_K", "source", "group", "initial_largest")}
        check_clock(r["ticks"], float(r["md_step_ps"]))
        onset = int(r["event30"])
        length = int(r["forecast_steps"]) if test == "free" else int(test)
        t0 = 0 if test == "free" else onset - length
        assert t0 >= 0
        ticks = r["ticks"][t0 : t0 + 17]
        target = None if onset <= 0 else r["map30"].astype(float)
        if target is not None:
            target /= target.sum()
        shared = (
            int(r["initial_shared"])
            if "initial_shared" in r
            else int(r[f"prior_shared_{onset}"])
            if onset > 0
            else -1
        )
    maps = None
    errors, one, rates, env = [], [], [], []
    for fit in FITS:
        with np.load(TRACE / "raw" / condition / test / str(fit) / f"{key}.npz") as f:
            assert f["source"] == attrs["source"] and f["draws"] == DRAWS and f["fit"] == fit
            assert all(f[k] == v for k, v in timing(16, length).items())
            np.testing.assert_array_equal(ticks, f["history_ticks"])
            np.testing.assert_array_equal(f["step_index"], np.arange(-1, length + 1))
            np.testing.assert_allclose(np.diff(f["time_ps"][1:]), STEP_PS, atol=1.0e-10)
            assert tuple(f["headers"]) == MAPS and tuple(f["channels"]) == CHANNELS
            if maps is None:
                maps = f["maps"]
                prefix = f["baseline"]
            else:
                maps += f["maps"]
                np.testing.assert_allclose(f["baseline"], prefix, atol=1.0e-6)
            errors.append(f["errors"])
            one.append(f["per_draw"])
            env.append(f["env_bits"])
            rates.append(f["rates"])
    maps /= len(FITS)
    assert np.isfinite(maps).all()
    # Row -1 stores an unsampled posterior mean before any recurrent step.
    steps = np.arange(-1, length + 1)
    data = dict(step=steps, time_ps=np.maximum(0, steps) * STEP_PS)
    for i, name in enumerate(CHANNELS):
        data["r2_" + name] = 1 - np.mean(errors, 0)[:, i]
    for i, name in enumerate(("latent_probe", "decoded_probe")):
        data["r2_ensemble_" + name] = map_r2(maps[:, MAPS.index(name)], prefix[0])
    if condition in ("full", "local"):
        p = np.mean(rates, 0)
        data["kl_bpc"] = np.r_[np.nan, p.sum(1)]
        data["memory_bpc"] = np.r_[np.nan, p[:, -1]]
    if target is not None:
        cap = get_capture(maps, target)
        single = np.mean(one, 0)
        for i, name in enumerate(MAPS):
            data["cap_" + name] = cap[:, i]
            data["single_" + name] = single[:, i]
        inp = get_capture(prefix, target)
        data.update({"input_" + k: v for k, v in zip(INPUT, inp)})
    meta = dict(
        condition=condition,
        window=test,
        parent=key,
        **attrs,
        actual_onset=onset,
        initial_shared=shared,
        history_fields=16,
        history_ps=1.6,
        step_ps=STEP_PS,
        horizon=length,
        horizon_ps=length * STEP_PS,
        draws=DRAWS,
        fits=len(FITS),
    )
    return pd.DataFrame(dict(**meta, **data))


def collect():
    OUT.mkdir(exist_ok=True, parents=True)
    records = []
    for cond in CONDITIONS:
        for test in ("16", "80", "free"):
            keys = sorted(int(p.stem) for p in (TRACE / "raw" / cond / test / "42").glob("*.npz"))
            assert len(keys) == {"16": 39, "80": 37, "free": 58}[test]
            group = pd.concat([gather(cond, test, k) for k in keys], ignore_index=True)
            print(cond, test, len(group), flush=True)
            records.append(group)
    df = pd.concat(records, ignore_index=True)
    df.to_csv(
        OUT / "steps.csv.gz",
        index=False,
        float_format="%.8g",
        compression={"method": "gzip", "compresslevel": 2},
    )
    return df


def audit(df):
    ref = pd.read_csv("spatial/report/per_melt.csv")
    ref = ref[(ref.event == "growing") & (ref.target == "birth") & (ref.method == "ensemble")]
    # Check that ensemble aggregation recovers the previous spatial experiment.
    for window in ("16", "80", "free"):
        t = df[df.window == window]
        a = t[t.condition == "full"].sort_values(["parent", "step"])
        b = t[t.condition == "local"].sort_values(["parent", "step"])
        np.testing.assert_array_equal(a[["parent", "step"]].values, b[["parent", "step"]].values)
        v = ["cap_meter", "cap_memory", "r2_latent_vector", "r2_decoded_order"]
        np.testing.assert_allclose(a[a.step <= 0][v], b[b.step <= 0][v], atol=1.0e-6)
        k = a.actual_onset if window == "free" else a.horizon
        end = a[(a.step == k) & (k > 0)].set_index("parent")
        mode = window if window == "free" else "recent" + window
        r = ref[ref["mode"] == mode].set_index("parent")
        assert set(end.index) == set(r.index)
        np.testing.assert_allclose(end.loc[r.index, "cap_meter"], r.capture, atol=1.0e-6)
        for name in ("mean_start", "mean_steps"):
            control = t[t.condition == name].sort_values(["parent", "step"])
            k = -1 if name == "mean_start" else 0
            # The unsampled control at step 0 is scored with the fixed
            # noisy-state probe. Its raw maps must match the posterior
            # mean, whose own reconstruction probe has a different fit.
            cols = ["cap_fast", "cap_memory", "cap_decoded", "cap_meter"] if k == -1 else v
            np.testing.assert_allclose(
                a[a.step == k][cols], control[control.step == 0][cols], atol=1.0e-5
            )


def add_reference(df):
    md = pd.read_csv(TRACE / "reference/md.csv.gz")
    keys = ["window", "parent", "step", "material", "group"]
    assert not md.duplicated(keys).any()
    assert (md.step_ps == STEP_PS).all() and (md.history_fields == 16).all()
    assert np.allclose(md.time_ps, md.step * STEP_PS)
    with np.load(TRACE / "reference/probe.npz") as r:
        assert not set(r["parents"]) & set(df.parent)
        for fit in FITS:
            with np.load(TRACE / "probes" / f"{fit}.npz") as f:
                assert set(r["parents"]) == set(f["parents"])
    z = df.merge(
        md[keys + ["md_vector", "md_order", "md_site"]], on=keys, how="left", validate="many_to_one"
    )
    assert z[z.step >= 0][["md_vector", "md_order"]].notna().all().all()
    sampled = z[(z.step == 0) & (z.actual_onset > 0)]
    np.testing.assert_allclose(sampled.md_site, sampled.input_last, atol=2.0e-6)
    return z.rename(
        columns={"md_order": "r2_md_order", "md_vector": "r2_md_vector", "md_site": "cap_md"}
    )


def summary(df):
    indicators = [
        k for k in df if k.startswith(("input_", "cap_", "single_", "r2_")) or k.endswith("_bpc")
    ]
    wide = []
    snapshots = []
    for (cond, test), t in df.groupby(["condition", "window"]):
        # Recovery is defined without conditioning on a future successful event.
        # For long-run localization restrict to prefixes before the event.
        s = t[t.actual_onset > 0]
        if test == "free":
            s = s[s.step <= s.actual_onset]
        for scope in ("all", "Ni", "Al"):
            a = t if scope == "all" else t[t.material == scope]
            b = s if scope == "all" else s[s.material == scope]
            fitcols = [k for k in indicators if k.startswith("r2_") or k.endswith("_bpc")]
            capcols = [k for k in indicators if k not in fitcols]
            fixed = a.groupby("step")
            visible = b.groupby("step")
            curve = fixed[fitcols].mean().join(visible[capcols].mean())
            curve["n"] = fixed.size()
            curve["n_event"] = visible.size()
            curve["time_ps"] = fixed.time_ps.first()
            wide.append(curve.reset_index().assign(scope=scope, window=test, condition=cond))
        end = s[s.step == (s.actual_onset if test == "free" else s.horizon)]
        ids = set(end.parent)
        # Compare stages on identical melts, keeping the time of each melt's own onset.
        for marker, part in [
            ("mean", s[s.step == -1]),
            ("initial", s[s.step == 0]),
            ("onset", end),
        ]:
            x = part[part.parent.isin(ids)]
            assert set(x.parent) == ids and len(x) == len(ids)
            snapshots.append(x.assign(stage=marker))
    curve = pd.concat(wide, ignore_index=True)
    curve.to_csv(OUT / "curves.csv", index=False, float_format="%.8g")
    stages = pd.concat(snapshots, ignore_index=True)
    stages.to_csv(OUT / "stages.csv", index=False, float_format="%.8g")
    boot = []
    rng = np.random.default_rng(413)
    for window in ("16", "80", "free"):
        s = stages[stages.window == window]

        def frame(cond, stage):
            return s[(s.condition == cond) & (s.stage == stage)].set_index("parent").sort_index()

        start = frame("full", "initial")
        y = frame("full", "onset")
        avg = frame("full", "mean")
        local = frame("local", "onset")
        assert y.index.equals(start.index) and y.index.equals(local.index)
        idx = rng.integers(len(y), size=(10000, len(y)))

        label = window

        def add(key, values):
            low, high = np.quantile(values.to_numpy()[idx].mean(1), [0.025, 0.975])
            boot.append(
                dict(window=label, n=len(values), metric=key, mean=values.mean(), lo=low, hi=high)
            )

        for col in indicators:
            if col.endswith("_bpc") or col.startswith("r2_"):
                add(col, y[col])
            if col.startswith(("input_", "cap_", "single_")):
                add(col, y[col])
        # These differences are descriptive. No monotonicity of different probes is assumed.
        add("input_to_encoded", start.cap_latent_probe - y.input_order)
        add("propagation", y.cap_latent_probe - start.cap_latent_probe)
        add("decoder", y.cap_decoded_probe - y.cap_latent_probe)
        add("readout", y.cap_meter - y.cap_decoded_probe)
        add("decoder_direct", y.cap_decoded - y.cap_memory)
        add("readout_direct", y.cap_meter - y.cap_decoded)
        add("disable_feedback", local.cap_meter - y.cap_meter)
        add("vs_md_order", y.r2_decoded_order - y.r2_md_order)
        add("vs_md_vector", y.r2_decoded_vector - y.r2_md_vector)
        add("ensemble_gain", y.cap_meter - y.single_meter)
        for metric in (
            "r2_latent_vector",
            "r2_latent_order",
            "r2_decoded_vector",
            "r2_decoded_order",
            "cap_latent_probe",
            "cap_meter",
        ):
            add("pre_" + metric, avg[metric])
            add("initial_" + metric, start[metric])
            add("sampling_" + metric, start[metric] - avg[metric])
            for ctrl in ("mean_start", "mean_steps"):
                add(ctrl + "_" + metric, frame(ctrl, "onset")[metric] - y[metric])
        for method in CONDITIONS:
            value = frame(method, "onset").cap_meter
            add(method + "_vs_history", value - y.input_order)
        if window == "free":
            subset = y[y.initial_shared == 0]
            idx = rng.integers(len(subset), size=(10000, len(subset)))
            label = "free_no_shared"
            add("input_order", subset.input_order)
            for method in CONDITIONS:
                value = frame(method, "onset").loc[subset.index].cap_meter
                add(method + "_site", value)
                add(method + "_vs_history", value - subset.input_order)
                if method != "full":
                    add(method + "_cap_meter", value - subset.cap_meter)
    pd.DataFrame(boot).to_csv(OUT / "paired.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = collect()
    audit(data)
    summary(add_reference(data))
    print("verified", flush=True)
