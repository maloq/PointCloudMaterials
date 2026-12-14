"""Audit clocks, parent disjointness and first passages, then average per melt."""

from pathlib import Path
import numpy as np
import pandas as pd
from fibwm import timing, STEP_PS
from fibwm.data import check_clock
from ttt.evaluate import crossings, THRESHOLDS

OUT = Path("comparison")
SEEDS = (42, 137, 777)


def readout(x):
    for level in THRESHOLDS:
        t = crossings(x, level)
        cap = (x.shape[-1] - 4) * STEP_PS
        yield dict(
            level=level,
            hold=5,
            span_ps=0.4,
            censor_ps=cap,
            paths=t.size,
            hits=np.isfinite(t).sum(),
            prob=np.isfinite(t).mean(),
            time=np.nan_to_num(t, nan=cap).mean(),
            **timing(16, x.shape[-1]),
        )


def data():
    md = {}
    for group, folder, expected in [
        ("train", "audit/train", 58),
        ("dev", "continuous/dev", 34),
        ("blind", "continuous/blind", 24),
    ]:
        paths = sorted(Path(folder).glob("*/*/truth.npz"))
        if len(paths) != expected:
            raise ValueError(f"{group} has {len(paths)} trajectories")
        for p in paths:
            with np.load(p) as a:
                parent = int(a["seed"])
                assert parent not in md
                mat = str(a["material"])
                x = a["fraction"]
                check_clock(a["ticks"], float(a["md_step_ps"]))
                assert len(a["ticks"]) == len(x) + 1 and len(x) == (1984 if mat == "Ni" else 984)
                assert all(a[k] == v for k, v in timing(16, len(x)).items())
                assert p.parent.name == str(a["source"])
                md[parent] = (
                    dict(parent=parent, material=mat, T_K=int(a["T_K"]), source=str(a["source"])),
                    group,
                    x,
                    a["ticks"],
                    float(a["md_step_ps"]),
                )
    return md


def studies(group, seed):
    suffix = "" if seed == 42 else "-" + str(seed)
    local = "dense" + suffix
    for name in (
        ["joint", "conditional", "fast"]
        if group == "train"
        else ["conditional"]
        if group == "blind"
        else []
    ):
        yield name, Path("study") / (name + suffix)
    for name in (
        ["dense", "moments", "context", "mobile"]
        if group in ("train", "pilot")
        else ["dense"]
        if group == "blind"
        else []
    ):
        yield name, Path("kinetics") / (name + suffix)
    variants = (
        ["scalar"]
        if group in ("blind", "alltrain")
        else ["matched", "expanded", "scalar", "resample"]
    )
    variants.append("coupled")
    for name in variants:
        yield name, Path("slow") / (name + "-" + str(seed)) / ("local-" + local)
    if group == "blind":
        yield "frozen", Path("slow") / ("scalar-" + str(seed)) / "frozen"


def main():
    OUT.mkdir(exist_ok=True)
    truth = data()
    rows = []
    bits = []
    groups = [("train", 18), ("pilot", 12), ("dev", 34), ("alltrain", 58), ("blind", 24)]
    for group, expected in groups:
        known = None
        for seed in SEEDS:
            for name, run in studies(group, seed):
                seen = set()
                for mat in ("Ni", "Al"):
                    with np.load(run / "holds" / group / (mat + ".npz")) as a:
                        x = a["generated"]
                        assert a["group"] == group and x.shape[1] == 8
                        assert all(a[k] == v for k, v in timing(16, x.shape[-1]).items())
                        np.testing.assert_allclose(np.diff(a["time_ps"]), STEP_PS, atol=1.0e-10)
                        for i, key in enumerate(a["parents"]):
                            meta, split, y, ticks, micro = truth[key]
                            assert split == {"alltrain": "train", "pilot": "dev"}.get(group, group)
                            assert key not in seen and meta["material"] == mat
                            seen.add(key)
                            assert (
                                a["source"][i] == meta["source"]
                                and a["md_step_ps"][i] == micro
                                and x.shape[-1] == len(y)
                            )
                            assert a["history_ticks"][i, -1] == ticks[0]
                            check_clock(np.r_[a["history_ticks"][i, :-1], ticks], micro)
                            for result in readout(x[i]):
                                rows.append(
                                    dict(group=group, variant=name, fit=seed, **meta, **result)
                                )
                            bits.append(
                                dict(
                                    group=group,
                                    variant=name,
                                    fit=seed,
                                    **meta,
                                    **timing(16, x.shape[-1]),
                                    state_bpc=a["state_bpc"][i].sum(-1).mean(),
                                    op_bpc_step=a["op_bpc_step"][i].sum(-1).mean(),
                                    env_bits=a["env_bits"][i].mean(),
                                    global_env_bits=a["global_env_bits"][i].mean()
                                    if "global_env_bits" in a
                                    else 0,
                                    global_state_bits=a["global_state_bits"][i].mean()
                                    if "global_state_bits" in a
                                    else 0,
                                )
                            )
                assert len(seen) == expected and (known is None or known == seen)
                known = seen
        for key in sorted(known):
            meta, split, y, ticks, _ = truth[key]
            for result in readout(y):
                rows.append(dict(group=group, variant="md", fit=0, **meta, **result))
            if group == "train":
                with np.load(f"audit/replay/{key}.npz") as r:
                    np.testing.assert_array_equal(r["ticks"], ticks)
                    for result in readout(r["fraction"]):
                        rows.append(dict(group=group, variant="meter", fit=0, **meta, **result))
    d = pd.DataFrame(rows)
    b = pd.DataFrame(bits)
    assert np.isfinite(b.select_dtypes("number")).all().all()
    key = ["group", "variant", "material", "level"]
    t = (
        d.groupby(key + ["T_K"])
        .agg(
            melts=("parent", "nunique"),
            events=("hits", "sum"),
            paths=("paths", "sum"),
            prob=("prob", "mean"),
            time=("time", "mean"),
        )
        .reset_index()
    )
    result = []
    for (group, variant, mat, level), s in t.groupby(key):
        md = t[(t.group == group) & (t.variant == "md") & (t.material == mat) & (t.level == level)]
        assert np.array_equal(s.T_K, md.T_K)
        y = s.time.to_numpy()
        target = md.time.to_numpy()
        corr = np.corrcoef(y, target)[0, 1] if min(y.std(), target.std()) > 1e-8 else np.nan
        result.append(
            dict(
                group=group,
                variant=variant,
                material=mat,
                level=level,
                temps=len(s),
                minimum=s.T_K.iloc[y.argmin()] if np.ptp(y) > 1.0e-6 else np.nan,
                md_minimum=md.T_K.iloc[target.argmin()] if np.ptp(target) > 1.0e-6 else np.nan,
                shape=corr,
                mae_ps=np.abs(y - target).mean(),
                cold_rise=y[0] - y.min(),
                hot_rise=y[-1] - y.min(),
                event_mae=np.abs(s.prob.to_numpy() - md.prob.to_numpy()).mean(),
            )
        )
    for name, frame in [
        ("passages", d),
        ("ttt", t),
        ("scores", pd.DataFrame(result)),
        ("rates", b),
    ]:
        frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
