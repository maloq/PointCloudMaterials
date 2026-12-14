"""Spatial localization on the periodic cell. Melt is the unit of replication."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from fibwm import STEP_PS, timing
from fibwm.data import check_clock
from ttt.meter import Meter

ROOT = Path("spatial")
OUT = ROOT / "report"
FITS = (42, 137, 777)
PREFIX = ("last", "history", "orient", "power", "bulk_history")
DRAWS = 8
N_REP = 10000


def ranks(y):
    """Fractional ties. A uniform forecast has rank 0.5 and top mass 51/512."""
    v = rankdata(y, method="average")
    low = rankdata(y, method="min")
    high = rankdata(y, method="max")
    k = round(0.1 * len(v))
    return (v - 0.5) / len(v), np.clip((high - (len(v) - k)) / (high - low + 1), 0, 1)


def shifts(y, target):
    """Scores over all circular translations, with the original alignment first."""
    assert y.ndim == 1 and y.shape == target.shape and np.isfinite(y).all()
    g = round(len(y) ** (1 / 3))
    assert g**3 == len(y) and target.sum() > 0
    w = target.astype(float) / target.sum(dtype=float)
    a = np.stack(ranks(y)).reshape(2, g, g, g)
    fourier = np.fft.fftn(a, axes=(-3, -2, -1)).conj() * np.fft.fftn(w.reshape(g, g, g))
    s = np.fft.ifftn(fourier, axes=(-3, -2, -1)).real.reshape(2, -1)
    np.testing.assert_allclose(s[:, 0], a.reshape(2, -1) @ w, atol=1.0e-9)
    np.testing.assert_allclose(s.mean(-1), [0.5, round(0.1 * len(y)) / len(y)], atol=1.0e-9)
    return s


def free_records():
    bank = {}
    for file in sorted((ROOT / "md").glob("*.npz")):
        seed = int(file.stem)
        with np.load(file) as r:
            check_clock(r["ticks"], float(r["md_step_ps"]))
            attrs = {
                k: r[k].item() for k in ("material", "T_K", "source", "group", "side", "pitch_r0")
            }
            assert seed == r["seed"] and attrs["side"] == 8
            f = int(r["forecast_steps"])
            assert len(r["ticks"]) == f + 17
            rolls = []
            own = []
            starts = []
            for fit in FITS:
                with np.load(ROOT / "free" / str(fit) / file.name) as sim:
                    assert (
                        int(sim["fit"]) == fit
                        and sim["source"] == attrs["source"]
                        and sim["seed"] == seed
                    )
                    assert all(sim[k] == v for k, v in timing(16, f).items())
                    np.testing.assert_array_equal(sim["history_ticks"], r["ticks"][:17])
                    rolls.append(sim["fields"])
                    own.append(sim["own"])
                    starts.append(sim["starts"])
                    if fit == FITS[0]:
                        initial = {k: sim[k] for k in PREFIX}
            v = np.concatenate(own)
            t = np.concatenate(starts)
            # Equal weight per generated site, conditional on a predicted event.
            used = v[t > 0]
            m = (used / used.sum(1, keepdims=True)).mean(0) if len(used) else np.zeros(512)
            bank[seed] = dict(
                attrs=attrs,
                initial=initial,
                mean=np.mean(rolls, 0),
                own=m,
                events=int((t > 0).sum()),
                first=t,
            )
    assert len(bank) == 58
    return bank


def read_near(root, file, origin, lead, ticks):
    arr = []
    for fit in FITS:
        with np.load(root / "near" / str(fit) / str(lead) / file.name) as r:
            assert r["lead"] == lead and r["lead_ps"] == lead * STEP_PS
            assert all(r[k] == v for k, v in timing(16, lead + 50).items())
            np.testing.assert_array_equal(r["history_ticks"], ticks[origin : origin + 17])
            arr.append(r["fields"])
            if fit == FITS[0]:
                prefix = {k: r[k] for k in PREFIX}
    return np.mean(arr, 0), prefix


@torch.inference_mode()
def analysis():
    OUT.mkdir(exist_ok=True, parents=True)
    truth = []
    rows = []
    all_scores = []
    maps = []
    net = Meter()
    ck = torch.load("study/meter-joint.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(ck["model"])
    net.eval()
    bank = free_records()
    for event, root, lim in [
        ("first", ROOT, 30),
        ("larger", ROOT, 64),
        ("growing", ROOT / "growing", 30),
    ]:
        assert len(list((root / "md").glob("*.npz"))) == 58
        for key, d in bank.items():
            assert key not in ck["sources"]
            attrs = d["attrs"]
            file = root / "md" / f"{key}.npz"
            with np.load(file) as r:
                check_clock(r["ticks"], r["md_step_ps"])
                assert key == r["seed"] and r["source"] == attrs["source"]
                onset = int(r[f"event{lim}"])
                fixed = dict(
                    event=event,
                    parent=key,
                    **attrs,
                    onset=onset,
                    onset_ps=float(r[f"event_ps{lim}"]),
                    predicted_paths=d["events"],
                    draws=24,
                    history_ps=1.6,
                    history_fields=16,
                    step_ps=STEP_PS,
                    largest_initial=int(r["initial_largest"]),
                    limit=lim,
                    md_duration_ps=float(r["forecast_ps"]),
                    md_steps=int(r["forecast_steps"]),
                )
                if onset < 1:
                    truth.append(fixed)
                    continue
                assert onset * STEP_PS == fixed["onset_ps"]
                target = r[f"map{lim}"]
                assert min(r[f"sizes{lim}"]) >= lim and np.isclose(
                    target.sum(), r[f"sizes{lim}"][0]
                )
                record = dict(**fixed, size=int(r[f"sizes{lim}"][0]), ties=int(r[f"ties{lim}"]))
                if lim == 30:
                    for k in (
                        f"prior_shared_{onset}",
                        "prior_shared_16",
                        "prior_shared_80",
                        "size_at_10",
                        "size_at_50",
                        "peak",
                    ):
                        if k in r:
                            record["initial_shared" if k == f"prior_shared_{onset}" else k] = int(
                                r[k]
                            )
                truth.append(record)
                others = [
                    v
                    for j, v in bank.items()
                    if j != key
                    and v["attrs"]["T_K"] == attrs["T_K"]
                    and v["attrs"]["material"] == attrs["material"]
                ]
                assert len(others) == (2 if attrs["material"] == "Ni" else 3)
                for mode, lead in [("free", onset), ("recent16", 16), ("recent80", 80)]:
                    if lead > onset or (mode != "free" and lim != 30):
                        continue
                    if mode == "free":
                        prefix = d["initial"]
                        future = d["mean"]
                    else:
                        future, prefix = read_near(root, file, onset - lead, lead, r["ticks"])
                    for i, dt in enumerate((0, 10, 50)):
                        if dt and (lim != 30 or f"growth_{dt}" not in r or r[f"size_at_{dt}"] < 30):
                            continue
                        ref = r[f"field_at_{dt}"] if dt else r[f"field{lim}"]
                        actual = net(torch.tensor(ref).float(), 2048)[:, 2].numpy()
                        z = future[onset - 1 + dt if mode == "free" else i]
                        maps_now = dict(ensemble=z[:, 1], bulk=z[:, 0], **prefix, oracle=actual)
                        if mode == "free" and not dt:
                            maps_now["self_timed"] = d["own"]
                            maps_now["other_melt"] = np.mean(
                                [v["mean"][onset - 1, :, 1] for v in others], 0
                            )
                            maps_now["early"] = future[min(15, onset - 1), :, 1]
                            maps_now["time_mean"] = future[:, :, 1].mean(0)
                        values = (
                            [("birth", target)] if not dt else [(f"growth{dt}", r[f"growth_{dt}"])]
                        )
                        if dt and r[f"new_{dt}"].sum() >= 10:
                            values.append((f"new{dt}", r[f"new_{dt}"]))
                        for label, w in values:
                            if label == "birth":
                                maps.append(
                                    dict(parent=key, event=event, mode=mode, target=w, **maps_now)
                                )
                            for method, y in maps_now.items():
                                s = shifts(y, w)
                                all_scores.append(s)
                                rows.append(
                                    dict(
                                        **fixed,
                                        mode=mode,
                                        method=method,
                                        target=label,
                                        forecast_steps=lead + dt,
                                        forecast_ps=(lead + dt) * STEP_PS,
                                        rank=s[0, 0],
                                        capture=s[1, 0],
                                        null=s[1].mean(),
                                    )
                                )
    parents = pd.DataFrame(truth)
    df = pd.DataFrame(rows)
    scores = np.stack(all_scores)
    assert np.isfinite(scores).all()
    parents.to_csv(OUT / "events.csv", index=False)
    df.to_csv(OUT / "per_melt.csv", index=False, float_format="%.8g")
    np.savez_compressed(
        OUT / "maps.npz",
        parent=[d["parent"] for d in maps],
        event=[d["event"] for d in maps],
        mode=[d["mode"] for d in maps],
        **{
            k: np.stack([v[k] for v in maps])
            for k in ("target", "ensemble", "last", "history", "oracle", "orient")
        },
    )
    summary(df, scores)


def summary(df, scores):
    rng = np.random.default_rng(413)
    groups = ["event", "mode", "target"]
    result = []
    diffs = []
    # Resample parents once for all maps on the same target. Use independent random
    # translations per parent. The 24 draws are never counted as 24 observations.
    for scope, col in [
        ("all", None),
        ("Ni", "material"),
        ("Al", "material"),
        ("blind", "group"),
        ("dev", "group"),
    ]:
        table = df if col is None else df[df[col] == scope]
        for keys, g in table.groupby(groups):
            event, mode, target = keys
            if scope in ("blind", "dev") and target != "birth":
                continue
            if target != "birth" and scope != "all":
                continue
            n = g.parent.nunique()
            boot = rng.integers(n, size=(N_REP, n))
            shuf = rng.integers(512, size=(N_REP, n))
            fixed = dict(scope=scope, event=event, mode=mode, target=target, n=n)
            ref = g[g.method == "ensemble"].sort_values("parent")
            for method, m in g.groupby("method"):
                if not target == "birth" and method not in (
                    "ensemble",
                    "oracle",
                    "last",
                    "history",
                ):
                    continue
                m = m.sort_values("parent")
                assert len(m) == n and np.array_equal(m.parent, ref.parent)
                a = scores[m.index.to_numpy()]
                vals = a[:, :, 0]
                b = vals[boot].mean(1)
                # Monte Carlo randomization of translations; exact null mean from all shifts.
                center = vals.mean(0)
                ranknull = a[np.arange(n), 0, shuf].mean(1)
                capnull = a[np.arange(n), 1, shuf].mean(1)
                lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
                result.append(
                    dict(
                        **fixed,
                        method=method,
                        rank=center[0],
                        rank_lo=lo[0],
                        rank_hi=hi[0],
                        capture=center[1],
                        cap_lo=lo[1],
                        cap_hi=hi[1],
                        p_rank=(1 + (ranknull >= center[0] - 1.0e-12).sum()) / (N_REP + 1),
                        p_cap=(1 + (capnull >= center[1] - 1.0e-12).sum()) / (N_REP + 1),
                    )
                )
                if method != "ensemble":
                    diff = scores[ref.index.to_numpy(), :, 0] - vals
                    low, high = np.quantile(diff[boot].mean(1), [0.025, 0.975], axis=0)
                    diffs.append(
                        dict(
                            **fixed,
                            against=method,
                            delta_rank=diff[:, 0].mean(),
                            rank_lo=low[0],
                            rank_hi=high[0],
                            delta_cap=diff[:, 1].mean(),
                            cap_lo=low[1],
                            cap_hi=high[1],
                        )
                    )
    for key, rows in [("scores", result), ("paired", diffs)]:
        pd.DataFrame(rows).to_csv(OUT / (key + ".csv"), index=False, float_format="%.8g")


if __name__ == "__main__":
    analysis()
