"""Combine independent temperature replicates at fixed horizons without pooling carbon densities."""

import sys
import time
import numpy as np
import pandas as pd
from fibwm import timing, STEP_PS
from fibwm.data import check_clock
from tools.rate.edges import OUT, COUNTS, SLOPES, BOUNDS, verify
from tools.rate.edge_run import EDGE
from tools.rate.evaluate import DATA
from tools.rate.train import ROOT
from tools.rate.report import write, curve_scores, paired
from tools.rate.ensemble import pooled_times
from ttt.evaluate import crossings, THRESHOLDS

DEST = EDGE / "report"
KEY = ["material", "density", "n_atoms"]
COLUMNS = KEY + ["T_K", "parent", "level"]


def reference(counts=COUNTS, original=True):
    ids = verify(counts)
    seen = set()
    rows = []
    legacy = ("dev", "blind", "transfer") if original else ()
    for group in (*legacy, *counts):
        old = group not in counts
        files = (DATA / group).glob("*/truth.npz") if old else (OUT / "raw" / group).glob("*.npz")
        for p in sorted(files):
            with np.load(p) as a:
                key = int(a["seed"])
                assert key not in seen and (key in ids) == (not old)
                seen.add(key)
                mat = str(a["material"])
                n = 1984 if mat == "Ni" else 984
                check_clock(a["ticks"], float(a["md_step_ps"]))
                assert all(a[k] == v for k, v in timing(16, n).items())
                atoms = int(a["n_atoms"])
                frac = (a["counts"][:, 0] if old else a["tracked"]) / atoms
                assert len(frac) == len(a["ticks"]) - 17 and len(frac) >= n
                for level in THRESHOLDS:
                    x = crossings(frac[:n], level)
                    long = crossings(frac, level)
                    rows.append(
                        dict(
                            group=group,
                            material=mat,
                            density=float(a["density"]),
                            n_atoms=atoms,
                            T_K=int(a["T_K"]),
                            parent=key,
                            level=level,
                            **timing(16, n),
                            censor_ps=(n - 4) * STEP_PS,
                            md_ps=float(np.nan_to_num(x, nan=(n - 4) * STEP_PS)),
                            md_p=int(np.isfinite(x)),
                            full_steps=len(frac),
                            full_ps=len(frac) * STEP_PS,
                            full_event=int(np.isfinite(long)),
                            full_first_ps=float(long),
                        )
                    )
    assert len(seen) == (138 if original else 0) + sum(counts.values())
    d = pd.DataFrame(rows)
    write(d, DEST / "md_parents.csv")
    keys = KEY + ["T_K", "level"]
    curves = (
        d.groupby(keys)
        .agg(
            md_ps=("md_ps", "mean"),
            events=("md_p", "sum"),
            n=("parent", "size"),
            max_ps=("censor_ps", "first"),
        )
        .reset_index()
    )
    curves["censored"] = curves.n - curves.events
    curves["edge"] = [
        "cold" if t < BOUNDS[m][0] else "hot" if t > BOUNDS[m][1] else "inside"
        for m, t in zip(curves.material, curves.T_K)
    ]
    write(curves, DEST / "md_curves.csv")
    longer = (
        d[d.group.isin(counts)]
        .groupby(keys)
        .agg(
            events=("md_p", "sum"),
            full_events=("full_event", "sum"),
            n=("parent", "size"),
            full_ps=("full_ps", "first"),
            common_ps=("forecast_ps", "first"),
        )
        .reset_index()
    )
    write(longer, DEST / "md_longer.csv")
    return d


def combine(ref, kind, slopes=False):
    # The outer-edge comparison uses exactly the original grid plus the four new endpoints.
    # A separate table adds all intermediate temperatures and extra independent replicates.
    home = "main" if kind == "metal" else "transfer"
    old = ROOT / "report" / home / "events.csv"
    if not old.exists():
        return
    original = pd.read_csv(old)
    labels = original.groupby(["tag", "fit"], sort=False)
    parts = []
    augmented = []
    for (tag, fit), legacy in labels:
        name = f"{tag}-{fit}.csv"
        p = EDGE / "predictions" / kind / name
        if not p.exists():
            continue
        more = pd.read_csv(p)
        assert more.parent.nunique() == COUNTS[kind]
        shared = pd.concat([legacy, more], ignore_index=True)
        parts.append(shared)
        other = EDGE / "predictions" / "interior" / name
        if other.exists():
            inside = pd.read_csv(other)
            inside = inside[inside.material.isin(legacy.material)]
            if slopes:
                band = "slope_" + kind
                points = EDGE / "predictions" / band / name
                if not points.exists():
                    continue
                extra = pd.read_csv(points)
                assert extra.parent.nunique() == SLOPES[band]
                inside = pd.concat([inside, extra], ignore_index=True)
            augmented.append(pd.concat([shared, inside], ignore_index=True))
    for label, series in (("outer", parts), ("all", augmented)):
        if not series:
            continue
        d = pd.concat(series, ignore_index=True)
        d["density"] = d.density.astype(float)
        assert not d.duplicated(["tag", "fit", "meter", "level", "parent"]).any()
        test = d.merge(
            ref[COLUMNS + ["md_ps", "md_p"]], on=COLUMNS, how="left", validate="many_to_one"
        )
        np.testing.assert_allclose(test.md_ps_x, test.md_ps_y, atol=1.0e-5)
        np.testing.assert_array_equal(test.md_p_x, test.md_p_y)
        prefix = kind + "_" + label
        curves, scores = curve_scores(d)
        write(curves, DEST / (prefix + "_curves.csv"))
        write(scores, DEST / (prefix + "_scores.csv"))
        tests = paired(scores, KEY + ["meter", "level"], dict(shape=1, mae_ps=-1, prob_mae=-1))
        if tests:
            write(pd.DataFrame(tests), DEST / (prefix + "_paired.csv"))
        ensembles = [pooled_times(d, n) for n in (3, 10)]
        if any(table is not None for table in ensembles):
            full = pd.concat([z for z in ensembles if z is not None], ignore_index=True)
            c, s = curve_scores(full)
            c["edge"] = [
                "cold" if t < BOUNDS[m][0] else "hot" if t > BOUNDS[m][1] else "inside"
                for m, t in zip(c.material, c.T_K)
            ]
            c["error_ps"] = c.pred_ps - c.md_ps
            c["abs_error_ps"] = c.error_ps.abs()
            c["prob_error"] = c.pred_p - c.md_p
            k = KEY + ["tag", "fit", "level", "meter", "edge"]
            wings = c.groupby(k)[["error_ps", "abs_error_ps", "prob_error"]].mean().reset_index()
            for title, table in (("ensemble", c), ("ensemble_scores", s), ("wings", wings)):
                write(
                    table.rename(columns={"fit": "models"}), DEST / (prefix + "_" + title + ".csv")
                )
        print(prefix, len(series), flush=True)


def finished():
    for key in ("edges0", "edges1", "evaluate0", "evaluate1", "transfer1"):
        p = ROOT / (key + ".log")
        if not p.exists() or not ("pending\n" + p.read_text()).strip().splitlines()[-1].startswith(
            "END "
        ):
            return False
    return True


if __name__ == "__main__":
    slopes = "--slopes" in sys.argv
    if "--md-slopes" in sys.argv:
        DEST = DEST / "slopes_only"
        DEST.mkdir(parents=True, exist_ok=True)
        reference(SLOPES, original=False)
        sys.exit(0)
    if slopes:
        DEST = DEST / "slopes"
    DEST.mkdir(parents=True, exist_ok=True)
    ref = reference(COUNTS | SLOPES if slopes else COUNTS)
    while True:
        stop = finished() if "--watch" in sys.argv else True
        for kind in ("metal", "other"):
            combine(ref, kind, slopes)
        if stop:
            break
        time.sleep(120)
