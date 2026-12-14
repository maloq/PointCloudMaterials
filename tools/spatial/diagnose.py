"""Spatial controls, paired contrasts and a seed-free (last observed frame) subset."""

from collections import defaultdict
import numpy as np
import pandas as pd
from tools.spatial.score import ROOT, OUT, FITS, N_REP, shifts


def main(detail=False):
    directory = ROOT / "growing"
    events = pd.read_csv(OUT / "events.csv")
    cases = events[(events.event == "growing") & (events.onset > 0)].set_index("parent")
    matrix = pd.read_csv(OUT / "per_melt.csv")
    records = []
    nulls = []
    conditions = (
        "full",
        "angles",
        "memory",
        "fast",
        "scalars",
        "no_drive",
        "decoded_q6",
        "decoded_power",
    )
    if detail:
        conditions = (
            "full",
            "direction_all",
            "length_all",
            "direction_six",
            "length_six",
            "both_six",
            "both_rest",
        )
    for lead in (16, 80):
        store = defaultdict(list)
        for file in sorted(
            (directory / ("decompose" if detail else "shifts")).glob(f"*-{lead}-*.npz")
        ):
            with np.load(file) as r:
                assert r["lead"] == lead and r["lead_ps"] == lead * 0.1
                values = {name: r[name] for name in conditions}
                for i, key in enumerate(r["parents"]):
                    store[key].append((int(r["fit"]), [values[k][i] for k in conditions]))
        assert set(store) == set(cases[cases.onset >= lead].index)
        for key in sorted(store):
            assert sorted(i for i, _ in store[key]) == list(FITS)
            maps = np.mean([v for _, v in store[key]], 0)
            with np.load(directory / "md" / f"{key}.npz") as r:
                for name, y in zip(conditions, maps):
                    res = shifts(y, r["map30"])
                    records.append(
                        dict(
                            parent=key,
                            lead=lead,
                            lead_ps=0.1 * lead,
                            step_ps=0.1,
                            history_fields=16,
                            history_ps=1.6,
                            method=name,
                            rank=res[0, 0],
                            capture=res[1, 0],
                        )
                    )
    df = pd.DataFrame(records)
    df.to_csv(OUT / ("directions.csv" if detail else "perturbations.csv"), index=False)
    rng = np.random.default_rng(413)
    pairs = []
    for lead, g in df.groupby("lead"):
        t = g.pivot(index="parent", columns="method", values="capture")
        base = matrix[
            (matrix.event == "growing")
            & (matrix["mode"] == f"recent{lead}")
            & (matrix.method == "ensemble")
            & (matrix.target == "birth")
        ].set_index("parent")
        np.testing.assert_allclose(base.loc[t.index, "capture"], t.full, atol=2.0e-6)
        indices = rng.integers(len(t), size=(N_REP, len(t)))
        for method in conditions:
            diff = (t[method] - t.full).to_numpy()
            low, high = np.quantile(diff[indices].mean(1), [0.025, 0.975])
            pairs.append(
                dict(
                    method=method,
                    lead_ps=0.1 * lead,
                    n_parents=len(t),
                    capture=t[method].mean(),
                    vs_full=diff.mean(),
                    delta_lo=low,
                    delta_hi=high,
                )
            )
    pd.DataFrame(pairs).to_csv(OUT / ("decomposition.csv" if detail else "effect.csv"), index=False)
    if detail:
        return
    with np.load(OUT / "maps.npz") as a:
        mask = (a["event"] == "growing") & (a["mode"] == "free")
        keys = a["parent"][mask]
        info = cases.loc[keys]
        for group, select in [
            ("none", info.initial_shared == 0),
            ("any", info.initial_shared > 0),
            ("long", info.onset >= 160),
            ("all", info.onset > 0),
        ]:
            n = int(select.sum())
            indices = rng.integers(n, size=(N_REP, n))
            shuf = rng.integers(512, size=(N_REP, n))
            for method in ("ensemble", "orient", "history", "oracle"):
                w = a["target"][mask][select.to_numpy()]
                x = a[method][mask][select.to_numpy()]
                s = np.stack([shifts(i, j)[1] for i, j in zip(x, w)])
                actual = s[:, 0]
                random = s[np.arange(n), shuf].mean(1)
                low, high = np.quantile(actual[indices].mean(1), [0.025, 0.975])
                nulls.append(
                    dict(
                        group=group,
                        n=n,
                        method=method,
                        capture=actual.mean(),
                        cap_lo=low,
                        cap_hi=high,
                        p=(1 + (random >= actual.mean() - 1.0e-12).sum()) / (N_REP + 1),
                    )
                )
    pd.DataFrame(nulls).to_csv(OUT / "subgroups.csv", index=False)


if __name__ == "__main__":
    main()
    main(True)
