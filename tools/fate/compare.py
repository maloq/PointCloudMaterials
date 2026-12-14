"""Descriptive contrasts. Resample independent melts, never individual episodes or draws."""

import numpy as np
import pandas as pd
from tools.fate.summarize import OUT
from tools.fate.stages import first, HOLD


def aligned():
    """Keep the five actual frames fixed when comparing a meter with atomic counts."""
    rows = []
    for path in sorted((OUT.parent / "real").glob("*.npz")):
        with np.load(path) as a, np.load(OUT.parent / "groups" / path.name) as g:
            np.testing.assert_array_equal(a["ticks"], g["ticks"])
            np.testing.assert_array_equal(a["truth"], g["mass"][:, 1])
            assert a["parent"] == g["parent"]
            x = g["mass"][17:] / 2048
            y = a["flow"][16:]
            for level in (0.05, 0.1):
                t = first(x[:, 1] >= level)
                if t < 0:
                    continue
                for name, trace in (("PTM", x), ("joint", y[:, 0]), ("spatial", y[:, 1])):
                    small, mass, big, stable = 100 * trace[t : t + HOLD].mean(0)
                    rows.append(
                        dict(
                            parent=int(a["parent"]),
                            material=str(a["material"]),
                            temperature=float(a["temperature"]),
                            level=level,
                            frame=t + 1,
                            meter=name,
                            pct=mass,
                            small_pct=small,
                            big_pct=big,
                            persistent_pct=stable,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "aligned.csv", index=False)


def summaries():
    tags = ["base", "time16", "thermal16", "flat16", "local"]
    rows = []
    for tag in tags:
        suffix = "" if tag == "base" else "_" + tag
        data = pd.read_csv(OUT / f"restarts{suffix}.csv.gz")
        refs = data[data["mode"].isin(["md", "read"])].reset_index(drop=True)
        if tag == "base":
            ref = refs
            rows.append(ref)
        else:
            pd.testing.assert_frame_equal(refs, ref)
        rows.append(data[data["mode"] == tag])
    d = pd.concat(rows, ignore_index=True)
    by = ["material", "band", "landmark", "mode", "meter"]
    cols = [
        "reach10",
        "reach5",
        "below5",
        "site0",
        "excess0",
        "excess4",
        "excess16",
        "excess80",
        "pct4",
        "pct16",
        "pct80",
    ]
    groups = d.groupby(by + ["fit"])
    groups[cols].mean().assign(paths=groups.parent.size()).to_csv(OUT / "matched_seeds.csv")
    parent = d.groupby(by + ["temperature", "parent"])[cols].mean().reset_index()
    parent.to_csv(OUT / "matched_parents.csv", index=False)
    stat = parent.groupby(by)
    stat[cols].mean().assign(n=stat.parent.size()).to_csv(OUT / "matched.csv")
    pairs = []
    rng = np.random.default_rng(90731)
    for (mat, region, trigger), v in parent.groupby(by[:3]):
        g = v.pivot(index=["temperature", "parent"], columns=["mode", "meter"], values=cols)
        assert not g.isna().any().any()
        sample = np.concatenate(
            [
                rng.choice(ids, (10000, len(ids)), replace=True)
                for ids in g.groupby(level=0).indices.values()
            ],
            axis=1,
        )
        for meter in ("joint", "spatial"):
            for name in ("reach10", "reach5", "below5", "excess80", "pct80"):
                truth = g[name, "md", "PTM"].to_numpy()
                read = g[name, "read", meter].to_numpy()
                for tag in tags:
                    pred = g[name, tag, meter].to_numpy()
                    delta = pred - read
                    low, high = np.quantile(delta[sample].mean(1), [0.025, 0.975])
                    pairs.append(
                        dict(
                            material=mat,
                            band=region,
                            landmark=trigger,
                            meter=meter,
                            metric=name,
                            mode=tag,
                            n=len(g),
                            md=truth.mean(),
                            read=read.mean(),
                            free=pred.mean(),
                            bias_read=read.mean() - truth.mean(),
                            bias_total=pred.mean() - truth.mean(),
                            delta=delta.mean(),
                            low=low,
                            high=high,
                        )
                    )
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False)
    print("MATCHED", len(d), len(pairs))


def recovery():
    t = pd.read_csv(OUT / "trials.csv.gz")
    t = t[t.start_size < 30].copy()
    angles = pd.read_csv(OUT / "orientations.csv")
    z = t.merge(
        angles[["parent", "index", "angle", "other_angle"]],
        on=["parent", "index"],
        how="left",
        validate="1:1",
    )
    z = z[z.clear4 == 1].copy()
    z.to_csv(OUT / "gaps.csv.gz", index=False)
    d = []
    for (m, region), x in z.groupby(["material", "band"]):
        valid = x.dropna(subset=["angle", "other_angle"])
        d.append(
            dict(
                material=m,
                band=region,
                parents=x.parent.nunique(),
                gaps=len(x),
                site16=int(x.local16.sum()),
                core16=int(x.core16.sum()),
                same_type=len(valid),
                resampled=valid.parent.nunique(),
                aligned=int((valid.angle < 10).sum()),
                control=int((valid.other_angle < 10).sum()),
                median=valid.angle.median(),
                other_median=valid.other_angle.median(),
            )
        )
    pd.DataFrame(d).to_csv(OUT / "recovery.csv", index=False)
    sample = t[(t.start_size < 20) & t.hit30.notna()]
    g = sample.groupby(["material", "band"])
    g[["hit20", "hit30", "hit50", "single30"]].sum().assign(
        n=g.parent.size(), melts=g.parent.nunique()
    ).to_csv(OUT / "thresholds.csv")
    p = t.groupby(["material", "band", "temperature", "parent"])
    p[
        [
            "alive4",
            "alive16",
            "alive80",
            "core16",
            "core_back",
            "local16",
            "control16",
            "hit30",
            "via_merge",
            "merge",
            "split",
            "clear4",
            "after_clear",
        ]
    ].mean().assign(n=p.parent.size()).to_csv(OUT / "trial_parents.csv")
    print("GAPS", len(z), z.parent.nunique(), int(z.core16.sum()), z.angle.count())


if __name__ == "__main__":
    aligned()
    summaries()
    recovery()
