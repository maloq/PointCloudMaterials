"""Paired comparisons on the same initial liquids; avoid counting draws as replicates."""

import pandas as pd
from tools.information.noise import CHECK
from tools.information.summary import REPORT, ci, write

PRIMARY = {"Ni": "hard_all", "Al": "hard_all", "LJ": "native"}
KEY = ["material", "model", "kind", "channel"]
SIGNALS = ["d1", "acf1", "acf4", "acf16", "acf40", "time_high", "space_high", "increment", "rms"]


def read(key):
    return pd.read_csv(REPORT / (key + "_parents.csv.gz"))


def pair_row(a, b, **meta):
    v = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    d = v.a - v.b
    lo, hi = ci(d)
    return dict(
        **meta, n=len(v), average=v.a.mean(), reference=v.b.mean(), diff=d.mean(), lo=lo, hi=hi
    )


def clocks():
    d = read("time")
    rows = []
    for (m, tag), g in d.groupby(["material", "model"]):
        for k in ("extra", "memory", "clock", "fast"):
            x = g.pivot(index="parent", columns="phase", values=k)
            for phase in ["pre", "crystal"]:
                rows.append(
                    pair_row(x[phase], x.liquid, material=m, model=tag, phase=phase, metric=k)
                )
    write(pd.DataFrame(rows), "phase_pairs")


def spectra():
    replay = pd.concat(
        [pd.read_csv(x) for x in sorted(CHECK.glob("replay_*.csv"))], ignore_index=True
    )
    by = KEY + ["parent", "temperature"]
    assert replay.blind.all() and replay.groupby(by).fit.nunique().eq(3).all()
    data = pd.concat(
        [read("noise"), replay.groupby(by, as_index=False).mean(numeric_only=True)],
        ignore_index=True,
    )
    assert not data.duplicated(by).any()
    signals = SIGNALS + [f"wave{i}" for i in range(7)] + [f"omega{i}" for i in range(5)]
    write(data.groupby(KEY, as_index=False)[signals].mean(), "replay")
    write(data.groupby(KEY + ["temperature"], as_index=False)[signals].mean(), "replay_by_T")
    rows = []
    for (m, channel), g in data.groupby(["material", "channel"]):
        main = PRIMARY[m]
        prefix = "native_" if m == "LJ" else ""
        for metric in SIGNALS:
            x = g.pivot(index="parent", columns=["model", "kind"], values=metric)
            for a, b in [
                ((main, "sim"), (main, "md")),
                ((main, "iid"), (main, "md")),
                ((main, "sim"), (main, "iid")),
                ((prefix + "ou", "sim"), (prefix + "fresh", "sim")),
                ((main, "sim"), (prefix + "white", "sim")),
                ((main, "sim"), (prefix + "uniform", "sim")),
            ]:
                if a in x and b in x:
                    rows.append(
                        pair_row(
                            x[a],
                            x[b],
                            material=m,
                            channel=channel,
                            metric=metric,
                            model=a[0],
                            kind=a[1],
                            other=b[0],
                            control=b[1],
                        )
                    )
    write(pd.DataFrame(rows), "spectral_pairs")


def stages():
    d = pd.read_csv(REPORT / "parents.csv.gz")
    d = d[(~d.physical) & d.draw.isin(["mean4", "static"])]
    rows = []
    for m, g in d.groupby("material"):
        g = g[g.model.isin(["input", PRIMARY[m]])].copy()
        g["stage"] = g.level + "_" + g.lag.astype(str)
        g["error"] = (g.estimate - g.time).abs()
        g["probability_error"] = (g.p - g.event) ** 2
        for metric in ["site", "top10", "error", "probability_error"]:
            x = g.pivot(index="parent", columns="stage", values=metric)
            for a, b in [
                ("1_atoms_0", "1_positions_0"),
                ("2_fields_0", "1_atoms_0"),
                ("2_fields_0", "2_frame_0"),
                ("3_state_0", "2_fields_0"),
                ("4_state_320", "3_state_0"),
                ("4_state_full_320", "4_state_320"),
                ("5_decode_320", "4_state_320"),
                ("6_direct_joint_0", "2_fields_0"),
                ("6_direct_spatial_0", "2_fields_0"),
                ("6_probe_joint_0", "6_direct_joint_0"),
            ]:
                if a in x and b in x:
                    rows.append(pair_row(x[a], x[b], material=m, metric=metric, stage=a, control=b))
    write(pd.DataFrame(rows), "stage_pairs")


if __name__ == "__main__":
    clocks()
    spectra()
    stages()
