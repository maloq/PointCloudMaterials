"""Short conditional, long unconditional and paid-memory diagnostics."""

from itertools import product
import numpy as np
import pandas as pd
from tools.dynamics.fit import VARIANTS, SEEDS
from tools.dynamics.order_report import average, read, write, REPORT, ci
from tools.dynamics.evaluate import NAMES


KEYS = ["material", "mode", "meter"]
BITS = "state_bpc state_memory env_bits op_bpc op_memory global_state_bits global_env_bits".split()


def verified(name):
    d = read(name, len(VARIANTS) * len(SEEDS))
    assert set(zip(d["mode"], d.fit)) == set(product(VARIANTS, SEEDS))
    assert d.groupby(["mode", "fit"]).size().nunique() == 1
    if name != "probes":
        assert (d.history_fields == 16).all() and (d.step_ps == 0.1).all()
        assert np.isfinite(d[BITS]).all().all()
        assert d[d["mode"].str.startswith("hard")].op_bpc.max() < 16.001
    return d


def matched():
    d = verified("matched")
    assert len(d) == 198 * 8 * 2 * 36 and (d.forecast_steps == 80).all()
    ref = pd.read_csv("fate/report/restarts.csv.gz").query("mode in ['read','md']")
    table = pd.concat([d, ref], ignore_index=True)
    by = KEYS + ["band", "landmark"]
    cols = ["reach5", "reach10", "below5", "excess4", "excess16", "excess80", "pct80"] + BITS
    table = pd.concat([table, table.assign(band="all")])
    g = table.groupby(by + ["temperature", "parent"], as_index=False)[cols].mean()
    g.to_csv(REPORT / "matched_parents.csv.gz", index=False)
    s = g.groupby(by)
    write(s[cols].mean().join(s.size().rename("n")).reset_index(), "restarts")
    write(table.groupby(by + ["fit"], as_index=False)[cols].mean(), "restarts_fits")
    truth = g[g["mode"] == "md"].set_index(["landmark", "band", "parent"]).reach10
    rows = []
    for group, x in g.groupby(by):
        m, mode, meter, band, point = group
        if mode not in VARIANTS:
            continue
        base = "hard" if mode.startswith("hard") else "base"
        mask = (g.material == m) & (g.meter == meter) & (g.landmark == point) & (g.band == band)
        p = x.set_index("parent").reach10
        b = g[mask & (g["mode"] == base)].set_index("parent").reach10.loc[p.index]
        y = truth.loc[point, band, :].loc[p.index]
        rows.append(
            dict(
                zip(by, group),
                baseline=base,
                observed=y.mean(),
                sim=p.mean(),
                brier=((y - p) ** 2).mean(),
                **average(p - b),
            )
        )
    write(pd.DataFrame(rows), "restart_effects")


def shape(a, b):
    # Time in ps. Equal weight for each sampled temperature.
    delta = a - b
    return np.sqrt(np.mean((delta - delta.mean(axis=-1, keepdims=True)) ** 2, axis=-1))


def rank_pairs(x, y):
    i, j = np.triu_indices(len(x), 1)
    ok = x[i] != x[j]
    ranks = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return ((1 + ranks[ok]) / 2).sum(), ok.sum()


def ttt():
    d = verified("long")
    assert len(d) == 160 * 4 * 2 * 36
    assert (d.forecast_steps == np.where(d.material == "Ni", 1984, 984)).all()
    assert d.groupby("parent")[["md10", "md5"]].nunique().max().max() == 1
    for v in ("t5", "t10", "md5", "md10"):
        d[v + "p"] = (d[v] >= 0).astype(float)
        d[v] = np.where(d[v] < 0, d.forecast_steps - 4, d[v]) * 0.1
    by = KEYS + ["band", "temperature"]
    cols = [s + k for s in ("t5", "md5", "t10", "md10") for k in ("", "p")] + BITS
    g = d.groupby(by + ["parent"], as_index=False)[cols].mean()
    g.to_csv(REPORT / "ttt_parents.csv.gz", index=False)
    write(g.groupby(by, as_index=False)[cols].mean(), "curves")
    write(d.groupby(by + ["fit"], as_index=False)[cols].mean(), "curves_fits")
    rng = np.random.default_rng(6923)
    sample = rng.integers(8, size=(3000, 10, 8))

    def boot(a):
        return a[np.arange(10)[None, :, None], sample].mean(-1)

    scores = []
    for group, a in g.groupby(KEYS):
        m, mode, meter = group
        base = "hard" if mode.startswith("hard") else "base"
        ix = ["temperature", "parent"]
        a = a.sort_values(ix)
        ref = g[(g["mode"] == base) & (g.material == m) & (g.meter == meter)].sort_values(ix)
        assert np.array_equal(ref[ix], a[ix]) and (a.groupby("temperature").size() == 8).all()
        temp = np.unique(a.temperature)
        for k in ("5", "10"):
            x = a["md" + k].to_numpy().reshape(10, 8)
            y = a["t" + k].to_numpy().reshape(10, 8)
            b = ref["t" + k].to_numpy().reshape(10, 8)
            cx, cy = x.mean(1), y.mean(1)
            lo, hi = ci(shape(boot(x), boot(y)) - shape(boot(x), boot(b)))
            num, n = np.sum([rank_pairs(u, v) for u, v in zip(x, y)], axis=0)
            prob = a["t" + k + "p"]
            target = a["md" + k + "p"]
            scores.append(
                dict(
                    zip(KEYS, group),
                    threshold=k,
                    shape=shape(cx, cy),
                    baseline=base,
                    difference=shape(cx, cy) - shape(cx, b.mean(1)),
                    lo=lo,
                    hi=hi,
                    mae=abs(cx - cy).mean(),
                    r=np.corrcoef(cx, cy)[0, 1],
                    nose=temp[cy.argmin()],
                    true_nose=temp[cx.argmin()],
                    cold=prob[a.band == "cold"].mean(),
                    hot=prob[a.band == "hot"].mean(),
                    cold_md=target[a.band == "cold"].mean(),
                    hot_md=target[a.band == "hot"].mean(),
                    brier=((prob - target) ** 2).mean(),
                    concordance=num / n,
                    pairs=n,
                    rate=a.op_bpc.mean(),
                )
            )
    write(pd.DataFrame(scores), "ttt")


def memory():
    a = verified("probes")
    d = a[a.material != "LJ"]
    assert len(d) == 154 * 36 and (d.step_ps == 0.1).all()
    cols = "m0 m_gap m16 e16 sim_gap md_gap persistence real_future turn_future real_start turn_start tempo initial initial_mem real_op op_mem turn_op".split()
    by = ["material", "mode", "returned"]
    g = d.groupby(by + ["parent"], as_index=False)[cols].mean()
    g.to_csv(REPORT / "orientation_parents.csv.gz", index=False)
    write(g.groupby(by, as_index=False)[cols].mean(), "orientation")
    r = []
    for group, x in g.groupby(by):
        m, tag, back = group
        base = "hard" if tag.startswith("hard") else "base"
        ref = g[(g.material == m) & (g.returned == back) & (g["mode"] == base)].set_index("parent")
        p = x.set_index("parent")
        for key, z in [
            ("turn", p.turn_future),
            ("copy", p.persistence),
            ("baseline", ref.real_future),
        ]:
            r.append(dict(zip(by, group), control=key, **average(p.real_future - z)))
    write(pd.DataFrame(r), "orientation_effects")
    lj = a[a.material == "LJ"]
    assert len(lj) == 64 * 36 and (lj.step_tau == 0.1).all()
    write(
        lj.groupby(["mode", "temperature"], as_index=False)[
            "tempo0 tempo tempo80 md4 md16 md80 retained4 retained16 retained80 future4 future16 future80".split()
        ].mean(),
        "lj",
    )


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True, parents=True)
    matched()
    memory()
    ttt()
    print("END", flush=True)
