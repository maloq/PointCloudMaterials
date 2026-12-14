"""Event probes trained on a disjoint temperature grid and evaluated on unseen melts."""

import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from tools.information.fit import ROOT, SEEDS
from tools.information.simulate import LAGS, DRAWS

SAMPLES = ROOT / "samples"
PROBES = ROOT / "predictions"


def parents(lj):
    rows = []
    for p in sorted((ROOT / "inputs").glob("*.npz")):
        with np.load(p) as a:
            if (str(a["material"]) == "LJ") != lj:
                continue
            r = {
                k: a[k].item()
                for k in (
                    "parent",
                    "material",
                    "temperature",
                    "rep",
                    "age",
                    "volume",
                    "blind",
                    "max0",
                    "time30",
                    "time8",
                    "time60",
                    "forecast_steps",
                )
            }
            r.update(path=p)
            rows.append(r)
    data = pd.DataFrame(rows).sort_values(["material", "temperature", "rep"]).reset_index(drop=True)
    assert data.parent.nunique() == len(data) == (320 if lj else 264)
    for _, v in data.groupby("material"):
        assert not set(v[v.blind].temperature) & set(v[~v.blind].temperature)
    return data


def truth(g, size=30):
    cap = g.forecast_steps.to_numpy() - 4
    raw = g[f"time{size}"].to_numpy()
    lag = raw - 16
    at_risk = (raw < 0) | (lag > 0)
    cases = (lag > 0) & (lag <= cap)
    # First onset within the horizon, confirmed by four more real frames.
    t = np.where(cases, lag, cap)
    site = []
    for p in g.path:
        with np.load(p) as z:
            site.append(z[f"site{size}"])
    return at_risk, cases, t, np.asarray(site)


def spatial_auc(v, pos):
    # Same-frame random control over all grid centers, half-credit for ties.
    q = rankdata(v, axis=-1, method="average")
    return ((q - 0.5) * pos).sum(-1) / v.shape[-1]


def neighbors(x):
    a = x.reshape(len(x), 8, 8, 8, -1)
    return (sum(np.roll(a, k, i) for i in [1, 2, 3] for k in [-1, 1]) / 6).reshape(x.shape)


def spatial_model(x, site, learn):
    if x is None:
        return np.zeros(site.shape)
    # Estimate a local likelihood map. Every training event has unit weight.
    u = np.concatenate([x, neighbors(x)], -1).astype(float)
    u -= u.mean(1, keepdims=True)
    scale = np.sqrt(np.square(u[learn]).mean((0, 1))).clip(min=1.0e-7)
    u = np.clip(u / scale, -8, 8)
    a = u[learn].reshape(-1, u.shape[-1])
    y = site[learn].astype(float) * site.shape[-1] - 1
    w = np.linalg.solve((a.T @ a) / len(a) + 0.2 * np.eye(a.shape[1]), a.T @ y.ravel() / len(a))
    return u @ w


def summaries(x):
    return np.concatenate([x.mean(1), x.std(1), x.max(1)], -1)


def kernels(x, train):
    # Standardize and set the scale using the training split only.
    v = x.astype(float)
    avg = v[train].mean(0)
    sd = v[train].std(0)
    keep = sd > 1.0e-7
    z = ((v[:, keep] - avg[keep]) / sd[keep]).clip(-5.0, 5.0)
    if z.shape[1] == 0:
        return np.zeros((len(z), train.sum()))
    d = cdist(z, z[train], "sqeuclidean")
    bw = max(1.0e-6, np.median(d[train]))
    return 0.8 * np.exp(-d / bw) + 0.2 * (z @ z[train].T) / z.shape[1]


def forecasts(blocks, train, y):
    # Identical fixed kernel ridge hyperparameters, multi-output targets.
    gram = np.mean([kernels(x, train) for x in blocks], axis=0)
    bias = y[train].mean(0)
    return bias + gram @ np.linalg.solve(gram[train] + 0.15 * np.eye(train.sum()), y[train] - bias)


class Panel:
    def __init__(self, g, size):
        self.g = g
        self.size = size
        risk, hit, t, self.mask = truth(g, size)
        self.train = (~g.blind.to_numpy()) & risk
        self.test = g.blind.to_numpy() & risk
        self.target = np.stack([(hit & (t <= 320)), hit, t], axis=-1).astype(float)
        self.hit = hit
        self.cap = int(g.forecast_steps.iloc[0]) - 4
        self.meta = g[
            ["material", "parent", "rep", "temperature", "max0", "age", "forecast_steps"]
        ].copy()
        self.meta["size"] = size
        self.meta["unit"] = "tau" if g.material.iloc[0] == "LJ" else "ps"
        self.meta["event"] = hit.astype(int)
        self.meta["time"] = t * 0.1
        self.meta["event32"] = (hit & (t <= 320)).astype(int)
        self.meta["history_fields"] = 16
        self.meta["step"] = 0.1
        self.meta["history"] = 1.6
        self.meta["horizon"] = g.forecast_steps * 0.1
        self.physical = g[["temperature", "age", "volume"]].to_numpy()
        self.rows = []
        self.training_events = (self.train & hit).sum()

    def add(self, name, score, pred, lag, tag, fit, sample, with_meta=False):
        assert np.isfinite(score).all() and np.isfinite(pred).all()
        auc = spatial_auc(score, self.mask)
        # Fraction of event mass in highest-scoring decile, giving fractional tie credit.
        q = rankdata(score, axis=1, method="min")
        h = rankdata(score, axis=1, method="max")
        top = ((h - 0.90 * score.shape[1]) / (h - q + 1)).clip(0, 1)
        recall = (top * self.mask).sum(-1)
        y = self.meta.assign(
            level=name,
            model=tag,
            fit=fit,
            draw=sample,
            lag=lag,
            elapsed=lag * 0.1,
            physical=with_meta,
            p32=pred[:, 0].clip(0, 1),
            p=pred[:, 1].clip(0, 1),
            estimate=pred[:, 2].clip(1, self.cap) * 0.1,
            site=np.where(self.hit, auc, np.nan),
            top10=np.where(self.hit, recall, np.nan),
            training_parents=self.train.sum(),
            training_events=self.training_events,
        )
        self.rows.append(y.loc[self.test])

    def measure(self, name, x, lag=0, tag="input", fit=0, sample="static", context=None, both=True):
        score = spatial_model(x, self.mask, self.train & self.hit)
        blocks = []
        if x is not None:
            blocks.append(summaries(x))
        if context is not None:
            blocks.append(context)
        if not blocks:
            self.add(
                name,
                score,
                forecasts([self.physical], self.train, self.target),
                lag,
                tag,
                fit,
                sample,
                True,
            )
            return
        self.add(name, score, forecasts(blocks, self.train, self.target), lag, tag, fit, sample)
        if both:
            self.add(
                name,
                score,
                forecasts([*blocks, self.physical], self.train, self.target),
                lag,
                tag,
                fit,
                sample,
                True,
            )


def inputs(g, panel):
    r = []
    for p in g.path:
        with np.load(p) as a:
            r.append([a[k] for k in ["fields", "atoms", "vel"]])
    fields, atoms, vel = (np.stack(m) for m in zip(*r))
    panel.measure("0_T_age_V", None)
    panel.measure("0_T", None, context=g[["temperature"]].to_numpy(), both=False)
    panel.measure("1_positions", np.concatenate([fields, atoms], -1))
    panel.measure("1_atoms", np.concatenate([fields, atoms, vel], -1))
    panel.measure("2_fields", fields)
    panel.measure("2_frame", fields[:, :, :26])


def load_samples(g, mode, seed, lj):
    arrays = []
    for cohort, count in [(2, 5)] if lj else [(0, 4), (1, 3)]:
        files = sorted(SAMPLES.glob(f"{mode}-{seed}-{cohort}-*.npz"))
        if len(files) != count:
            raise FileNotFoundError((mode, seed, cohort, len(files)))
        for p in files:
            with np.load(p) as z:
                assert z["mode"] == mode and z["fit"] == seed and z["draws"] == DRAWS
                assert z["forecast_steps"] == (600 if lj else 960)
                assert np.array_equal(z["lags"], LAGS)
                assert z["step_tau" if lj else "step_ps"] == 0.1
                arrays.append(
                    {
                        k: z[k]
                        for k in [
                            "parent",
                            "view",
                            "context",
                            "events0",
                            "site0",
                            "events1",
                            "site1",
                            "rates",
                        ]
                    }
                )
    parents = np.concatenate([v["parent"] for v in arrays])
    order = pd.Index(parents)
    assert order.is_unique and set(order) == set(g.parent)
    ij = order.get_indexer(g.parent)
    return {k: np.concatenate([v[k] for v in arrays])[ij].astype(np.float32) for k in arrays[0]}


def measured(panel, data, tag, seed):
    for d, draw in enumerate(["single", "mean4"]):
        v = data["view"][:, d]
        c = data["context"][:, d]
        for j, k in enumerate(LAGS):
            name = "3_state" if k == 0 else "4_state"
            panel.measure(name, v[:, j, 0], k, tag, seed, draw)
            # Retained slow initialization and environment are explicitly costed.
            panel.measure(name + "_full", v[:, j, 0], k, tag, seed, draw, context=c)
            panel.measure("5_decode", v[:, j, 1], k, tag, seed, draw)
        for k, meter in enumerate(("joint", "spatial")):
            ev = data[f"events{k}"]
            sm = data[f"site{k}"]
            e = ev[:, 0] if d == 0 else ev.mean(1)
            s = sm[:, 0] if d == 0 else sm.mean(1)
            # Censored draws get the full restricted time, prior to averaging.
            clipped = ev[:, :, 0].clip(max=panel.cap)
            out = np.stack([e[:, 5], e[:, 1], clipped[:, 0] if d == 0 else clipped.mean(1)], -1)
            panel.add("6_direct_" + meter, s[:, :, 0], out, 0, tag, seed, draw)
            panel.measure("6_probe_" + meter, s, 0, tag, seed, draw, context=e)


def run(lj, tag, size=30):
    PROBES.mkdir(exist_ok=True, parents=True)
    stem = ("lj" if lj else "metals") + f"_{tag}_{size}"
    allg = parents(lj)
    panels = {m: Panel(g.reset_index(drop=True), size) for m, g in allg.groupby("material")}
    if tag == "input":
        for panel in panels.values():
            inputs(panel.g, panel)
    else:
        rates = []
        for seed in SEEDS:
            data = load_samples(allg, tag, seed, lj)
            for m, sub in allg.groupby("material"):
                measured(panels[m], {k: v[sub.index] for k, v in data.items()}, tag, seed)
            rate = allg[["parent", "blind", "material", "temperature"]].copy()
            rate["model"] = tag
            rate["fit"] = seed
            keys = "init_s init_e init_m op_s op_e op_m env slow_state slow_env".split()
            rate[keys] = data["rates"]
            rate["op"] = rate[["op_s", "op_e", "op_m"]].sum(1)
            rate["state"] = rate[["init_s", "init_e", "init_m"]].sum(1)
            rates.append(rate)
        pd.concat(rates).to_csv(PROBES / (stem + "_rates.csv"), index=False)
    df = pd.concat([d for p in panels.values() for d in p.rows], ignore_index=True)
    dest = PROBES / (stem + ".csv.gz")
    df.to_csv(dest.with_suffix(".tmp"), index=False, compression="gzip")
    dest.with_suffix(".tmp").replace(dest)
    print("PROBE", stem, len(df), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[2:]:
        run(sys.argv[1] == "lj", tag)
