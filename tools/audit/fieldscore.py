"""Direct field/reader diagnostics on preselected melts and one unselected draw per melt."""

from functools import lru_cache
import math
import sys
from pathlib import Path

import numpy as np
from scipy import fft, stats
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from fibwm import data
from fibwm.fields import pair_harmonics, SH_NORMS
from tools.liquid import v3_suite as v3

from .events import DIST, D, first
from .panel import panel
from .roll import details
from .score import writer

LAGS = (1, 4, 16, 40, 80, 160, 320, 640)
STAGES = ("liquid", "precursor", "small", "boundary", "bulk")
BANDS = ["coord", "rho", "move", "var", "Q4", "Q6", "W4", "W6", "align", "disorder"]
radii = np.rint(D[0]).astype(int)
shells = np.eye(8)[radii]
shells /= shells.sum(0).clip(1)
axes = [(i, j) for i in range(1, 4) for j in (-1, 1)]


def gridmean(u):
    v = u.reshape(len(u), 8, 8, 8, *u.shape[2:])
    return (sum(np.roll(v, j, i) for i, j in axes) / 6).reshape(u.shape)


def unit(q):
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)


@lru_cache(maxsize=None)
def _cubic_tensor(l):
    """Integrate one observed degree for the passive W_l diagnostic."""
    z, weights = np.polynomial.legendre.leggauss(3 * l // 2 + 1)
    n = 3 * l + 1
    phi = np.tile(np.arange(n) * (2 * np.pi / n), len(z))
    z = np.repeat(z, n)
    r = np.sqrt(1 - z**2)
    xyz = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))
    pairs = np.column_stack((np.zeros(len(z), int), np.arange(1, len(z) + 1)))
    y = pair_harmonics(np.vstack((np.zeros(3), xyz)), np.full(3, 10.), pairs, SH_NORMS)
    y = y[1:, l**2:(l + 1)**2]
    w = np.repeat(weights * (2 * np.pi / n), n)
    return np.einsum("ni,nj,nk,n->ijk", y, y, y, w, optimize=True)


def cubic(q, l):
    u = unit(q)
    a = _cubic_tensor(l)
    f = math.factorial
    s = 3 * l // 2
    j = (-1) ** s * f(s) / f(s - l) ** 3 * math.sqrt(f(l) ** 3 / f(3 * l + 1))
    w = np.einsum("...i,ijk,...j,...k->...", u, a, u, u, optimize=True)
    return w / (j * math.sqrt((2 * l + 1) ** 3 / (4 * np.pi)))


def summary(x):
    q, v = x[..., 19:28], x[..., 28:41]
    norm = lambda z: np.linalg.norm(z, axis=-1)
    align = (unit(v) * gridmean(unit(v))).sum(-1)
    p = norm(v) * math.sqrt(4 * np.pi / 13) / 3
    return np.stack(
        [
            (x[..., 0] + 3) * math.sqrt(4 * np.pi),
            x[..., 1],
            np.expm1(x[..., 2]),
            x[..., 3],
            norm(q) * math.sqrt(4 * np.pi / 9) / 3,
            p,
            cubic(q, 4),
            cubic(v, 6),
            align,
            np.maximum(gridmean(p * p) - gridmean(p) ** 2, 0) ** 0.5,
        ],
        -1,
    )


def correlation(x, y):
    # Shell-average correlation via circular cross spectrum. DC removed per frame.
    a = x.reshape(len(x), 8, 8, 8, -1)
    b = y.reshape(len(y), 8, 8, 8, -1)
    a = a - a.mean((1, 2, 3), keepdims=True)
    b = b - b.mean((1, 2, 3), keepdims=True)
    cross = (fft.fftn(a, axes=(1, 2, 3)).conj() * fft.fftn(b, axes=(1, 2, 3))).sum(-1).mean(0)
    den = np.sqrt((a * a).sum() / len(a) * (b * b).sum() / len(b))
    return fft.ifftn(cross).real.ravel() @ shells / max(den, 1e-10)


def spectrum(x):
    v = x.reshape(len(x), 8, 8, 8, -1)
    f = fft.fftn(v - v.mean((1, 2, 3), keepdims=True), axes=(1, 2, 3))
    return (abs(f) ** 2).sum(-1).mean(0).ravel() @ shells / 512


def compare(x, y):
    x = x.reshape(-1, len(BANDS)).astype(float)
    y = y.reshape(-1, len(BANDS)).astype(float)
    scale = x.std(0).clip(1e-7)
    for k, name in enumerate(BANDS):
        a, b = x[:, k], y[:, k]
        yield {
            "metric": name,
            "md": a.mean(),
            "model": b.mean(),
            "md_sd": a.std(),
            "model_sd": b.std(),
            "w1": stats.wasserstein_distance(a, b) / scale[k],
            "p99_md": np.quantile(a, 0.99),
            "p99_model": np.quantile(b, 0.99),
        }
    rng = np.random.default_rng(42)
    a, b = [
        (v[rng.choice(len(v), min(512, len(v)), replace=False)] - x.mean(0)) / scale for v in (x, y)
    ]
    for i, j in ((5, 2), (4, 5), (1, 5), (5, 8)):
        u, v = a[:, [i, j]], b[:, [i, j]]
        kernel = lambda c, d: np.exp(-0.5 * cdist(c, d, "sqeuclidean")).mean()
        yield {
            "metric": "joint_" + BANDS[i] + "_" + BANDS[j],
            "md": np.corrcoef(u.T)[0, 1],
            "model": np.corrcoef(v.T)[0, 1],
            "mmd2": max(0, kernel(u, u) + kernel(v, v) - 2 * kernel(u, v)),
        }


def rank_score(truth, pred):
    a = rankdata(truth)
    b = rankdata(pred)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def temporal(x, y):
    for k in LAGS:
        i = np.arange(0, len(x) - k, 32)
        if not len(i):
            continue
        for key in ("rho", "move", "q4", "q6", "order", "align", "move_order", "order_move"):
            a, b = key.split("_") if "_" in key else (key, key)
            res = []
            for z in (x, y):
                # views: density, log MSD, full orientation, amplitude and neighbor alignment
                u, v = view(z[i], a), view(z[i + k], b)
                res.append(correlation(u, v))
            for j in range(8):
                yield {
                    "metric": key,
                    "lag": k,
                    "ps": 0.1 * k,
                    "r": j,
                    "md": res[0][j],
                    "model": res[1][j],
                }


def view(z, k):
    if k == "rho":
        return z[..., 1]
    if k == "move":
        return z[..., 2]
    if k == "q4":
        return z[..., 19:28]
    if k == "q6":
        return z[..., 28:41]
    if k == "order":
        return np.linalg.norm(z[..., 28:41], axis=-1)
    if k == "align":
        a = unit(z[..., 28:41])
        return (a * gridmean(a)).sum(-1)
    raise KeyError(k)


def increments(x, y):
    for key in ("rho", "move", "q4", "q6", "order", "align"):
        for z, kind in ((x, "md"), (y, "model")):
            u = view(z, key)
            d = np.diff(u, axis=0)
            yield {
                "metric": key,
                "kind": kind,
                "mean": d.mean(),
                "sd": d.std(),
                "skew": stats.skew(d, axis=None),
                "lag1": np.corrcoef(d[:-1].ravel(), d[1:].ravel())[0, 1],
                "tail": np.quantile(abs(d[::4]), 0.99),
            }
    qbins, mbins = [np.quantile(view(x[::16], k), [0.25, 0.5, 0.75]) for k in ("order", "move")]
    for z, kind in ((x, "md"), (y, "model")):
        u = view(z, "order")
        b = 4 * np.digitize(u[:-1], qbins) + np.digitize(z[:-1, :, 2], mbins)
        d = np.diff(u, axis=0)
        for i in range(16):
            vals = d[b == i]
            if len(vals):
                yield {
                    "metric": "drift",
                    "kind": kind,
                    "q": i // 4,
                    "mob": i % 4,
                    "n": len(vals),
                    "mean": vals.mean(),
                    "sd": vals.std(),
                }


def stages(obs, node, threshold):
    occ = node[..., 2] > 0.5
    near = gridmean(occ.astype("f4"))
    prec = view(obs, "align") > threshold
    return np.where(
        occ, np.where(node[..., 1] < 0.5, 2, np.where(near < 0.999, 3, 4)), prec.astype(int)
    )


def morphology(occ):
    """6-connected periodic domain metrics. Radius and surface in lattice units."""
    ids = np.flatnonzero(occ)
    if not len(ids):
        return {"n_components": 0, "volume": 0}
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    dist = D[np.ix_(ids, ids)] == 1
    n, lab = connected_components(csr_matrix(dist), directed=False)
    sel = ids[lab == np.bincount(lab).argmax()]
    boundary = (D[sel] == 1).sum() - (D[np.ix_(sel, sel)] == 1).sum()
    m = len(sel)
    out = {
        "n_components": n,
        "volume": m,
        "surface": boundary,
        "av": boundary / m,
        "sphericity": np.nan,
    }
    if 4 <= m < 256:
        # Minimum-image displacement about a circular centroid.
        pos = DIST[sel]
        center = np.angle(np.exp(2j * np.pi / 8 * pos).mean(0)) * 8 / (2 * np.pi)
        v = (pos - center + 4) % 8 - 4
        if np.ptp(v, axis=0).max() < 7:
            ev = np.linalg.eigvalsh(v.T @ v / m)
            out.update(
                rg=np.sqrt(ev.sum()),
                elongation=ev[-1] / max(ev.sum(), 1e-9),
                sphericity=np.cbrt(36 * np.pi * m * m) / boundary,
            )
    return out


def regions(x, y, md, sim, cut):
    for z, kind, node in ((x, "md", md), (y, "model", sim)):
        q = z[..., 28:41]
        phase = stages(z, node, cut)
        for j, name in enumerate(STAGES):
            keep = phase == j
            for k in LAGS:
                if k >= len(z):
                    continue
                idx = keep[:-k:8]
                a, b = q[:-k:8][idx], q[k::8][idx]
                if not len(a):
                    continue
                similarity = (unit(a) * unit(b)).sum(-1)
                yield {
                    "kind": kind,
                    "metric": "phase",
                    "phase": name,
                    "lag": k,
                    "ps": 0.1 * k,
                    "n": len(a),
                    "orient": similarity.mean(),
                    "retention": (phase[k::8][idx] == j).mean(),
                }
        # Reappearance at the same position after a full four-frame gap.
        on = phase >= 2
        if len(z) > 20:
            idx = on[:-20] & ~(on[1:-19] | on[2:-18] | on[3:-17] | on[4:-16])
            a = unit(q[:-20][idx])
            b = unit(q[20:][idx])
            if len(a):
                co = (a * b).sum(-1)
                hit = on[20:][idx]
                yield {
                    "kind": kind,
                    "metric": "return",
                    "n": len(hit),
                    "p": hit.mean(),
                    "orient": co[hit].mean() if hit.any() else np.nan,
                    "control": co[~hit].mean() if (~hit).any() else np.nan,
                }
        for i in range(0, len(z) - 16, 16):
            fg = on[i]
            morph = morphology(fg)
            yield dict(kind=kind, metric="morph", step=i + 1, **morph)
            if fg.sum() < 2 or fg.all():
                continue
            radius = D[fg].min(0)
            align = view(z[i : i + 1], "align")[0]
            for j in range(5):
                keep = (radius >= j) & (radius < j + 1)
                if not keep.any():
                    continue
                yield {
                    "kind": kind,
                    "metric": "shell",
                    "step": i + 1,
                    "r": j,
                    "n": keep.sum(),
                    "order": np.linalg.norm(q[i, keep], axis=-1).mean(),
                    "align": align[keep].mean(),
                    "mobility": z[i, keep, 2].mean(),
                    "rho": z[i, keep, 1].mean(),
                    "attachment": on[i + 16, keep].mean(),
                    "precursor": (phase[i, keep] == 1).mean(),
                }


def info(prices, md, sim):
    for label, node in (("md", md), ("model", sim)):
        # Anchor on the peak of predicted persistent mass for the first crossing.
        t = first(node[4:, :, 1].sum(-1) >= 30)
        if not t:
            continue
        i = int(t + 3)
        peak = int(node[i, :, 1].argmax())
        for lag in (-160, -80, -40, -16, 0, 80):
            if not 0 <= i + lag < len(prices):
                continue
            v = prices[i + lag]
            for j in range(10):
                yield {
                    "anchor": label,
                    "step": i + 1,
                    "lag": lag,
                    "ps": 0.1 * lag,
                    "prior": "adaptive" if j < 5 else "fixed",
                    "block": ("s", "low", "l4", "l6", "motion")[j % 5],
                    "near": v[D[peak] <= 1.75, j].mean(),
                    "far": v[D[peak] >= 3, j].mean(),
                    "box": v[:, j].mean(),
                }


def analyze(tag, r):
    i = r["parent"]
    path = Path("results") / tag / f"field-{i}.npz"
    ref = Path("results/MD") / f"{i}.npz"
    dest = Path("direct") / tag / str(i)
    if (dest / "complete").exists():
        return True
    if not (path.exists() and ref.exists()):
        return False
    x, _m, _ = data.load(v3.field(r))
    with np.load(path) as a, np.load(ref) as b:
        if a["parent"] != i or a["forecast_steps"] != 960:
            raise ValueError(path)
        y, sim, md, prices = [
            obj[k].astype("f4") for obj, k in ((a, "obs"), (a, "node"), (b, "node"), (a, "prices"))
        ]
        rec = a["recon"]
        core0 = first(b["truth"][4:, 6] >= 8)
    if any(not np.isfinite(t).all() for t in (x, y, prices, rec)):
        raise ValueError(path)
    hist = x[0, 15].astype("f4")
    x = x[0, 16:].astype("f4")
    dd = {
        "static": [],
        "temporal": [],
        "spectra": [],
        "increments": [],
        "maps": [],
        "region": [],
        "info": [],
    }
    for sc in (0, 1):
        a, b = x[:, :, sc], y[:, :, sc]
        for period, stop in (("all", 960), ("precore", int(core0 + 3) if core0 else 960)):
            if stop < 5:
                continue
            u, v = [summary(z[: stop : max(1, stop // 24)]) for z in (a, b)]
            dd["static"].extend(dict(scale=sc, window=period, **row) for row in compare(u, v))
        dd["temporal"].extend(dict(scale=sc, **row) for row in temporal(a, b))
        for name in ("rho", "move", "q4", "q6", "order", "align"):
            va, vb = [view(z[::16], name) for z in (a, b)]
            fa, fb = spectrum(va), spectrum(vb)
            for k in range(1, 8):
                dd["spectra"].append(
                    {"scale": sc, "metric": name, "k": k, "md": fa[k], "model": fb[k]}
                )
        for lag in LAGS:
            for name in ("align", "order", "move", "rho"):
                p, t, h, c = [
                    view(z[None], name).ravel()
                    for z in (b[lag - 1], a[lag - 1], hist[:, sc], rec[:, sc])
                ]
                dd["maps"].append(
                    {
                        "scale": sc,
                        "metric": name,
                        "lag": lag,
                        "sim": rank_score(t, p),
                        "copy": rank_score(t, h),
                        "reconstructed": rank_score(t, c),
                        "sim_mse": np.mean((p - t) ** 2),
                        "copy_mse": np.mean((h - t) ** 2),
                        "rec_mse": np.mean((h - c) ** 2),
                    }
                )
    cut = np.quantile(view(hist[None, :, 0], "align"), 0.75)
    dd["increments"] = list(increments(x[:, :, 0], y[:, :, 0]))
    dd["region"] = list(regions(x[:, :, 0], y[:, :, 0], md, sim, cut))
    dd["info"] = list(info(prices, md, sim))
    writer(
        dest,
        {
            k: [
                dict(parent=i, material=r["material"], cool=r.get("cooling_ps", 20), T=r["T"], **v)
                for v in vals
            ]
            for k, vals in dd.items()
            if vals
        },
    )
    (dest / "complete").write_text("1")
    return True


def task(pair):
    return analyze(*pair)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    rows = panel()
    selected = details(rows)
    todo = [(tag, r) for r in rows if r["parent"] in selected for tag in sys.argv[1:]]
    with ProcessPoolExecutor(8) as pool:
        print("complete", sum(pool.map(task, todo)), "of", len(todo))
