"""Inputs and independent physical targets for the information ladder."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from fibwm import timing
from fibwm.data import check_clock
from fibwm.fields import estimate_r0, grid, weights, partition, pair_harmonics, SH_NORMS
from tools.dynamics.panel import field
from tools.dynamics.histories import CACHE
from tools.fate.atoms import save
from tools.information.atoms import OUT, SIZES
from tools.information.fit import ROOT


def invariant(x):
    a = x.astype(np.float32)
    u, v = a[..., 0, 4:], a[..., 1, 4:]
    edges = np.array([0, 3, 8, 15, 24, 37, 40])
    parts = [
        np.add.reduceat(z, edges[:-1], axis=-1) / np.diff(edges) for z in (u * u, u * v, v * v)
    ]
    return np.concatenate([a[..., :4].reshape(a.shape[:-2] + (8,)), *parts], -1)


def atom_view(q, b, v, r, material):
    # Nonlinear descriptors computed atom by atom before pooling. No phase labels.
    series = []
    vel = []
    h = []
    for t in (0, 4, 8, 12, 16):
        x = np.mod(q[t].astype(float), b[t])
        w = partition(weights(x, b[t], 8))
        den = np.asarray(w.sum(1)).reshape(-1, 1).clip(min=1.0e-6)
        pair = cKDTree(x, boxsize=b[t]).query_pairs(
            {"Ni": 3.2, "Al": 3.70, "LJ": 1.4}[material], output_type="ndarray"
        )
        i, j = pair.T
        c = pair_harmonics(x, b[t], pair, SH_NORMS)
        q6 = c[:, 36:49]
        q6 = q6 / np.linalg.norm(q6, axis=1, keepdims=True).clip(min=1.0e-9)
        h.append(q6)
        corr = (q6[i] * q6[j]).sum(-1)
        degree = np.bincount(pair.ravel(), minlength=len(x)).clip(min=1)

        def local(a):
            return np.bincount(pair.ravel(), weights=np.repeat(a, 2), minlength=len(x)) / degree

        count = local(corr > 0.5) * degree
        d = x[i] - x[j]
        d -= np.rint(d / b[t]) * b[t]
        dist = np.linalg.norm(d, axis=1) / r
        scalar = [
            degree,
            local(dist),
            local(dist**2) - local(dist) ** 2,
            local(corr),
            local(corr**2),
            count,
            (count >= 7).astype(float),
            np.linalg.norm(c[:, 16:25], axis=1),
            np.linalg.norm(c[:, 36:49], axis=1),
        ]

        def summarize(a):
            mean = (w @ a) / den
            return np.hstack([mean, np.maximum(0, (w @ (a * a)) / den - mean**2) ** 0.5])

        series.append(summarize(np.stack(scalar, 1)))
        speed = (v[t] - v[t].mean(0)) / r
        dv = speed[i] - speed[j]
        vel.append(
            summarize(
                np.stack(
                    [np.sum(speed**2, 1), local(np.sum(dv**2, 1)), local(np.sum(dv * d, 1))], 1
                )
            )
        )
    trace = []
    for lag in (1, 4, 8, 16):
        dx = x / b[-1] - q[-1 - lag] / b[-1 - lag]
        dx = (dx - np.rint(dx)) * b[-1] / r
        trace.append((w @ np.linalg.norm(dx, axis=1))[:, None] / den)
    for k in (0, 2, 3):
        trace.append((w @ np.sum(h[-1] * h[k], axis=-1))[:, None] / den)
    return np.hstack([series[-1], np.mean(series, 0), *trace]), np.hstack(
        [vel[-1], np.mean(vel, 0)]
    )


def one(p):
    dest = ROOT / "inputs" / p.name
    if dest.exists():
        return
    with np.load(p) as z:
        lj = str(z["material"]) == "LJ"
        unit = "tau" if lj else "ps"
        if lj:
            np.testing.assert_array_equal(z["ticks"], 3100 + 25 * np.arange(617))
            np.testing.assert_allclose(np.diff(z["time_tau"]), 0.1)
            assert z["step_tau"] == 0.1
        else:
            check_clock(z["ticks"], z["md_step_ps"])
        assert len(z["ticks"]) == 17 + int(z["forecast_steps"])
        q, b, v = z["positions"].astype(float), z["box"], z["velocities"].astype(float)
        assert len(q) == len(v) == len(b) == 17
        r = estimate_r0(q[-1], b[-1])
        g, pitch = grid(b[-1], r)
        assert g == 8
        history = np.stack([field(q, b, r, g, k) for k in range(1, 17)])
        if lj:
            save(
                ROOT / "lj_prefix" / p.name,
                start=history,
                pitch=pitch,
                parent=z["parent"],
                **timing(16, 0, unit=unit),
            )
            save(Path("fate/phase0") / p.name, parent=z["parent"], phase=z["phase"])
        elif z["blind"]:
            save(
                ROOT / "prefix" / p.name,
                start=history,
                pitch=pitch,
                parent=z["parent"],
                **timing(16, 0),
            )
        else:
            with np.load(CACHE / (str(z["source"]) + ".npz")) as a:
                np.testing.assert_array_equal(history, a["start"])
                np.testing.assert_allclose(a["pitch"], pitch)
        u = invariant(history)
        local = np.concatenate([u[-1], u.mean(0), u.std(0)], -1)
        atoms, vel = atom_view(q, b, v, r, str(z["material"]))
        attr = {k: z[k] for k in ("parent", "temperature", "material", "rep", "blind", "max0")}
        truth = {}
        for size in SIZES:
            t = int(z[f"event{size}"])
            xyz = z[f"xyz{size}"]
            target = np.zeros(g**3)
            if t >= 0:
                target = np.asarray(partition(weights(xyz, np.ones(3), g)).sum(1)).ravel() / len(
                    xyz
                )
                assert abs(target.sum() - 1) < 1.0e-5
            truth[f"time{size}"] = t
            truth[f"site{size}"] = target.astype(np.float32)
        suffix = z["check_q"]
        if len(suffix):
            assert len(suffix) == 80
            y = np.concatenate([q, suffix])
            boxes = np.concatenate([b, z["check_b"]])
            future = np.stack([field(y, boxes, r, g, k) for k in range(17, 97)])
            micro = {"md_step_tau": 0.004} if lj else {"md_step_ps": float(z["md_step_ps"])}
            save(
                ROOT / "check" / p.name,
                x=np.concatenate([history, future]),
                pitch=pitch,
                **attr,
                ticks=z["ticks"][:97],
                **micro,
                **timing(16, 80, unit=unit),
            )
        assert np.isfinite(local).all() and np.isfinite(atoms).all() and np.isfinite(vel).all()
        save(
            dest,
            fields=local.astype(np.float32),
            atoms=atoms.astype(np.float32),
            vel=vel.astype(np.float32),
            volume=b[-1].prod(),
            age=6.0 if lj else 1.6,
            pitch=pitch,
            **truth,
            **attr,
            **timing(16, 600 if lj else 960, unit=unit),
        )


if __name__ == "__main__":
    import sys

    luce = "lj" in sys.argv
    files = sorted((Path("fate/lj_audit") if luce else OUT).glob("*.npz"))
    assert len(files) == (320 if luce else 264)
    (ROOT / "lj_prefix").mkdir(exist_ok=True, parents=True)
    (ROOT / "prefix").mkdir(exist_ok=True, parents=True)
    (ROOT / "inputs").mkdir(exist_ok=True, parents=True)
    (ROOT / "check").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(one, files[::-1]))
    for key, n in (
        ("inputs", len(files)),
        ("check", 64 if luce else 132),
        ("lj_prefix" if luce else "prefix", 320 if luce else 104),
    ):
        assert sum((ROOT / key / p.name).exists() for p in files) == n
    print("END", flush=True)
