"""Prepare causal 16-field restarts. The location is used only for scoring."""

import sys
import time
import numpy as np
from fibwm import timing
from fibwm.fields import project, grid, estimate_r0, centers, weights, partition
from tools.fate.atoms import ROOT, paths, read, save, N
from tools.fate.stages import first
from tools.fate.lineage import center

LAGS = (0, 4, 16, 80)


def choose(size, off, mass):
    # First visible 8+ patch including t0. Do not retry if the first is already large.
    for t in range(16, len(off) - 1):
        a, b = off[t : t + 2]
        if b > a and max(size[a:b]) >= 8:
            if max(size[a:b]) < 30 and mass[t] < 0.05 * N:
                yield "small", t
            break
    k = first(mass[17:] >= 0.05 * N)
    if k >= 0:
        yield "five", 17 + k + 4


def masks(site, side, pitch):
    delta = centers(side)[None] - np.stack((site, (site + 0.5) % 1))[:, None]
    return np.linalg.norm(delta - np.rint(delta), axis=-1) * side * pitch <= 2.5


def prepare(p):
    groups = ROOT / "groups" / p.name
    dest = ROOT / "starts" / p.stem
    if (dest / "done.npz").is_file():
        return
    for _ in range(240):
        if groups.exists():
            break
        time.sleep(5)
    with np.load(groups) as g:
        size, off, ids, mass = [g[k] for k in ("size", "offsets", "ids", "mass")]
        parent = int(g["parent"])
        starts = np.r_[0, np.cumsum(size, dtype=int)]
        clocks = g["ticks"]
    origins = list(choose(size, off, mass[:, 1]))
    complete = 0
    if origins:
        q, b, ref, meta = read(p)
        assert meta["parent"] == parent
        np.testing.assert_array_equal(clocks, meta["ticks"])
        np.testing.assert_array_equal(ref, mass[:, 1])
        # Geometry is fixed at the original 1.6 ps origin, identical to the MD meter control.
        r = estimate_r0(q[16], b[16])
        side, pitch = grid(b[16], r)
    for name, t in origins:
        if t + 80 >= len(q):
            continue
        assert t + 80 < len(off) - 1
        lo, hi = off[t : t + 2]
        j = lo + int(np.argmax(size[lo:hi]))
        atoms = ids[starts[j] : starts[j + 1]]
        site = center(q[t, atoms] / b[t])
        region = masks(site, side, pitch)

        def field(k):
            prev = q[k - 1].astype(float) / b[k - 1] * b[k]
            return project(q[k], prev, b[k], r, side).astype(np.float16)

        hist = np.stack([field(k) for k in range(t - 15, t + 1)])
        assert np.isfinite(hist).all()
        save(
            dest / f"{name}_prefix.npz",
            history=hist,
            pitch_r0=pitch,
            side=side,
            n_atoms=N,
            parent=parent,
            split="test",
            origin=t,
            ticks=clocks[t - 16 : t + 1],
            md_step_ps=meta["md_step_ps"],
            **timing(16, 80),
        )
        samples, exact, shares = [], [], []
        for lag in LAGS:
            k = t + lag
            a, b1 = off[k : k + 2]
            indices = ids[starts[a] : starts[b1]]
            if len(indices):
                w = partition(weights(q[k, indices], b[k], side))
                exact.append((region @ np.asarray(w.sum(1)).ravel()))
            else:
                exact.append(np.zeros(2))
            shares.append(
                max(
                    (
                        len(np.intersect1d(atoms, ids[starts[u] : starts[u + 1]]))
                        for u in range(a, b1)
                    ),
                    default=0,
                )
                / len(atoms)
            )
            samples.append(field(k))
        save(
            dest / f"{name}_truth.npz",
            region=region,
            site=site,
            exact=exact,
            share=shares,
            count=len(atoms),
            material=meta["material"],
            temperature=meta["temperature"],
            parent=parent,
            lags=LAGS,
            fields=samples,
            origin=t,
            mass=ref[t - 4 : t + 81],
            ticks=clocks[t - 16 : t + 81],
            md_step_ps=meta["md_step_ps"],
            **timing(16, 80),
        )
        complete += 1
    save(dest / "done.npz", parent=parent, candidates=len(origins), complete=complete)
    print("READY", p.stem, len(origins), complete, flush=True)


if __name__ == "__main__":
    files = paths("metals")
    for arg in sys.argv[1:]:
        prepare(files[int(arg)])
