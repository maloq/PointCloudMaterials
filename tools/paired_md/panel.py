"""Paired Ni/Al holdout. Run from the gpu-gw project root."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from fibwm import timing
from fibwm.data import check_clock

ROOT = Path("datasets/ttt_paired_010ps")
PLAN = {
    "Al": (
        [180, 330, 380, 430, 505, 580, 800],
        100,
        "768a9ad9b0cda57f36523b5d247942130101b26b0cbbd9d30c7bd7e1decc7ae3",
    ),
    "Ni": (
        [425, 725, 825, 925, 1025, 1125, 1275],
        200,
        "acc8bd87f61dd67ecd8f72a6f181d6aafe52ca45b29fe6c15cec7c39c0bf76df",
    ),
}
CASES = [
    (mat, temp, 300 + rep, 634120001 + rep * 131 + j * 10000)
    for rep in range(10)
    for j, (mat, (grid, _, _)) in enumerate(PLAN.items())
    for temp in grid
]


def name(mat, temp, rep):
    return f"ni2048-T{temp}-melt{rep}" if mat == "Ni" else f"Al-rho0.00-T{temp}-p{rep}"


def inspect(path, mat, temp, rep, seed):
    _, cap, potential = PLAN[mat]
    with np.load(path) as a:
        m = json.loads(str(a["metadata"]))
        dt = m.get("md_step_ps", m.get("dt"))
        ticks = a["md_step"]
        check_clock(ticks, dt)
        np.testing.assert_array_equal(ticks, np.arange(201 + 10 * cap) * 100)
        np.testing.assert_array_equal(a["atom_id"], np.arange(1, 2049))
        if (
            m["seed"],
            m["split"],
            m["hold_ps"],
            m.get("temperature_K", m.get("T")),
            m.get("replicate", m.get("rep")),
            m.get("potential_sha256", m.get("sha256")),
        ) != (seed, "test", cap, temp, rep, potential):
            raise ValueError(f"Protocol mismatch in {path}")
        q, v, box = a["positions_A"], a["velocities_A_ps"], a["box_A"]
        if q.shape != v.shape or q.shape != (len(ticks), 2048, 3) or box.shape != (len(ticks), 3):
            raise ValueError(path)
        if not all(np.isfinite(x).all() for x in (q, v, box)) or np.any(box <= 0):
            raise ValueError(path)
        initial = hashlib.sha256(b"".join(x[0].tobytes() for x in (q, v, box))).hexdigest()
    return q, box, ticks, dt, initial


def measure(path, mat, temp, rep, seed, dest):
    from phase import Observation

    q, box, ticks, dt, initial = inspect(path, mat, temp, rep, seed)
    obs = Observation(mat, np.ones(2048, np.uint8), component_minimum=2)
    rows = []
    for xyz, cell in zip(q, box):
        count, _ = obs(xyz, cell)
        sizes = np.asarray([len(c) for c in obs.components], dtype=int)
        if count != sizes[sizes >= 4].sum():
            raise ValueError("PTM component mismatch")
        rows.append((count, obs.largest, *np.histogram(sizes, [2, 4, 10, 30, 2049])[0]))
    stats = np.asarray(rows, dtype=np.int32)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(
            stream,
            mat=mat,
            temp=temp,
            parent=seed,
            rep=rep,
            split="test",
            parent_sha256=initial,
            time_ps=(ticks - ticks[200]) * dt,
            md_step=ticks,
            md_step_ps=dt,
            fraction=stats[:, 0] / 2048,
            largest=stats[:, 1],
            cluster_counts=stats[:, 2:],
            cluster_size_lower_bounds=[2, 4, 10, 30],
            history_start=200,
            forecast_origin=216,
            **timing(16, len(ticks) - 217),
        )
    dest.with_suffix(".tmp").replace(dest)
    print("verified", mat, temp, rep, seed, initial, flush=True)


def run(i):
    mat, temp, rep, seed = CASES[i]
    out = ROOT / mat
    out.mkdir(exist_ok=True, parents=True)
    job = dict(condition=(temp, 0, rep), seed=seed, hold_ps=PLAN[mat][1], folder=out, split="test")
    file = name(mat, temp, rep) + ".npz"
    dest = ROOT / "observations" / mat / file
    if not (out / file).exists():
        if mat == "Ni":
            from simulate import simulate

            simulate(out, i, campaign=job)
        else:
            from sim import run as simulate

            simulate(mat, i, campaign=job)
    if not dest.exists():
        measure(out / file, mat, temp, rep, seed, dest)


def verify():
    rows = []
    parents = {}
    for mat, temp, rep, seed in CASES:
        file = name(mat, temp, rep) + ".npz"
        with np.load(ROOT / "observations" / mat / file) as a:
            initial = str(a["parent_sha256"])
            if parents.setdefault(seed, initial) != initial or int(a["parent"]) != seed:
                raise ValueError(f"Different initial melt in {file}")
            check_clock(a["md_step"], float(a["md_step_ps"]))
            rows.append(
                dict(
                    file=f"{mat}/{file}",
                    material=mat,
                    T_K=temp,
                    parent=seed,
                    parent_sha256=initial,
                    split="test",
                    hold_ps=PLAN[mat][1],
                    **timing(16, PLAN[mat][1] * 10 - 16),
                )
            )
    if len(set(parents.values())) != 20 or len(rows) != 140:
        raise ValueError("Unexpected panel size")
    (ROOT / "manifest.json").write_text(json.dumps(rows, indent=2))
    print("Complete", len(rows), "branches", len(parents), "parents")


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    else:
        run(int(sys.argv[1]))
