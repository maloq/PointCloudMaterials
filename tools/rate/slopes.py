"""Generate new, held-out MD on the shoulders of the TTT curve. One array task per repeat."""

import json
from pathlib import Path
import sys
import numpy as np
from fibwm import timing
from fibwm.data import read_md
from tools.rate.edges import DATA, OUT, original

GRID = {
    "Ni": (125, 375, 400, 460, 1075, 1120, 1175),
    "Al": (270, 320, 345, 535, 565, 585),
    "Fe": (800, 825, 875, 1075, 1125, 1150),
    "Al2O3": (1600, 1750, 1950, 2000),
    "Carbon": (2400, 2800, 3600, 4000),
}
HOLD = {"Ni": 400, "Al": 300, "Fe": 600, "Al2O3": 400, "Carbon": 200}
POINTS = [
    (m, t, d) for m in GRID for d in ((2.25, 3.05) if m == "Carbon" else (0.0,)) for t in GRID[m]
]
REPEATS = 8
DATASET = DATA / "thermal_ttt_slopes_010ps"


def spec(i, rep):
    mat, temp, rho = POINTS[i]
    if not 0 <= rep < REPEATS or i < 0:
        raise ValueError("Invalid parent")
    return mat, dict(
        condition=(temp, rho, rep),
        seed=622120001 + (i * REPEATS + rep) * 101,
        split="test",
        folder=DATASET / mat,
        hold_ps=HOLD[mat],
    )


def group(mat):
    return "slope_metal" if mat in ("Ni", "Al") else "slope_other"


def target(mat, campaign):
    t, d, r = campaign["condition"]
    name = f"ni2048-T{t}-melt{r:02d}" if mat == "Ni" else f"{mat}-rho{d:.2f}-T{t}-p{r:02d}"
    return campaign["folder"] / (name + ".npz")


def record(i, rep):
    from tools.paired_md import sim, simulate
    from tools.paired_md.phase import Observation

    mat, c = spec(i, rep)
    temp, rho, _ = c["condition"]
    path = target(mat, c)
    key = "potential_sha256" if mat == "Ni" else "sha256"
    potential = original(mat)[key]
    c["folder"].mkdir(exist_ok=True, parents=True)
    if mat == "Ni":
        simulate.simulate(c["folder"], 0, campaign=c)
    else:
        sim.POT["Al2O3"] = Path("../../al2o3_md_shards/AlO.vashishta")
        sim.run(mat, 0, campaign=c)
    md = read_md(path)
    q, b, ticks = md["positions"], md["box"], md["timesteps"]
    n = len(q[0])
    with np.load(path) as a:
        attrs = json.loads(str(a["metadata"]))
        assert attrs[key] == potential and md["seed"] == c["seed"] and md["split"] == "test"
        assert attrs.get("temperature_K", attrs.get("T")) == temp and attrs.get("rho", 0) == rho
        assert attrs.get("replicate", attrs.get("rep")) == rep
        assert attrs.get("cooling_ps", attrs.get("hold_start_ps")) == 20
        assert attrs["hold_ps"] == c["hold_ps"]
        assert len(ticks) == 201 + 10 * c["hold_ps"] and ticks[0] == 0
        assert np.isfinite(a["velocities_A_ps"]).all() and np.isfinite(q).all() and (b > 0).all()
        thermo = a["thermo_T_P_PE" if mat == "Ni" else "thermo"]
        assert np.isfinite(thermo).all()
        types = a["types"] if mat != "Ni" else np.ones(n, np.uint8)
    out = OUT / "raw" / group(mat) / f"{md['seed']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        with np.load(out) as a:
            assert a["source"] == path.stem and a["seed"] == md["seed"]
            np.testing.assert_array_equal(ticks[200:], a["ticks"])
        return
    obs = Observation(mat, types)
    tracked, largest, histogram = [], [], []
    for x, box in zip(q[200:], b[200:]):
        count, hist = obs(x, box)
        tracked.append(count)
        largest.append(obs.largest)
        histogram.append(hist)
    length = 1984 if mat == "Ni" else 984
    with out.with_suffix(".tmp").open("xb") as stream:
        np.savez_compressed(
            stream,
            positions=q[200:217],
            box=b[200:217],
            ticks=ticks[200:],
            md_step_ps=md["md_step_ps"],
            source=path.stem,
            material=mat,
            T_K=temp,
            density=rho,
            seed=md["seed"],
            n_atoms=n,
            rep=rep,
            split="test",
            potential=potential,
            tracked=tracked[17:],
            history_tracked=tracked[:17],
            largest=largest,
            histogram=histogram,
            measured_temperature=thermo[200:, 0],
            **timing(16, length),
        )
    out.with_suffix(".tmp").replace(out)
    print(
        "READY", mat, temp, rho, rep, md["seed"], len(tracked) - 17, max(tracked[17:]), flush=True
    )


def order():
    # Keep the long carbon jobs in the first wave and fill the second wave with short jobs.
    return sorted(
        range(len(POINTS)), key=lambda i: ["Carbon", "Fe", "Al2O3", "Ni", "Al"].index(POINTS[i][0])
    )


if __name__ == "__main__":
    if sys.argv[1] == "order":
        print(*order())
    else:
        record(int(sys.argv[2]), int(sys.argv[1]))
