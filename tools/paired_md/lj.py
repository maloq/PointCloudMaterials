"""Independent, continuously integrated LJ melts in reduced units, separate from the ps loader."""

import json
from pathlib import Path
import sys
import time
import numpy as np

BASE = (
    40,
    60,
    75,
    90,
    105,
    120,
    140,
    160,
    180,
    200,
    220,
    240,
    260,
    280,
    300,
    320,
    340,
    360,
    380,
    400,
    415,
    430,
    445,
    460,
    475,
    490,
    505,
    520,
    535,
    550,
    565,
    580,
    595,
    610,
    625,
    640,
    660,
    680,
    700,
    720,
    750,
    780,
    810,
    840,
)
COLD = (5, 10, 15, 20, 25, 30, 35, 50, 68, 82, 98, 112, 130, 150, 170, 190, 210, 250, 290, 330)
DEEP = (1, 2)
TEMPS = BASE + COLD + DEEP
SPLITS = (
    "test",
    "train",
    "test",
    "train",
    "test",
    "validation",
    "test",
    "train",
    "test",
    "test",
) * 4
ROOT = Path("../../datasets/lj_spheres_010tau")
N, RHO, RC = 2048, 0.99, 2.5
DT, STRIDE = 0.004, 25
MELT, QUENCH, START, ORIGIN, END = 2000, 32, 44, 60, 660
FORMAT = "lj.continuous.1"


def spec(i, *, long=False):
    if not 0 <= i < len(TEMPS) * len(SPLITS):
        raise ValueError("Invalid LJ index")
    # Preserve the original index, seed and filename for each of the first 44 temperatures.
    local = i
    for grid in (BASE, COLD, DEEP):
        size = len(grid) * len(SPLITS)
        if local < size:
            break
        local -= size
    r, k = divmod(local, len(grid))
    key = grid[k]
    seed = 724000011 + i * 101
    name = f"lj2048-T{key:03d}-p{r:02d}"
    root = ROOT
    if long:
        if SPLITS[r] != "test":
            raise ValueError("Long controls are held out")
        root = ROOT.parent / "lj_arrest_010tau"
        seed += 10000000
        name = "long-" + name
    return root / SPLITS[r] / (name + ".npz"), dict(
        format=FORMAT,
        source=name,
        split=SPLITS[r],
        rep=r,
        seed=seed,
        material="LJ",
        n_atoms=N,
        T_star=key / 1000,
        rho_star=RHO,
        units="lj",
        r_cut_sigma=RC,
        energy_shift=True,
        integrator="nve+langevin",
        zero_net_random_force=True,
        initial_velocity_seed=seed,
        bath_seeds=[seed + 1, seed + 2, seed + 3],
        melt_T_star=3.0,
        gammas=[3.0, 6.0, 0.35],
        melt_steps=MELT,
        quench_steps=QUENCH * STRIDE,
        md_step_tau=DT,
        stride=STRIDE,
        step_tau=DT * STRIDE,
        history_start=START,
        origin=ORIGIN,
        history_raw_frames=17,
        history_fields=16,
        history_tau=1.6,
        forecast_steps=3000 if long else 600,
        forecast_tau=300.0 if long else 60.0,
        training_steps=80,
        training_tau=8.0,
        vibration_steps=50,
        averaged_stride=100,
    )


def validate_clock(ticks, times, end=END):
    if not np.array_equal(ticks, MELT + np.arange(end + 1) * STRIDE):
        raise ValueError("Gap or shift in LJ integration steps")
    if times.shape != ticks.shape or not np.allclose(
        times, (ticks - MELT) * DT, atol=1e-10, rtol=0
    ):
        raise ValueError("Inconsistent LJ time relative to quench")
    if not np.allclose(np.diff(times), 0.1, atol=1e-10, rtol=0):
        raise ValueError("Nonconsecutive LJ frames")


def read(path, i, *, long=False):
    _, expected = spec(i, long=long)
    end = ORIGIN + expected["forecast_steps"]
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(str(a["metadata"]))
        assert all(meta[k] == v for k, v in expected.items())
        np.testing.assert_array_equal(a["atom_id"], np.arange(1, N + 1))
        ticks = a["md_step"]
        validate_clock(ticks, a["time_tau"], end)
        np.testing.assert_array_equal(a["avg_md_step"], ticks[ORIGIN::4])
        q, v, b, avg = (
            a["positions_sigma"],
            a["velocities_sigma_per_tau"],
            a["box_sigma"],
            a["avg_sigma"],
        )
        assert (
            q.shape == v.shape == (end + 1, N, 3)
            and b.shape == (3,)
            and avg.shape == (1 + expected["forecast_steps"] // 4, N, 3)
        )
        assert np.allclose(b, (N / RHO) ** (1 / 3)) and np.isfinite(v).all()
        assert (
            (q >= 0).all()
            and (q <= b + 1.0e-6).all()
            and (avg >= 0).all()
            and (avg <= b + 1.0e-6).all()
        )
        thermo = a["thermo_Tstar_Pstar_PE"]
        assert thermo.shape == (end + 1, 3) and np.isfinite(thermo).all()
        np.testing.assert_allclose(
            (v.astype(float) ** 2).sum((1, 2)) / (3 * N - 3), thermo[:, 0], rtol=1.0e-5
        )
        assert np.max(np.abs(v.mean(axis=1))) < 1.0e-4
        for now, prev in ((avg, q[ORIGIN::4]), (q[1:], q[:-1])):
            delta = now - prev
            delta -= b * np.rint(delta / b)
            if np.linalg.norm(delta, axis=-1).max() > 1.5:
                raise ValueError("Check atom identity or clock across phase boundaries")
    return q, b, ticks, meta, thermo


def generate(i, *, long=False):
    from lammps import lammps

    path, meta = spec(i, long=long)
    end = ORIGIN + meta["forecast_steps"]
    if path.exists():
        read(path, i, long=long)
        return
    start = time.monotonic()
    seed = meta["seed"]
    temp = meta["T_star"]
    lmp = lammps(cmdargs=["-screen", "none", "-log", "none"])
    lmp.commands_string(f"""
units lj
atom_style atomic
boundary p p p
atom_modify map array sort 0 0
lattice fcc {RHO}
region cell block 0 8 0 8 0 8 units lattice
create_box 1 cell
create_atoms 1 box
mass 1 1.0
pair_style lj/cut {RC}
pair_coeff 1 1 1.0 1.0 {RC}
pair_modify shift yes
neighbor 0.35 bin
neigh_modify delay 0 every 1 check yes
timestep {DT}
velocity all create 3.0 {seed} mom yes rot no dist gaussian
fix motion all nve
fix bath all langevin 3.0 3.0 {1 / 3} {seed + 1} zero yes
compute melt all msd com yes
thermo_style custom step temp press pe c_melt[4]
thermo_modify norm yes
thermo 20000
run {MELT}
""")
    meta["melt_msd_sigma2"] = float(lmp.extract_compute("melt", 0, 1)[3])
    meta["lammps"] = lmp.version()
    assert meta["melt_msd_sigma2"] > 0.5 and lmp.get_natoms() == N
    lo, hi = lmp.extract_box()[:2]
    box = np.subtract(hi, lo)
    assert np.allclose(box, (N / RHO) ** (1 / 3)) and np.allclose(lo, 0)
    # Continuous atom positions and velocities. Change only the thermostat between stages.
    lmp.commands_string(f"""
thermo_style custom step temp press pe
thermo_modify norm yes
uncompute melt
unfix bath
fix bath all langevin {temp} {temp} {1 / 6} {seed + 2} zero yes
compute unwrapped all property/atom xu yu zu
fix avg all ave/atom 1 50 50 c_unwrapped[1] c_unwrapped[2] c_unwrapped[3]
run 0
""")
    q, v = (np.empty((end + 1, N, 3), np.float32) for _ in range(2))
    stats = np.empty((end + 1, 3), float)
    ticks = np.empty(end + 1, np.int64)
    avg, avg_ticks = [], []
    for k in range(end + 1):
        if k == QUENCH + 1:
            lmp.commands_string(f"""unfix bath
fix bath all langevin {temp} {temp} {1 / 0.35} {seed + 3} zero yes
run 0
""")
        if k:
            lmp.command(f"run {STRIDE} pre no post no")
        ticks[k] = round(lmp.get_thermo("step"))
        q[k] = np.ctypeslib.as_array(lmp.gather_atoms("x", 1, 3)).reshape(N, 3) % box
        v[k] = np.ctypeslib.as_array(lmp.gather_atoms("v", 1, 3)).reshape(N, 3)
        stats[k] = [lmp.get_thermo(key) for key in ("temp", "press", "pe")]
        if k >= ORIGIN and (k - ORIGIN) % 4 == 0:
            ids = lmp.numpy.extract_atom("id")[:N].astype(int) - 1
            x = np.empty((N, 3), np.float32)
            x[ids] = lmp.numpy.extract_fix("avg", 1, 2)[:N, :3] % box
            avg.append(x)
            avg_ticks.append(ticks[k])
    lmp.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(
            stream,
            metadata=json.dumps(meta),
            atom_id=np.arange(1, N + 1),
            positions_sigma=q,
            velocities_sigma_per_tau=v,
            box_sigma=box,
            md_step=ticks,
            time_tau=(ticks - MELT) * DT,
            thermo_Tstar_Pstar_PE=stats,
            avg_sigma=avg,
            avg_md_step=avg_ticks,
        )
    read(tmp, i, long=long)
    tmp.replace(path)
    print(
        "READY",
        i,
        meta["source"],
        meta["split"],
        round(meta["melt_msd_sigma2"], 3),
        np.round(stats[[0, QUENCH, START, ORIGIN, end], 0], 4),
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    generate(int(sys.argv[1]))
