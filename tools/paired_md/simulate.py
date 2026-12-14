"""Independent isothermal Ni melts on the 2,048-atom periodic cell."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from lammps import lammps


TEMPS = (350, 500, 650, 750, 850, 950, 1000, 1050, 1100, 1200)
REPEATS = 6
HOLD_PS = 200
POTENTIAL = Path(
    "/home/ids/vmorozov/rmwm_cluster/configs/simulation/potentials/ni_mendelev2012/Ni1_Mendelev_2012.eam.fs"
)
SHA = "acc8bd87f61dd67ecd8f72a6f181d6aafe52ca45b29fe6c15cec7c39c0bf76df"


def simulate(result, index, *, campaign=None):
    if campaign is None:
        temp, replicate = TEMPS[index // REPEATS], index % REPEATS
        seed, hold_ps = 26121101 + index * 101, HOLD_PS
    else:
        temp, _, replicate = campaign["condition"]
        seed, hold_ps = campaign["seed"], campaign["hold_ps"]
    name = f"ni2048-T{temp}-melt{replicate:02d}"
    target = result / (name + ".npz")
    if target.exists():
        return
    if hashlib.sha256(POTENTIAL.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected Ni potential")
    n = 2048
    frames = (20 + hold_ps) * 10 + 1
    q, v = (np.empty((frames, n, 3), np.float16) for _ in range(2))
    boxes = np.empty((frames, 3), np.float32)
    stats = np.empty((frames, 3), np.float64)
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    lmp.commands_string(f"""
units metal
atom_style atomic
boundary p p p
atom_modify map array sort 0 0
lattice fcc 3.68
region cell block 0 8 0 8 0 8 units lattice
create_box 1 cell
create_atoms 1 box
mass 1 58.71
pair_style eam/fs/opt
pair_coeff * * {POTENTIAL} Ni
neighbor 0.6 bin
neigh_modify every 1 delay 0 check yes
timestep 0.001
velocity all create 2300 {seed} mom yes rot no dist gaussian loop all
fix bath all npt temp 2300 2300 0.1 iso 0 0 1.0
thermo 20000
run 20000
compute melt all msd com yes
thermo_style custom step temp press pe c_melt[4]
run 20000
""")
    msd = float(lmp.extract_compute("melt", 0, 1)[3])
    assert lmp.get_natoms() == n

    def record(i):
        lo, hi = lmp.extract_box()[:2]
        box = np.subtract(hi, lo)
        coords = np.ctypeslib.as_array(lmp.gather_atoms("x", 1, 3)).reshape(n, 3)
        vel = np.ctypeslib.as_array(lmp.gather_atoms("v", 1, 3)).reshape(n, 3)
        q[i] = np.mod(coords - lo, box)
        v[i] = vel
        boxes[i] = box
        stats[i] = [lmp.get_thermo(key) for key in ("temp", "press", "pe")]
        assert round(lmp.get_thermo("step")) == i * 100

    lmp.commands_string(f"""
thermo_style custom step temp press pe
uncompute melt
unfix bath
reset_timestep 0
fix bath all npt temp 2300 {temp} 0.1 iso 0 0 1.0
run 0
""")
    record(0)
    for i in range(1, frames):
        if i == 201:
            lmp.commands_string(
                f"unfix bath\nfix bath all npt temp {temp} {temp} 0.1 iso 0 0 1.0\nrun 0"
            )
        begin, end = (0, 20000) if i <= 200 else (20000, (frames - 1) * 100)
        lmp.command(f"run 100 start {begin} stop {end} pre no post no")
        record(i)
    lmp_version = lmp.version()
    lmp.close()
    assert np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(stats).all()
    args = dict(
        source=name,
        temperature_K=temp,
        replicate=replicate,
        seed=seed,
        n_atoms=n,
        potential_sha256=SHA,
        dt_ps=0.1,
        md_step_ps=0.001,
        melt_ps=40,
        cooling_ps=20,
        hold_ps=hold_ps,
        melt_msd_A2_20ps=msd,
        lammps_version=lmp_version,
        thermostat_ps=0.1,
        barostat_ps=1.0,
        pressure_bar=0,
        ensemble="isotropic NPT",
    )
    if campaign is not None and "split" in campaign:
        args["split"] = campaign["split"]
    with target.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(
            stream,
            positions_A=q,
            velocities_A_ps=v,
            box_A=boxes,
            md_step=np.arange(frames) * 100,
            thermo_T_P_PE=stats,
            atom_id=np.arange(1, n + 1),
            metadata=json.dumps(args),
        )
    target.with_suffix(".tmp").replace(target)
    print(name, msd, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int, choices=range(len(TEMPS) * REPEATS))
    p.add_argument("--out", type=Path, default=Path("datasets/ni_ttt_2048_010ps"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    simulate(a.out, a.index)
