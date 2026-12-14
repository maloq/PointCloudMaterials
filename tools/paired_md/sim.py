"""Native 0.1 ps isothermal panel. Independent random velocities per parent."""

import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from lammps import lammps


ROOT = Path("datasets/thermal_ttt_010ps")
BASE = Path("/home/ids/vmorozov")
CARBON_POT = Path(
    "/home/infres/vmorozov/miniconda3/envs/pointnet-torch214/lib/python3.12/site-packages/lammps/share/lammps/potentials/C.lcbop"
)
POT = {
    "Al": BASE / "rmwm_cluster/configs/simulation/potentials/al_mendelev2008/Al1.eam.fs",
    "Fe": BASE / "material_spectra_20261205/datasets/potentials/Fe_mm.eam.fs",
    "Al2O3": Path("al2o3_md_shards/AlO.vashishta"),
    "Carbon": CARBON_POT,
}
CONFIG = {
    "Al": (
        "fcc",
        8,
        4.05,
        1600,
        0.001,
        26.9815385,
        [240, 360, 450, 520, 600, 700, 850],
    ),
    "Fe": ("bcc", 10, 2.866, 2800, 0.001, 55.845, [700, 850, 1000, 1100, 1250, 1450]),
    "Al2O3": (
        "bcc",
        10,
        2.78,
        3400,
        0.001,
        26.9815385,
        [1450, 1650, 1850, 2050, 2250, 2500],
    ),
    "Carbon": ("bcc", 10, 0.0, 6200, 0.0008, 12.011, [2200, 3000, 3800, 4700]),
}
REPS = 8
HOLD_PS = 100
COOL_PS = 20
MELT_PS = 30


def specs(material):
    return [
        (t, rho, r)
        for rho in ((2.25, 3.05) if material == "Carbon" else (0.0,))
        for t in CONFIG[material][-1]
        for r in range(REPS)
    ]


def run(mat, index, benchmark=False, plain=False, external_fe=False, *, campaign=None):
    lattice, cells, a, hot, dt, mass, _ = CONFIG[mat]
    temp, rho, rep = specs(mat)[index] if campaign is None else campaign["condition"]
    if external_fe and (mat != "Fe" or rep < 4):
        return
    hold_ps = 400 if external_fe else HOLD_PS
    seed = 261211000 + list(CONFIG).index(mat) * 10000 + index * 17
    if external_fe:
        seed += 1000000
    tag = f"{mat}-rho{rho:.2f}-T{temp}-p{rep:02d}"
    folder = (Path("datasets/thermal_ttt_400ps") if external_fe else ROOT) / mat
    if campaign is not None:
        seed, hold_ps, folder = campaign["seed"], campaign["hold_ps"], campaign["folder"]
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / (tag + ".npz")
    if not benchmark and target.exists():
        return
    if mat == "Carbon":
        a = (2 * mass / (rho * 0.602214076)) ** (1 / 3)
    nc = 2 if mat == "Al2O3" else 1
    interval = round(0.1 / dt)
    assert np.isclose(interval * dt, 0.1)
    l = lammps(cmdargs=["-screen", "none", "-log", "none"])
    l.commands_string(f"""units metal
atom_style atomic
boundary p p p
atom_modify map array sort 0 0
lattice {lattice} {a}
region cell block 0 {cells} 0 {cells} 0 {cells} units lattice
create_box {nc} cell
create_atoms 1 box
mass 1 {mass}""")
    n = l.get_natoms()
    if mat == "Al2O3":
        l.commands_string(f"set type 1 type/subset 2 {3 * n // 5} {seed + 7}\nmass 2 15.9994")
    style = (
        "vashishta"
        if mat == "Al2O3"
        else "lcbop"
        if mat == "Carbon"
        else ("eam/fs" if plain else "eam/fs/opt")
    )
    elements = "Al O" if mat == "Al2O3" else "C" if mat == "Carbon" else mat
    l.commands_string(f"""pair_style {style}
pair_coeff * * {POT[mat].resolve()} {elements}
neighbor 0.6 bin
neigh_modify delay 0 every 1 check yes
timestep {dt}
thermo_style custom step temp press pe density
thermo 10000""")
    if mat in ("Al2O3", "Carbon"):
        l.command("minimize 1e-4 1e-6 250 600")
    ensemble = "nvt" if mat == "Carbon" else "npt"
    barostat = "" if mat == "Carbon" else " iso 0 0 1.0"
    td = 0.08 if mat == "Carbon" else 0.15 if mat == "Al2O3" else 0.1

    def fix(t1, t2):
        l.command(f"fix bath all {ensemble} temp {t1} {t2} {td}{barostat}")

    l.command(f"velocity all create {hot} {seed} mom yes rot no dist gaussian")
    fix(hot, hot)
    l.command("reset_timestep 0")
    if benchmark:
        l.command("run 1500")
        start = time.perf_counter()
        l.command("run 4000")
        seconds = time.perf_counter() - start
        out = dict(
            material=mat,
            pair_style=style,
            atoms=n,
            steps_per_s=4000 / seconds,
            projected_md_s=(MELT_PS + COOL_PS + HOLD_PS) / dt * seconds / 4000,
        )
        if mat in ("Al", "Fe"):
            l.command("run 0")
            force = np.ctypeslib.as_array(l.gather_atoms("f", 1, 3)).copy()
            energy = l.get_thermo("pe")
            other = "eam/fs" if style.endswith("/opt") else "eam/fs/opt"
            l.commands_string(
                f"pair_style {other}\npair_coeff * * {POT[mat].resolve()} {elements}\nrun 0"
            )
            out["force_max_abs_eV_A"] = float(
                np.max(np.abs(force - np.ctypeslib.as_array(l.gather_atoms("f", 1, 3))))
            )
            out["energy_abs_eV_atom"] = abs(energy - l.get_thermo("pe")) / n
            assert out["force_max_abs_eV_A"] < 1e-8 and out["energy_abs_eV_atom"] < 1e-10
        Path(f"thermal_ttt/mdbench_{mat}_{style.replace('/', '_')}.json").write_text(
            json.dumps(out)
        )
        l.close()
        return
    start = time.perf_counter()
    l.command(f"run {round(15 / dt)}")
    l.commands_string(
        f"compute msd all msd com yes\nthermo_style custom step temp press pe density c_msd[4]\nrun {round((MELT_PS - 15) / dt)}"
    )
    msd = float(l.extract_compute("msd", 0, 1)[3])
    l.commands_string(
        "thermo_style custom step temp press pe density\nuncompute msd\nunfix bath\nreset_timestep 0"
    )
    fix(hot, temp)
    l.command("run 0")
    count = (COOL_PS + hold_ps) * 10 + 1
    q, v = (np.empty((count, n, 3), np.float16) for _ in range(2))
    boxes = np.empty((count, 3), np.float32)
    thermo = np.empty((count, 3), np.float32)
    types = np.ctypeslib.as_array(l.gather_atoms("type", 0, 1)).copy().astype(np.uint8)
    cooling = round(COOL_PS / dt)
    end = round((COOL_PS + hold_ps) / dt)
    for i in range(count):
        step = i * interval
        if i:
            if step == cooling + interval:
                l.command("unfix bath")
                fix(temp, temp)
                l.command("run 0")
            bounds = (0, cooling) if step <= cooling else (cooling, end)
            l.command(f"run {interval} start {bounds[0]} stop {bounds[1]} pre no post no")
        lo, hi = l.extract_box()[:2]
        box = np.subtract(hi, lo)
        boxes[i] = box
        q[i] = np.mod(np.ctypeslib.as_array(l.gather_atoms("x", 1, 3)).reshape(n, 3) - lo, box)
        v[i] = np.ctypeslib.as_array(l.gather_atoms("v", 1, 3)).reshape(n, 3)
        thermo[i] = [l.get_thermo(key) for key in ("temp", "press", "pe")]
        assert round(l.get_thermo("step")) == step
    meta = dict(
        material=mat,
        T=temp,
        rho=rho,
        rep=rep,
        split=campaign.get("split", "test")
        if campaign is not None
        else ("train" if rep < 4 else "test"),
        seed=seed,
        dt=dt,
        stride=interval,
        dt_ps=0.1,
        hold_start_ps=COOL_PS,
        hold_ps=hold_ps,
        independent_400ps_panel=external_fe,
        n=n,
        msd_15ps_A2=msd,
        potential=POT[mat].name,
        sha256=hashlib.sha256(POT[mat].read_bytes()).hexdigest(),
        duration_s=time.perf_counter() - start,
        ensemble=ensemble,
        lammps=l.version(),
    )
    l.close()
    assert np.isfinite(q).all() and np.isfinite(v).all() and (boxes > 0).all()
    with target.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(
            stream,
            positions_A=q,
            velocities_A_ps=v,
            box_A=boxes,
            md_step=np.arange(count) * interval,
            types=types,
            atom_id=np.arange(1, n + 1),
            thermo=thermo,
            metadata=json.dumps(meta),
        )
    target.with_suffix(".tmp").replace(target)
    print(tag, round(meta["duration_s"], 1), round(msd, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("material", choices=CONFIG)
    p.add_argument("index", type=int)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--plain", action="store_true")
    p.add_argument("--external-fe", action="store_true")
    a = p.parse_args()
    run(a.material, a.index, a.benchmark, a.plain, a.external_fe)
