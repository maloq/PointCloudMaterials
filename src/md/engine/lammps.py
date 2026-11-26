"""Unified config-driven LAMMPS MD runner (NPT/NVT/NVE) and fixed-box relaxation."""
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from src.runtime.config import save_json
from src.runtime.paths import machine, resolve_path
from ..trajectory import Frame, Trajectory, wrap


def lammps_env(*, hide_gpus=False) -> dict[str, str]:
    env = os.environ.copy()
    if hide_gpus:
        for k in (
            'CUDA_VISIBLE_DEVICES', 'SLURM_GPUS', 'SLURM_GPUS_ON_NODE',
            'SLURM_GPUS_PER_NODE', 'SLURM_GPUS_PER_TASK', 'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS',
        ):
            env.pop(k, None)
    env.update(MPIR_CVAR_CH4_NETMOD='ofi', FI_PROVIDER='tcp', OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE')
    lib = str(Path(sys.prefix) / 'lib')
    env['LD_LIBRARY_PATH'] = f"{lib}:{env['LD_LIBRARY_PATH']}" if env.get('LD_LIBRARY_PATH') else lib
    return env


def write_lammps_data(frame: Frame, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    low = np.zeros(3) if frame.box_low is None else np.asarray(frame.box_low, dtype=np.float64)
    high = low + np.asarray(frame.box, dtype=np.float64)
    pos = wrap(frame.positions, frame.box) + low
    n = len(pos)
    ids = np.arange(1, n + 1, dtype=np.int64) if frame.atom_ids is None else frame.atom_ids
    types = np.ones(n, dtype=np.int32) if frame.atom_types is None else frame.atom_types
    n_types = int(np.max(types))
    with p.open('w') as f:
        f.write(f'PointCloudMaterials cell\n\n{n} atoms\n{n_types} atom types\n\n')
        for i, ax in enumerate('xyz'):
            f.write(f'{low[i]:.17g} {high[i]:.17g} {ax}lo {ax}hi\n')
        f.write('\nAtoms # atomic\n\n')
        np.savetxt(f, np.column_stack((ids, types, pos)), fmt=['%d', '%d', '%.17g', '%.17g', '%.17g'])
        if frame.velocities is not None:
            f.write('\nVelocities\n\n')
            np.savetxt(f, np.column_stack((ids, frame.velocities)), fmt=['%d', '%.17g', '%.17g', '%.17g'])
    return p


def _lammps_cmd(cfg):
    if 'lammps_command' in cfg:
        return list(cfg['lammps_command'])
    return [machine()['execution'].get('lammps', 'lmp')]


def render_md_script(cfg: dict, data_path: Path, dump_path: Path) -> str:
    """Build a LAMMPS input script for NPT, NVT, or NVE from a plain config dict."""
    ensemble = cfg.get('ensemble', 'npt').lower()
    dt_ps = float(cfg.get('dt_ps', 0.001))
    steps = int(cfg['steps'])
    dump_every = int(cfg.get('dump_every', 100))
    thermo_every = int(cfg.get('thermo_every', dump_every))
    temp = float(cfg.get('temperature_K', 1000.0))
    tdamp = float(cfg.get('tdamp_ps', 100.0 * dt_ps))
    press = float(cfg.get('pressure_bar', 0.0))
    pdamp = float(cfg.get('pdamp_ps', 1000.0 * dt_ps))
    pair_lines = '\n'.join(cfg['pair_commands'])
    mass_lines = '\n'.join(f'mass {i + 1} {m}' for i, m in enumerate(cfg['masses'])) if 'masses' in cfg else f"mass 1 {cfg['mass']}"

    if ensemble == 'npt':
        fix_line = f'fix integrate all npt temp {temp} {temp} {tdamp} iso {press} {press} {pdamp}'
    elif ensemble == 'nvt':
        fix_line = f'fix integrate all nvt temp {temp} {temp} {tdamp}'
    else:
        fix_line = 'fix integrate all nve'

    vel_init = ''
    if cfg.get('init_velocities', False):
        seed = int(cfg.get('seed', 12345))
        vel_init = f'velocity all create {temp} {seed} dist gaussian mom yes rot yes'

    cols = 'id type x y z vx vy vz' if cfg.get('save_velocities', True) else 'id type x y z'
    return '\n'.join([
        'units metal',
        'atom_style atomic',
        'boundary p p p',
        f'read_data {data_path.resolve()}',
        mass_lines,
        pair_lines,
        f"neighbor {cfg.get('neighbor_skin', 2.0)} bin",
        'neigh_modify delay 0 every 1 check yes',
        f'timestep {dt_ps}',
        vel_init,
        fix_line,
        f'thermo {thermo_every}',
        'thermo_style custom step temp pe ke etotal press vol lx ly lz',
        'thermo_modify flush yes',
        f'dump traj all custom {dump_every} {dump_path.resolve()} {cols}',
        'dump_modify traj sort id',
        f'run {steps}',
        'unfix integrate',
        'undump traj',
    ]) + '\n'


def run_md(frame: Frame, cfg: dict, workdir) -> dict:
    """Execute one configured LAMMPS MD trajectory and return summary + dump path."""
    wd = resolve_path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    data_path = write_lammps_data(frame, wd / 'input.data')
    dump_path = wd / 'trajectory.lammpstrj'
    script = render_md_script(cfg, data_path, dump_path)
    (wd / 'in.lammps').write_text(script)
    t0 = time.monotonic()
    cmd = [*_lammps_cmd(cfg), '-in', 'in.lammps', '-log', 'log.lammps']
    with (wd / 'stdout.log').open('w') as log:
        subprocess.run(
            cmd, cwd=wd, env=lammps_env(hide_gpus=cfg.get('hide_gpus', False)),
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            check=True, timeout=cfg.get('timeout_seconds'),
        )
    summary = dict(workdir=str(wd), dump=str(dump_path), seconds=time.monotonic() - t0, config=cfg)
    save_json(wd / 'md_summary.json', summary)
    return summary


def relax_frame(frame: Frame, cfg: dict, workdir) -> tuple[Frame, dict]:
    """Fixed-box full-cell energy minimization (CPU LAMMPS CG/FIRE or GPU FixedBoxFIRE)."""
    wd = resolve_path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    data_path = write_lammps_data(frame, wd / 'input.data')
    minimizer = cfg.get('minimizer', 'fire')
    ftol = float(cfg.get('force_tolerance', 1e-4))
    max_iter = int(cfg.get('max_iterations', 20000))
    max_eval = int(cfg.get('max_evaluations', 50000))
    dt_ps = float(cfg.get('timestep_ps', 0.002))
    dump_path = wd / 'relaxed.dump'
    pair_lines = '\n'.join(cfg.get('pair_commands', ()))
    min_block = (f'timestep {dt_ps}\n' if minimizer == 'fire' else '') + f'min_style {minimizer}\nmin_modify norm inf'

    script = f'''units metal
atom_style atomic
boundary p p p
read_data {data_path.resolve()}
mass 1 {cfg['mass']}
{pair_lines}
neighbor {cfg.get('neighbor_skin', 2.0)} bin
neigh_modify delay 0 every 1 check yes
thermo 100
thermo_style custom step pe fmax fnorm
{min_block}
minimize 0.0 {ftol} {max_iter} {max_eval}
variable final_force equal fmax
variable final_energy equal pe
print "RELAXED_FORCE ${{final_force}}"
print "RELAXED_ENERGY ${{final_energy}}"
reset_timestep {int(frame.timestep)}
write_dump all custom {dump_path.resolve()} id type x y z modify sort id format line "%d %d %.17g %.17g %.17g"
'''
    (wd / 'in.lammps').write_text(script)
    t0 = time.monotonic()

    if cfg.get('gpu_eam_potential'):
        from lammps import lammps
        from .eam import FixedBoxFIRE
        native = lammps(cmdargs=['-log', str(wd / 'log.lammps'), '-screen', 'none'])
        try:
            for line in script.splitlines():
                if line.startswith('pair_style') or line.startswith('pair_coeff'):
                    continue
                if line.startswith('neighbor '):
                    native.commands_string(
                        'pair_style zero 1.0\npair_coeff * *\n'
                        'fix gpu_eam all external pf/callback 1 1\n'
                        'fix_modify gpu_eam energy yes virial yes'
                    )
                    cb = FixedBoxFIRE(native, resolve_path(cfg['gpu_eam_potential']))
                    native.set_fix_external_callback('gpu_eam', cb)
                if line.strip():
                    native.command(line)
        finally:
            native.close()
    else:
        cmd = [*_lammps_cmd(cfg), '-in', 'in.lammps', '-log', 'log.lammps']
        with (wd / 'stdout.log').open('w') as log:
            subprocess.run(
                cmd, cwd=wd, env=lammps_env(hide_gpus=cfg.get('hide_gpus', False)),
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                check=True, timeout=cfg.get('timeout_seconds'),
            )

    lines = (wd / 'log.lammps').read_text().splitlines()
    fmax = float(next(ln.split()[1] for ln in reversed(lines) if ln.startswith('RELAXED_FORCE ')))
    energy = float(next(ln.split()[1] for ln in reversed(lines) if ln.startswith('RELAXED_ENERGY ')))
    relaxed = Trajectory(dump_path)[0]
    meta = dict(fmax_eV_per_A=fmax, energy_eV=energy, seconds=time.monotonic() - t0)
    save_json(wd / 'metadata.json', meta)
    return relaxed, meta
