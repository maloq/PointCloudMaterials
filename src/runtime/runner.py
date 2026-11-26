"""Config-driven experiment launcher over pluggable Backends."""
from pathlib import Path
import sys

from .backend import Job, get_backend
from .config import expand_grid, load_config, save_json
from .paths import resolve_path


def run_jobs(cfg: dict, jobs: list[Job], *, wait=True):
    backend = get_backend(cfg)
    handles = [backend.submit(job) for job in jobs]
    if wait:
        codes = backend.wait(handles)
        return handles, codes
    return handles, {}


def run_config(config_path, *, overrides=None, wait=True):
    """Expand any `grid` in config and launch each run via its configured module + backend."""
    cfg = load_config(config_path, overrides=overrides, resolve_tokens=True)
    rt = cfg.get('runtime', {})
    runs = expand_grid(cfg)
    out_root = resolve_path(cfg.get('output', 'output/run'))
    module = cfg['entry']  # e.g. 'src.research.ni.cli' or any python -m module
    base_args = list(cfg.get('entry_args', []))
    devices = list(rt.get('devices', []))

    jobs = []
    for idx, run_cfg in enumerate(runs):
        tag = run_cfg.get('run_tag', f'run-{idx}')
        run_dir = out_root / tag if len(runs) > 1 else out_root
        run_cfg['output'] = str(run_dir)
        cfg_file = run_dir / 'config.json'
        save_json(cfg_file, run_cfg)
        cmd = [sys.executable, '-u', '-m', module, *base_args, '--config', str(cfg_file)]
        jobs.append(Job(
            name=tag,
            cmd=cmd,
            log_path=run_dir / 'run.log',
            gpus=int(rt.get('gpus', 0)),
            cpus=int(rt.get('cpus', 4)),
            mem=str(rt.get('mem', '32G')),
            time=str(rt.get('time', f"{int(rt.get('hours', 12)):02d}:00:00")),
            partition=str(rt.get('partitions', rt.get('partition', ''))),
            device=str(devices[idx % len(devices)]) if devices else None,
            extra_sbatch=list(rt.get('extra_sbatch', [])),
        ))
    return run_jobs(cfg, jobs, wait=wait)
