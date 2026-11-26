"""Extensible execution backends (Local + Slurm) driven purely by config."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .paths import REPO


@dataclass
class Job:
    name: str
    cmd: list[str]
    cwd: Path = REPO
    env: dict[str, str] = field(default_factory=dict)
    log_path: Path | None = None
    gpus: int = 0
    cpus: int = 4
    mem: str = '32G'
    time: str = '12:00:00'
    partition: str = ''
    device: str | None = None
    extra_sbatch: list[str] = field(default_factory=list)


@dataclass
class JobHandle:
    name: str
    backend: str
    job_id: str
    log_path: Path | None = None
    process: subprocess.Popen | None = None


class Backend(ABC):
    @abstractmethod
    def submit(self, job: Job) -> JobHandle: ...

    @abstractmethod
    def wait(self, handles: list[JobHandle]) -> dict[str, int]: ...

    @abstractmethod
    def cancel(self, handle: JobHandle) -> None: ...


def _base_env(extra=None):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO) + (f":{env['PYTHONPATH']}" if env.get('PYTHONPATH') else '')
    env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    cuda_bin = Path(sys.executable).resolve().parent / 'bin'
    if cuda_bin.is_dir():
        env['PATH'] = f"{cuda_bin}:{env.get('PATH', '')}"
    if extra:
        env.update(extra)
    return env


class LocalBackend(Backend):
    """Run jobs locally as subprocesses (sync or detached)."""

    def __init__(self, *, detach=False):
        self.detach = bool(detach)

    def submit(self, job: Job) -> JobHandle:
        env = _base_env(job.env)
        if job.device is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(job.device)
        if job.log_path is not None:
            job.log_path.parent.mkdir(parents=True, exist_ok=True)
            stream = job.log_path.open('a')
        else:
            stream = None
        proc = subprocess.Popen(
            job.cmd,
            cwd=job.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT if stream else None,
            start_new_session=self.detach,
        )
        if stream is not None:
            stream.close()
        return JobHandle(name=job.name, backend='local', job_id=str(proc.pid), log_path=job.log_path, process=proc)

    def wait(self, handles: list[JobHandle]) -> dict[str, int]:
        return {h.name: h.process.wait() for h in handles if h.process is not None}

    def cancel(self, handle: JobHandle) -> None:
        if handle.process is not None and handle.process.poll() is None:
            handle.process.terminate()


class SlurmBackend(Backend):
    """Submit jobs to Slurm via `sbatch` with config-defined resources."""

    def __init__(self, *, job_prefix='pcm', script_dir=None, dry_run=False):
        self.job_prefix = job_prefix
        self.script_dir = Path(script_dir) if script_dir else REPO / 'output/slurm'
        self.dry_run = bool(dry_run)

    def _render_script(self, job: Job) -> Path:
        self.script_dir.mkdir(parents=True, exist_ok=True)
        log = job.log_path or (self.script_dir / f'{job.name}.%j.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            '#!/usr/bin/env bash',
            'set -euo pipefail',
            f'#SBATCH --job-name={self.job_prefix}-{job.name}',
            f'#SBATCH --output={log}',
            f'#SBATCH --cpus-per-task={job.cpus}',
            f'#SBATCH --mem={job.mem}',
            f'#SBATCH --time={job.time}',
        ]
        if job.gpus:
            lines.append(f'#SBATCH --gres=gpu:{job.gpus}')
        if job.partition:
            lines.append(f'#SBATCH --partition={job.partition}')
        for flag in job.extra_sbatch:
            lines.append(f'#SBATCH {flag}')
        lines.append(f'cd {shlex.quote(str(job.cwd))}')
        for k, v in _base_env(job.env).items():
            if k in ('PYTHONPATH', 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', *job.env.keys()):
                lines.append(f'export {k}={shlex.quote(str(v))}')
        lines.append('exec ' + ' '.join(shlex.quote(a) for a in job.cmd))
        script = self.script_dir / f'{job.name}.sbatch'
        script.write_text('\n'.join(lines) + '\n')
        return script

    def submit(self, job: Job) -> JobHandle:
        script = self._render_script(job)
        if self.dry_run:
            return JobHandle(name=job.name, backend='slurm', job_id=f'dry:{script}', log_path=job.log_path)
        out = subprocess.check_output(['sbatch', '--parsable', str(script)], text=True).strip()
        return JobHandle(name=job.name, backend='slurm', job_id=out.split(';')[0], log_path=job.log_path)

    def wait(self, handles: list[JobHandle]) -> dict[str, int]:
        return {h.name: 0 for h in handles}

    def cancel(self, handle: JobHandle) -> None:
        if not handle.job_id.startswith('dry:'):
            subprocess.run(['scancel', handle.job_id], check=False)


BACKENDS: dict[str, type[Backend]] = {
    'local': LocalBackend,
    'slurm': SlurmBackend,
}


def register_backend(name: str, cls: type[Backend]):
    BACKENDS[name] = cls


def get_backend(cfg: dict) -> Backend:
    rt = cfg.get('runtime', {})
    name = rt.get('backend', 'local')
    cls = BACKENDS[name]
    if name == 'local':
        return cls(detach=rt.get('detach', False))
    if name == 'slurm':
        return cls(
            job_prefix=rt.get('job_prefix', 'pcm'),
            script_dir=rt.get('script_dir'),
            dry_run=rt.get('dry_run', False),
        )
    return cls(**rt.get('backend_kwargs', {}))
