"""Minimal, extensible, config-driven runtime for paths, configs, backends, and tracking."""
from .backend import BACKENDS, Backend, Job, JobHandle, LocalBackend, SlurmBackend, get_backend, register_backend
from .config import deep_merge, expand_grid, load_config, save_csv, save_json, save_torch
from .paths import REPO, dataset_path, machine, resolve_config, resolve_path, storage_path
from .runner import run_config, run_jobs
from .tracking import TRACKERS, CompositeTracker, JsonlTracker, NullTracker, Tracker, WandbTracker, make_tracker, register_tracker

__all__ = [
    'BACKENDS', 'Backend', 'CompositeTracker', 'Job', 'JobHandle', 'JsonlTracker',
    'LocalBackend', 'NullTracker', 'REPO', 'SlurmBackend', 'TRACKERS', 'Tracker',
    'WandbTracker', 'dataset_path', 'deep_merge', 'expand_grid', 'get_backend',
    'load_config', 'machine', 'make_tracker', 'register_backend', 'register_tracker',
    'resolve_config', 'resolve_path', 'run_config', 'run_jobs', 'save_csv',
    'save_json', 'save_torch', 'storage_path',
]
