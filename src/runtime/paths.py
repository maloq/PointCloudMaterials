"""Machine-independent storage and dataset path resolution."""
import json
import os
from pathlib import Path
import re

import yaml

REPO = Path(os.environ.get('PCM_PROJECT_ROOT', Path(__file__).resolve().parents[2])).absolute()
_TOKENS = re.compile(r'\$\{(storage|dataset):([^{}]+)\}')
_ROOT_DEFAULTS = {
    'repo': '.',
    'datasets': 'datasets',
    'simulations': 'data/simulations',
    'cache': 'data/cache',
    'archive': 'data/archive',
    'training_storage': 'data/archive/experiments',
    'analysis': 'output/analysis',
    'output': 'output',
    'scratch': 'tmp',
    'simulation_runs': 'tmp/simulations',
    'retained': 'data/retained',
}


def machine():
    """Load machine.local.yaml (or PCM_MACHINE_CONFIG) over portable defaults."""
    selected = os.environ.get('PCM_MACHINE_CONFIG')
    path = Path(selected).expanduser() if selected else REPO / 'machine.local.yaml'
    settings = yaml.safe_load(path.read_text()) if path.is_file() else {}
    roots = dict(_ROOT_DEFAULTS, **settings.get('roots', {}))
    roots['repo'] = str(REPO)
    expanded = {}
    for key, val in roots.items():
        p = Path(os.path.expandvars(str(val))).expanduser()
        expanded[key] = str(p if p.is_absolute() else REPO / p)
    return dict(
        roots=expanded,
        execution={'backend': 'local', 'device': 'cpu', 'lammps': 'lmp', **settings.get('execution', {})},
        catalog=settings.get('catalog', 'configs/datasets.json'),
    )


def storage_path(name):
    return Path(machine()['roots'][name])


def _catalog_entries(settings):
    cat = Path(settings['catalog'])
    cat = cat if cat.is_absolute() else REPO / cat
    return json.loads(cat.read_text())['datasets'] if cat.is_file() else {}


def dataset_path(identifier):
    settings = machine()
    entry = _catalog_entries(settings)[identifier]
    return Path(settings['roots'][entry['root']]) / entry['path']


def _resolve_text(text, settings, entries):
    def _sub(match):
        kind, key = match.groups()
        if kind == 'storage':
            return settings['roots'][key]
        entry = entries[key]
        return str(Path(settings['roots'][entry['root']]) / entry['path'])

    return _TOKENS.sub(_sub, text)


def resolve_path(value):
    settings = machine()
    text = _resolve_text(str(value), settings, _catalog_entries(settings))
    p = Path(text).expanduser()
    return p if p.is_absolute() else REPO / p


def resolve_config(obj):
    settings = machine()
    entries = _catalog_entries(settings)

    def _walk(v):
        if isinstance(v, dict):
            return {k: _walk(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_walk(val) for val in v]
        if isinstance(v, str):
            return _resolve_text(v, settings, entries)
        return v

    return _walk(obj)
