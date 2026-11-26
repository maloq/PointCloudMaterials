"""Config loading, merging, grid expansion, and atomic I/O."""
from copy import deepcopy
import csv
import itertools
import json
from pathlib import Path

import torch
import yaml

from .paths import resolve_config, resolve_path


def deep_merge(base, override):
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(path, *, defaults=None, overrides=None, resolve_tokens=False):
    p = resolve_path(path)
    raw = yaml.safe_load(p.read_text()) if p.suffix in ('.yaml', '.yml') else json.loads(p.read_text())
    cfg = deep_merge(defaults, raw) if defaults else deepcopy(raw)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return resolve_config(cfg) if resolve_tokens else cfg


def expand_grid(cfg):
    """Expand `grid: {dot.key: [v1, v2]}` into concrete configs; returns [cfg] if no grid."""
    grid = cfg.get('grid')
    if not grid:
        return [deepcopy(cfg)]
    keys = list(grid)
    runs = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        item = deepcopy(cfg)
        item.pop('grid', None)
        tag_parts = []
        for k, val in zip(keys, combo):
            parts = k.split('.')
            node = item
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = val
            tag_parts.append(f'{parts[-1]}={val}')
        item['run_tag'] = '__'.join(tag_parts)
        runs.append(item)
    return runs


def save_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str) + '\n')
    tmp.replace(p)


def save_torch(path, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(p)


def save_csv(path, rows, *, columns=None):
    rows = list(rows)
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = list(columns) if columns is not None else list(dict.fromkeys(k for r in rows for k in r))
    tmp = p.with_suffix(p.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, '') for k in cols})
    tmp.replace(p)
