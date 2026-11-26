"""Unified trajectory reader/writer for all saved MD formats and periodic neighborhoods."""
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree
import torch

from src.runtime.config import save_json
from src.runtime.paths import REPO, resolve_path

STORAGE_INDEX = REPO / 'configs/data/trajectory_storage.json'


def wrap(positions, box):
    return np.mod(np.asarray(positions, dtype=np.float64), np.asarray(box, dtype=np.float64))


def min_image(delta, box):
    b = np.asarray(box, dtype=np.float64)
    return delta - b * np.rint(delta / b)


@dataclass
class Frame:
    """One periodic orthorhombic MD snapshot."""

    positions: np.ndarray            # (N, 3) float64 wrapped into [0, box)
    box: np.ndarray                  # (3,) float64 lengths
    velocities: np.ndarray | None = None  # (N, 3) float64 A/ps
    timestep: int = 0
    atom_ids: np.ndarray | None = None    # (N,) int64
    atom_types: np.ndarray | None = None  # (N,) int32
    box_low: np.ndarray | None = None     # (3,) float64

    @property
    def n_atoms(self):
        return len(self.positions)

    def center_indices(self, centers, *, by_id=False):
        if by_id and self.atom_ids is not None:
            return np.searchsorted(self.atom_ids, np.asarray(centers))
        return np.asarray(centers, dtype=np.int64)

    def knn(self, centers, k, *, by_id=False, workers=1):
        """Return relative (Q[, V]) patches for `k` nearest periodic neighbors (including center)."""
        idx = self.center_indices(centers, by_id=by_id)
        _, nbr = cKDTree(self.positions, boxsize=self.box).query(self.positions[idx], k=int(k), workers=workers)
        rel_q = min_image(self.positions[nbr] - self.positions[idx, None], self.box)
        if self.velocities is None:
            return rel_q, nbr
        return np.concatenate((rel_q, self.velocities[nbr]), axis=-1), nbr

    def ball(self, centers, radius, *, by_id=False, exclude_center=True, workers=1):
        """Return lists of relative positions (and optional relative velocities) inside periodic ball."""
        idx = self.center_indices(centers, by_id=by_id)
        near = cKDTree(self.positions, boxsize=self.box).query_ball_point(
            self.positions[idx], r=float(radius), workers=workers,
        )
        pos_list, vel_list, idx_list = [], [], []
        for c, nbr in zip(idx, near):
            arr = np.asarray(nbr, dtype=np.int64)
            if exclude_center:
                arr = arr[arr != c]
            pos_list.append(min_image(self.positions[arr] - self.positions[c], self.box).astype(np.float32))
            if self.velocities is not None:
                vel_list.append((self.velocities[arr] - self.velocities[c]).astype(np.float32))
            idx_list.append(arr)
        return pos_list, (vel_list if self.velocities is not None else None), idx_list


@lru_cache(maxsize=1)
def _relocations():
    return json.loads(STORAGE_INDEX.read_text())['parts'] if STORAGE_INDEX.is_file() else {}


@lru_cache(maxsize=32)
def _load_binary_dir(path_str):
    root = resolve_path(path_str)
    manifest = json.loads((root / 'manifest.json').read_text())
    arrs = {}
    for name, spec in manifest['arrays'].items():
        arrs[name] = np.load(root / spec['file'], mmap_mode='r', allow_pickle=False)
    row_map = None
    if 'preservation' in manifest and 'original_raw_frames' in manifest['preservation']:
        row_map = {int(raw): row for row, raw in enumerate(manifest['preservation']['original_raw_frames'])}
    return manifest, arrs, row_map


def _resolve_part(part):
    sha = part.get('manifest_sha256')
    reloc = _relocations()
    if sha and sha in reloc:
        return reloc[sha]['path'], True
    return part['path'], False


def _index_lammpstrj(path: Path):
    offsets = []
    with path.open('rb') as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if line.startswith(b'ITEM: TIMESTEP'):
                offsets.append(pos)
    return offsets


def _read_lammpstrj_frame(path: Path, offset: int) -> Frame:
    with path.open('r') as f:
        f.seek(offset)
        f.readline()  # ITEM: TIMESTEP
        step = int(f.readline().strip())
        f.readline()  # ITEM: NUMBER OF ATOMS
        n = int(f.readline().strip())
        f.readline()  # ITEM: BOX BOUNDS ...
        bounds = np.array([list(map(float, f.readline().split()[:2])) for _ in range(3)])
        low, high = bounds[:, 0], bounds[:, 1]
        cols = f.readline().split()[2:]
        table = np.loadtxt(f, max_rows=n)
    if table.ndim == 1:
        table = table[None]
    col_i = {c: i for i, c in enumerate(cols)}
    order = np.argsort(table[:, col_i['id']]) if 'id' in col_i else np.arange(n)
    table = table[order]
    box = high - low
    if 'x' in col_i:
        pos = np.column_stack([table[:, col_i[k]] for k in ('x', 'y', 'z')]) - low
    elif 'xu' in col_i:
        pos = np.column_stack([table[:, col_i[k]] for k in ('xu', 'yu', 'zu')]) - low
    else:
        pos = np.column_stack([table[:, col_i[k]] for k in ('xs', 'ys', 'zs')]) * box
    vel = np.column_stack([table[:, col_i[k]] for k in ('vx', 'vy', 'vz')]) if 'vx' in col_i else None
    ids = table[:, col_i['id']].astype(np.int64) if 'id' in col_i else np.arange(1, n + 1, dtype=np.int64)
    types = table[:, col_i['type']].astype(np.int32) if 'type' in col_i else np.ones(n, dtype=np.int32)
    return Frame(positions=wrap(pos, box), box=box, velocities=vel, timestep=step, atom_ids=ids, atom_types=types, box_low=low)


def _natural_key(path: Path):
    return [float(tok) if tok.replace('.', '', 1).isdigit() else tok.lower() for tok in re.split(r'(\d+(?:\.\d+)?)', path.stem)]


class Trajectory:
    """Unified read-only interface over binary npy dirs, static snapshot dirs, multi-part sources, .npz, and .lammpstrj."""

    def __init__(self, source):
        self.source = source
        self._kind = None
        self._parts = []
        self._frame_index = []  # list of (part_idx, raw_row)
        self._npz = None
        self._npy_files: list[Path] = []
        self._dump_path = None
        self._dump_offsets = []

        if isinstance(source, dict) and 'parts' in source and 'frames' in source:
            self._kind = 'multipart'
            self._parts = [_resolve_part(p) for p in source['parts']]
            self._frame_index = [(int(pi), int(rf)) for pi, rf in source['frames']]
        else:
            p = resolve_path(source)
            if p.is_dir() and (p / 'manifest.json').is_file():
                self._kind = 'binary'
                self._parts = [(str(p), False)]
                _, arrs, _ = _load_binary_dir(str(p))
                self._frame_index = [(0, i) for i in range(len(arrs['positions']))]
            elif p.is_dir() and list(p.glob('*.npy')):
                self._kind = 'npy_dir'
                self._npy_files = sorted(p.glob('*.npy'), key=_natural_key)
            elif p.suffix == '.npy' and p.is_file():
                self._kind = 'npy_dir'
                self._npy_files = [p]
            elif p.suffix == '.npz':
                self._kind = 'npz'
                self._npz = np.load(p, allow_pickle=False)
            elif p.is_file():
                self._kind = 'lammpstrj'
                self._dump_path = p
                self._dump_offsets = _index_lammpstrj(p)
            else:
                # Try sibling binary directory if .lammpstrj was replaced by _binary_float{32,16}
                for suf in ('_binary_float32', '_binary_float16'):
                    cand = p.parent / f'{p.stem}{suf}'
                    if cand.is_dir() and (cand / 'manifest.json').is_file():
                        self._kind = 'binary'
                        self._parts = [(str(cand), False)]
                        _, arrs, _ = _load_binary_dir(str(cand))
                        self._frame_index = [(0, i) for i in range(len(arrs['positions']))]
                        break
                if self._kind is None:
                    raise FileNotFoundError(f'Trajectory not found: {source}')

    def __len__(self):
        if self._kind == 'npz':
            return len(self._npz['positions'])
        if self._kind == 'npy_dir':
            return len(self._npy_files)
        if self._kind == 'lammpstrj':
            return len(self._dump_offsets)
        return len(self._frame_index)

    @property
    def frame_names(self) -> list[str]:
        if self._kind == 'npy_dir':
            return [p.stem for p in self._npy_files]
        return [str(i) for i in range(len(self))]

    @property
    def atom_ids(self):
        if self._kind in ('binary', 'multipart'):
            path_str, _ = self._parts[0]
            return _load_binary_dir(path_str)[1]['atom_ids']
        if self._kind == 'npz':
            return self._npz['atom_ids'] if 'atom_ids' in self._npz else np.arange(1, self._npz['positions'].shape[1] + 1, dtype=np.int64)
        if self._kind == 'npy_dir':
            n = np.load(self._npy_files[0], mmap_mode='r').shape[0]
            return np.arange(1, n + 1, dtype=np.int64)
        return self[0].atom_ids

    @property
    def has_velocities(self):
        if self._kind in ('binary', 'multipart'):
            path_str, _ = self._parts[0]
            return 'velocities' in _load_binary_dir(path_str)[1]
        if self._kind == 'npz':
            return 'velocities' in self._npz
        if self._kind == 'npy_dir':
            return False
        return self[0].velocities is not None

    def frame(self, index: int) -> Frame:
        if index < 0:
            index += len(self)
        if self._kind in ('binary', 'multipart'):
            pi, raw_row = self._frame_index[index]
            path_str, relocated = self._parts[pi]
            _, arrs, row_map = _load_binary_dir(path_str)
            row = row_map[raw_row] if (relocated and row_map is not None) else raw_row
            low = arrs['box_low'][row].astype(np.float64)
            box = arrs['box_high'][row].astype(np.float64) - low
            pos = wrap(arrs['positions'][row], box)
            vel = arrs['velocities'][row].astype(np.float64) if 'velocities' in arrs else None
            return Frame(
                positions=pos, box=box, velocities=vel,
                timestep=int(arrs['timesteps'][row]),
                atom_ids=arrs['atom_ids'],
                atom_types=arrs['atom_types'],
                box_low=low,
            )
        if self._kind == 'npy_dir':
            raw = np.asarray(np.load(self._npy_files[index], allow_pickle=False), dtype=np.float64)
            low = raw.min(axis=0)
            box = (raw.max(axis=0) - low) + 1e-4
            pos = wrap(raw - low, box)
            n = len(pos)
            return Frame(
                positions=pos, box=box, velocities=None, timestep=index,
                atom_ids=np.arange(1, n + 1, dtype=np.int64),
                atom_types=np.ones(n, dtype=np.int32),
                box_low=low,
            )
        if self._kind == 'npz':
            low = self._npz['box_low'][index].astype(np.float64)
            box = self._npz['box_high'][index].astype(np.float64) - low
            vel = self._npz['velocities'][index].astype(np.float64) if 'velocities' in self._npz else None
            step = int(self._npz['timesteps'][index]) if 'timesteps' in self._npz else index
            return Frame(
                positions=wrap(self._npz['positions'][index], box), box=box, velocities=vel,
                timestep=step, atom_ids=self.atom_ids,
                atom_types=self._npz['atom_types'] if 'atom_types' in self._npz else None,
                box_low=low,
            )
        return _read_lammpstrj_frame(self._dump_path, self._dump_offsets[index])

    def __getitem__(self, item):
        if isinstance(item, slice):
            return [self.frame(i) for i in range(*item.indices(len(self)))]
        return self.frame(int(item))

    @staticmethod
    def release_cache():
        _load_binary_dir.cache_clear()


class TrajectoryWriter:
    """Write Frames into the canonical memory-mapped manifest.json + *.npy format."""

    def __init__(self, output_dir, *, dtype='float32'):
        self.output_dir = resolve_path(output_dir)
        self.dtype = np.dtype(dtype)
        self._frames: list[Frame] = []

    def append(self, frame: Frame):
        self._frames.append(frame)

    def finish(self, *, metadata=None) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        positions = np.stack([wrap(f.positions, f.box).astype(self.dtype) for f in self._frames])
        box_low = np.stack([(np.zeros(3) if f.box_low is None else f.box_low).astype(np.float32) for f in self._frames])
        box_high = np.stack([(bl + f.box).astype(np.float32) for bl, f in zip(box_low, self._frames)])
        timesteps = np.array([f.timestep for f in self._frames], dtype=np.int64)
        n = positions.shape[1]
        atom_ids = self._frames[0].atom_ids if self._frames[0].atom_ids is not None else np.arange(1, n + 1, dtype=np.int64)
        atom_types = self._frames[0].atom_types if self._frames[0].atom_types is not None else np.ones(n, dtype=np.int32)
        arrays = dict(
            positions=positions, box_low=box_low, box_high=box_high,
            timesteps=timesteps, atom_ids=atom_ids.astype(np.int64), atom_types=atom_types.astype(np.int32),
        )
        if all(f.velocities is not None for f in self._frames):
            arrays['velocities'] = np.stack([f.velocities.astype(self.dtype) for f in self._frames])
        specs = {}
        for name, arr in arrays.items():
            fname = f'{name}.npy'
            np.save(self.output_dir / fname, arr, allow_pickle=False)
            specs[name] = dict(file=fname, dtype=arr.dtype.name, shape=list(arr.shape))
        manifest = dict(
            format='pointcloudmaterials.temporal_lammps_trajectory',
            schema_version=1,
            state='complete',
            storage_dtype=self.dtype.name,
            velocity_units='angstrom_per_ps',
            atom_count=int(n),
            frame_count=len(self._frames),
            arrays=specs,
            metadata=metadata or {},
        )
        save_json(self.output_dir / 'manifest.json', manifest)
        return self.output_dir


@dataclass
class AtomicHistory:
    """Identity-preserving periodic observed atomic history tensor container for graph encoders."""

    positions: torch.Tensor
    velocities: torch.Tensor
    boxes: torch.Tensor
    offsets_ps: torch.Tensor
    atomic_numbers: torch.Tensor
    atom_ids: torch.Tensor
    edges: torch.Tensor
    cutoff_A: float
    context_radius_A: float
    spatial_layers: int

    def to(self, device):
        return replace(self, **{k: v.to(device) for k, v in vars(self).items() if isinstance(v, torch.Tensor)})

    def current(self):
        n = self.positions.shape[1]
        start = (len(self.offsets_ps) - 1) * n
        keep = self.edges[0] >= start
        return replace(
            self,
            positions=self.positions[-1:], velocities=self.velocities[-1:],
            boxes=self.boxes[-1:], offsets_ps=self.offsets_ps[-1:],
            edges=self.edges[:, keep] - start,
        )

    def repeated_anchor(self):
        now = self.current()
        t, n = self.positions.shape[:2]
        return replace(
            self,
            positions=now.positions.expand(t, -1, -1),
            velocities=now.velocities.expand(t, -1, -1),
            boxes=now.boxes.expand(t, -1),
            edges=torch.cat([now.edges + k * n for k in range(t)], dim=1),
        )
