"""Unified full-cell Polyhedral Template Matching (CUDA float64 + OVITO CPU)."""
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _cuda_ext():
    env_bin = str(Path(sys.executable).parent)
    if env_bin not in os.environ.get('PATH', '').split(os.pathsep):
        os.environ['PATH'] = env_bin + os.pathsep + os.environ.get('PATH', '')
    root = Path(__file__).parent / 'gpu'
    files = [root / 'ptm_kernels.cu', *sorted((root / 'ptm').iterdir())]
    h = hashlib.sha256()
    for p in files:
        if p.is_file():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return load('pcm_ptm_' + h.hexdigest()[:12], [str(root / 'ptm_kernels.cu')],
                extra_cuda_cflags=['-O3', '--fmad=false'], verbose=False)


@lru_cache(maxsize=None)
def _init_cuda(device_index):
    err = torch.zeros(1, dtype=torch.int32, device=f'cuda:{device_index}')
    _cuda_ext().initialize(err)


def _ptm_ovito(points, box, cutoff):
    from ovito.data import DataCollection, Particles, SimulationCell
    from ovito.modifiers import PolyhedralTemplateMatchingModifier

    data = DataCollection()
    particles = Particles(count=len(points))
    particles.create_property('Position', data=points)
    data.objects.append(particles)
    cell = SimulationCell(pbc=(True, True, True))
    cell[...] = np.column_stack((np.diag(box), np.zeros(3)))
    data.objects.append(cell)
    data.apply(PolyhedralTemplateMatchingModifier(rmsd_cutoff=float(cutoff)))
    return np.asarray(data.particles['Structure Type']).astype(np.uint8)


@torch.no_grad()
def _ptm_cuda(points, box, cutoff, *, neighbor_radius=6.0, ordering='voronoi', device='cuda',
              device_output=False, joint_cutoff=None):
    pts = np.asarray(points, np.float64)
    b_np = np.asarray(box, np.float64)
    dims = np.floor(b_np / neighbor_radius).astype(int).tolist()
    x = torch.as_tensor(np.mod(pts, b_np), device=device)
    _init_cuda(x.device.index)
    native = _cuda_ext()
    b = torch.as_tensor(b_np, device=device)
    n = len(pts)
    i32 = dict(dtype=torch.int32, device=device)
    f64 = dict(dtype=torch.float64, device=device)
    error = torch.zeros(1, **i32)
    counts = torch.zeros(math.prod(dims), **i32)
    bins = torch.empty((math.prod(dims), 128), **i32)
    cells = torch.empty((n, 3), **i32)
    vectors = torch.empty((n, 18, 3), **f64)
    indices = torch.empty((n, 18), **i32)
    qx = qb = neighbors = degree = None
    if joint_cutoff is not None:
        qx = torch.as_tensor(np.asarray(pts - b_np / 2.0, np.float32), device=device)
        qb = torch.as_tensor(np.asarray(b_np, np.float32), device=device)
        neighbors = torch.empty((n, 64), **i32)
        degree = torch.empty(n, **i32)
    native.nearest(x, b, *dims, float(neighbor_radius), counts, bins, cells, vectors, indices, error,
                   qx, qb, float(joint_cutoff or 0.0), neighbors, degree)
    areas = None
    if ordering == 'voronoi':
        areas = torch.empty((n, 18), **f64)
        native.angles(vectors, areas, error)
    types = torch.empty(n, dtype=torch.uint8, device=device)
    rmsd = torch.empty(n, **f64)
    native.match(vectors, areas, float(cutoff), types, rmsd, error)
    result = types if device_output else types.cpu().numpy()
    if joint_cutoff is not None:
        return result, (qx, qb, neighbors, degree)
    return result


def ptm_labels(points, box, cutoff=0.1, *, backend='auto', neighbor_radius=6.0,
               ordering='voronoi', device='cuda', device_output=False, joint_cutoff=None):
    """Classify full periodic cell atoms (0=other, 1=FCC, 2=HCP, 3=BCC)."""
    env_bin = str(Path(sys.executable).parent)
    search_path = env_bin + os.pathsep + os.environ.get('PATH', '')
    has_ninja = shutil.which('ninja', path=search_path) is not None
    has_nvcc = (
        shutil.which('nvcc', path=search_path) is not None
        or (os.environ.get('CUDA_HOME') and Path(os.environ['CUDA_HOME'], 'bin/nvcc').is_file())
        or Path('/usr/local/cuda/bin/nvcc').is_file()
    )
    use_cuda = (backend == 'cuda') or (backend == 'auto' and torch.cuda.is_available() and has_ninja and has_nvcc)
    if use_cuda:
        return _ptm_cuda(
            points, box, cutoff, neighbor_radius=neighbor_radius, ordering=ordering,
            device=device, device_output=device_output, joint_cutoff=joint_cutoff,
        )
    return _ptm_ovito(points, box, cutoff)
