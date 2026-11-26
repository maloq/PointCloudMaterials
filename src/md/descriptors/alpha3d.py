"""Fast native C++ CGAL/GUDHI 3D alpha-complex persistence with Python GUDHI fallback."""
import fcntl
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sysconfig

import numpy as np
import pybind11

from src.runtime.paths import machine, resolve_path, storage_path


@lru_cache(maxsize=1)
def _native_ext():
    settings = machine()['execution'].get('rich_alpha')
    if not settings:
        return None
    source = Path(__file__).with_suffix('.cpp')
    gudhi = resolve_path(settings['gudhi_source'])
    prefix = resolve_path(settings['dependencies'])
    compiler = settings.get('cxx', 'g++')
    flags = ['-O3', '-DNDEBUG', '-std=c++17', '-shared', '-fPIC', '-frounding-math', '-ffp-contract=off', '-fopenmp', '-march=native']
    key = hashlib.sha256(source.read_bytes() + str(gudhi).encode() + str(prefix).encode()).hexdigest()[:16]
    root = storage_path('cache') / 'compiled' / 'alpha3d' / key
    root.mkdir(parents=True, exist_ok=True)
    binary = root / ('pcm_alpha3d' + sysconfig.get_config_var('EXT_SUFFIX'))
    with (root / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            includes = [
                sysconfig.get_paths()['include'],
                pybind11.get_include(),
                str(prefix / 'include'),
                str(prefix / 'include/eigen3'),
                *[str(p) for p in sorted((gudhi / 'src').glob('*/include'))],
            ]
            cmd = [
                compiler, *flags, str(source), '-o', str(binary),
                *('-I' + p for p in includes),
                '-L' + str(prefix / 'lib'), '-Wl,-rpath,' + str(prefix / 'lib'), '-lgmp', '-lmpfr',
            ]
            subprocess.run(cmd, check=True)
    spec = importlib.util.spec_from_file_location('pcm_alpha3d', binary)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def alpha_persistence(clouds, *, indices=None, threads=1, backend='auto'):
    """Compute alpha-persistence descriptor packets for a batch of local clouds (B, N, 3)."""
    from .structure import persistence_packet

    pts = np.asarray(clouds, dtype=np.float64)
    single = pts.ndim == 2
    if single:
        pts = pts[None]

    ext = _native_ext() if backend in ('auto', 'native') else None
    if ext is not None:
        counts = np.full(len(pts), pts.shape[1], dtype=np.int32)
        out = ext.packets(pts, counts, int(threads), indices)
        return out[0] if single else out

    import gudhi
    results = []
    for cloud in pts:
        packets = []
        for n in (32, 80):
            sub = cloud[:n]
            tree = gudhi.AlphaComplex(points=sub, precision='safe').create_simplex_tree()
            tree.compute_persistence(homology_coeff_field=2, min_persistence=0.0)
            for dim in (0, 1, 2):
                packets.append(persistence_packet(tree.persistence_intervals_in_dimension(dim), dim, max(len(sub) - 1, 1)))
        vec = np.concatenate(packets)
        results.append(vec if indices is None else vec[indices])
    out = np.stack(results)
    return out[0] if single else out
