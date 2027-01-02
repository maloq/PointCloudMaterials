"""Batched periodic EAM/FS and EAM/alloy, in metal units (Å, ps, eV, K, bar).

Example with a 20 ps temperature ramp saved at 0.1 ps intervals::

    q, box = bulk_fcc(8, 4.05)
    v = thermal_velocities("Al", len(q), 1600., batches=8, seed=10)
    with FastEAMBatchedGPU("Al", len(q), batches=8, seed=11) as md:
        md.set_state(q, v, box)
        forces, pe, virial = md.eval_forces()
        for start in range(0, 20000, 100):
            md.step_block(100, mode=MODE_NPT_ISO, temp_start=1600, temp_end=900,
                          ramp_offset=start, total_ramp_steps=20000)
            frame = md.get_state()

The log-volume Euler scheme follows Bernetti & Bussi (2020), Eqs. 5 and 9b.
Velocity Verlet has finite step error. CSVR and stochastic cell rescaling do
not reproduce the trajectories of Nosé-Hoover fix npt.
"""

from __future__ import annotations

import ctypes as ct
import functools
import hashlib
import math
import operator
import os
from pathlib import Path
import site
import subprocess
import sys
import tempfile
import weakref

import numpy as np

from .tables import EAMAlloyTable, read_eam_alloy, read_eam_fs

MODE_NVE, MODE_NVT, MODE_NPT_ISO, MODE_NPZAT = range(4)
ACCEL_CONV = 9648.533215665327
KB_EV = 8.617333262145179e-5
EV_A3_TO_BAR = 1602176.634
_HERE = Path(__file__).resolve().parent
_POTENTIALS = _HERE / "potentials"
POTENTIALS = {
    "AlNi": (
        _POTENTIALS / "Mishin-Ni-Al-2009.eam.alloy",
        "e0c4b32cbf05f8044540fb5ebe220171aa4f2915d98040e6cbce1a1f8e2f582b",
    ),
    "Al": (
        _POTENTIALS / "Al1.eam.fs",
        "768a9ad9b0cda57f36523b5d247942130101b26b0cbbd9d30c7bd7e1decc7ae3",
    ),
    "Ni": (
        _POTENTIALS / "Ni1_Mendelev_2012.eam.fs",
        "acc8bd87f61dd67ecd8f72a6f181d6aafe52ca45b29fe6c15cec7c39c0bf76df",
    ),
    "Fe": (
        _POTENTIALS / "Fe_mm.eam.fs",
        "d7b15f435a3f5192e8ed264d0dcbc052f1d5641ba5db610eab88199d77d20f7c",
    ),
    "Mg": (
        _POTENTIALS / "Mg1.eam.fs",
        "0ceed5387f16d0cb7f4a2088fc4665e27708dc28e3e5b3a6c2e01ac0528faba2",
    ),
}
_ERRORS = {
    1: "bin overflow (256 atoms)",
    2: "Verlet list overflow (320 neighbors)",
    3: "invalid box or side shorter than 2*(cutoff + skin)",
    4: "non-finite position or velocity",
    5: "overlap or invalid pair distance in float32",
    6: "electron density outside embedding table",
    7: "non-finite force, energy or virial",
    8: "invalid thermodynamics or zero kinetic energy in CSVR",
}


def potential(material):
    path, expected = POTENTIALS[material]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{path} SHA256 {digest}, expected {expected}")
    return read_eam_alloy(path) if path.suffix == ".alloy" else read_eam_fs(path)


def _atom_types(types, batches, atoms, species):
    if types is None:
        if species > 1:
            raise ValueError("Alloy requires zero-based atom types in potential order")
        return None
    a = np.asarray(types)
    if (a.shape not in ((atoms,), (batches, atoms)) or a.dtype.kind not in "iu"
            or a.min() < 0 or a.max() >= species):
        raise ValueError(f"Expected integer types [N] or [B,N] in 0..{species-1}")
    if species == 1:
        return None
    return np.ascontiguousarray(np.broadcast_to(a, (batches, atoms)), dtype=np.uint8)


class _Schedule(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("dt", "start", "end", "tau_t", "pressure", "tau_p", "beta")]
    _fields_ += [("offset", ct.c_longlong), ("duration", ct.c_longlong),
                 ("mode", ct.c_int), ("guided", ct.c_int)]


def _find_cuda_nvrtc():
    """Auto-discover CUDA headers and libnvrtc across PyTorch venvs (cu12/cu13) and /usr/local/cuda."""
    site_dirs = [Path(p) for p in site.getsitepackages()]
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for base in (Path(sys.prefix) / "lib" / ver / "site-packages", *site_dirs):
        cu13 = base / "nvidia/cu13"
        if (cu13 / "include/nvrtc.h").is_file() and (cu13 / "lib/libnvrtc.so.13").is_file():
            builtins = sorted(p for p in (cu13 / "lib").glob("libnvrtc-builtins.so.13*") if ".alt." not in p.name)
            return [cu13 / "include"], cu13 / "lib", "libnvrtc.so.13", builtins[-1] if builtins else None
        nvrtc = base / "nvidia/cuda_nvrtc"
        rt = base / "nvidia/cuda_runtime"
        if (nvrtc / "include/nvrtc.h").is_file() and (rt / "include/cuda.h").is_file():
            libs = sorted(p for p in (nvrtc / "lib").glob("libnvrtc.so.*") if ".alt." not in p.name)
            if libs:
                builtins = sorted(p for p in (nvrtc / "lib").glob("libnvrtc-builtins.so.*") if ".alt." not in p.name)
                return [rt / "include", nvrtc / "include"], nvrtc / "lib", libs[0].name, builtins[-1] if builtins else None
    for root in (Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")), Path("/usr/local/cuda")):
        inc, lib = root / "include", root / "lib64"
        if (inc / "cuda.h").is_file() and (inc / "nvrtc.h").is_file() and lib.is_dir():
            libs = sorted(p for p in lib.glob("libnvrtc.so.*") if ".alt." not in p.name)
            soname = libs[0].name if libs else "libnvrtc.so"
            builtins = sorted(p for p in lib.glob("libnvrtc-builtins.so.*") if ".alt." not in p.name)
            return [inc], lib, soname, builtins[-1] if builtins else None
    raise FileNotFoundError("Could not locate CUDA/NVRTC headers and libnvrtc.so")


@functools.lru_cache(maxsize=1)
def _library():
    includes, lib, nvrtc_soname, builtins = _find_cuda_nvrtc()
    cpp = _HERE / "fast_eam_gpu.cpp"
    source = cpp.with_suffix(".cu").read_bytes()
    flags = [
        "g++",
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        *(f"-I{inc}" for inc in includes),
        str(cpp),
        f"-L{lib}",
        f"-Wl,-rpath,{lib}",
        "-lcuda",
        f"-l:{nvrtc_soname}",
    ]
    key = hashlib.sha256(cpp.read_bytes() + source + repr(flags).encode()).hexdigest()
    cache = Path(tempfile.gettempdir()) / f"pcm-eam-{os.getuid()}"
    cache.mkdir(mode=0o700, exist_ok=True)
    if cache.is_symlink() or cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
        raise PermissionError(f"Expected a private cache directory at {cache}")
    folder = cache / key
    folder.mkdir(exist_ok=True)
    so = folder / "fast_eam_gpu.so"
    if not so.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            output = Path(tmp) / so.name
            subprocess.run([*flags, "-o", str(output)], check=True)
            output.replace(so)
    # NVRTC dlopens its builtins by soname, outside the bridge's RUNPATH.
    if builtins is not None:
        ct.CDLL(str(builtins))
    api = ct.CDLL(str(so))
    ptr, integer, real = ct.c_void_p, ct.c_int, ct.c_double
    api.eam_gpu_create.argtypes = (
        [ct.POINTER(ptr), ct.c_char_p]
        + [integer] * 6
        + [ct.c_ulonglong, ptr]
        + [real] * 4
        + [integer] * 2
        + [ptr] * 3
    )
    api.eam_gpu_set_state.argtypes = [ptr] * 5
    api.eam_gpu_restart_seed.argtypes = [ptr, ct.c_ulonglong]
    api.eam_gpu_restart_seed.restype = None
    api.eam_gpu_elapsed_steps.argtypes = [ptr]
    api.eam_gpu_elapsed_steps.restype = ct.c_longlong
    api.eam_gpu_step_block.argtypes = [ptr, integer, ct.POINTER(_Schedule)]
    api.eam_gpu_step_guided.argtypes = [ptr, integer, ct.POINTER(_Schedule), ptr]
    api.eam_gpu_eval_forces.argtypes = [ptr] * 6
    api.eam_gpu_get_state.argtypes = [ptr] * 9
    api.eam_gpu_destroy.argtypes = [ptr]
    api.eam_gpu_destroy.restype = None
    api.eam_gpu_last_error.argtypes = []
    api.eam_gpu_last_error.restype = ct.c_char_p
    return api, source


def _pointers(arrays):
    return [a.ctypes.data for a in arrays]


class FastEAMBatchedGPU:
    """One material, atom count and schedule per batch. One caller per instance.

    State arrays have shapes [B,N,3] and [B,3]. Single configurations can be
    broadcast on input. A successful set_state resets the RNG, clock and Verlet
    counters and evaluates initial forces. COM removal is done once per replica
    at initialization (3N-3 degrees of freedom, otherwise 3N). Rebuild counts
    include the initial list. Device errors invalidate the batch until reset.
    """

    def __init__(
        self, material, atoms, batches=1, *, seed=0, device=0, skin=0.6, remove_com=True, lanes=None
    ):
        self.material = material
        self.atoms, self.batches = n, b = operator.index(atoms), operator.index(batches)
        if not (2 <= n and 1 <= b <= 65535 and n * b <= 60_000_000):
            raise ValueError("invalid batch or atom count")
        if not 0 <= operator.index(seed) < 2**64 or not math.isfinite(skin) or skin <= 0:
            raise ValueError("expected uint64 seed and finite positive skin")
        self.seed = operator.index(seed)
        if lanes is None:
            # At 2048 atoms retain 512 CTAs. Save shuffles as the batch grows.
            lanes = 32 if n * b < 4096 else 16 if n * b < 16384 else 8 if n * b < 32768 else 4
        if lanes not in (4, 8, 16, 32):
            raise ValueError("lanes must be 4, 8, 16 or 32")
        self.lanes = lanes
        self.dof = 3 * n - 3 * bool(remove_com)
        self.data = t = potential(material)
        masses = np.asarray(t.masses if isinstance(t, EAMAlloyTable) else [t.mass], dtype=np.float64)
        self.n_species = len(masses)
        self.skin = skin
        self._api, source = _library()
        self._handle = ct.c_void_p()
        tables = [np.ascontiguousarray(a, dtype=np.float32) for a in (t.density, t.embedding, t.pair_r)]
        self._check(
            self._api.eam_gpu_create(
                ct.byref(self._handle),
                source,
                device,
                b,
                n,
                lanes,
                bool(remove_com),
                self.n_species,
                seed,
                masses.ctypes.data,
                t.cutoff,
                skin,
                t.dr,
                t.drho,
                t.density.shape[-2],
                t.embedding.shape[-2],
                *_pointers(tables),
            )
        )
        self._release = weakref.finalize(self, self._api.eam_gpu_destroy, self._handle)

    def _check(self, code):
        if code < 0:
            raise RuntimeError(self._api.eam_gpu_last_error().decode())
        if code:
            raise RuntimeError(f"{self.material} EAM device error {code} ({_ERRORS[code]})")

    @property
    def _engine(self):
        if not self._release.alive:
            raise RuntimeError("engine has been closed")
        return self._handle

    def close(self):
        self._release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def elapsed_steps(self):
        """Successful integration steps since the last set_state."""
        return self._api.eam_gpu_elapsed_steps(self._engine)

    def set_state(self, q, v, box, types=None, *, seed=None):
        """Restart replicas. By default reset RNGs to the original constructor seed."""
        restart = self.seed if seed is None else operator.index(seed)
        if not 0 <= restart < 2**64:
            raise ValueError("expected uint64 restart seed")
        ids = _atom_types(types, self.batches, self.atoms, self.n_species)
        shape = (self.batches, self.atoms, 3)
        arrays = [
            np.ascontiguousarray(np.broadcast_to(a, dims), dtype=np.float64)
            for a, dims in ((q, shape), (v, shape), (box, (self.batches, 3)))
        ]
        self._api.eam_gpu_restart_seed(self._engine, restart)
        self._check(self._api.eam_gpu_set_state(self._engine, *_pointers(arrays),
                                                None if ids is None else ids.ctypes.data))

    def eval_forces(self, *, per_atom=False):
        """Return F[B,N,3], PE[B], W[B,3], optionally also E[B,N], W[B,N,3]."""
        b, n = self.batches, self.atoms
        result = [np.empty((b, n, 3)), np.empty(b), np.empty((b, 3))]
        if per_atom:
            result.extend([np.empty((b, n)), np.empty((b, n, 3))])
        args = _pointers(result) + ([] if per_atom else [None, None])
        self._check(self._api.eam_gpu_eval_forces(self._engine, *args))
        return tuple(result)

    @staticmethod
    def _schedule(
        n_steps,
        *,
        mode=MODE_NVE,
        dt=0.001,
        temp_start=300.0,
        temp_end=None,
        tau_t=0.1,
        p_target=0.0,
        tau_p=1.0,
        compressibility=1.0e-6,
        ramp_offset=0,
        total_ramp_steps=None,
    ):
        steps = operator.index(n_steps)
        duration = steps if total_ramp_steps is None else operator.index(total_ramp_steps)
        offset = operator.index(ramp_offset)
        if not (0 < steps < 2**31 and 0 <= offset < 2**63 - steps and 0 < duration < 2**63):
            raise ValueError("invalid block length, offset or ramp duration")
        if mode not in (MODE_NVE, MODE_NVT, MODE_NPT_ISO, MODE_NPZAT):
            raise ValueError(f"unknown ensemble {mode}")
        values = (
            dt,
            temp_start,
            temp_start if temp_end is None else temp_end,
            tau_t,
            p_target,
            tau_p,
            compressibility,
        )
        if not all(map(math.isfinite, values)):
            raise ValueError("schedule parameters must be finite")
        return steps, _Schedule(*values, offset, duration, mode, 0)

    def step_block(self, n_steps, **controls):
        """Advance synchronously at the block boundary. Times in ps, beta in bar^-1.

        Step i=1..n_steps uses min(1,(ramp_offset+i)/total_ramp_steps).
        By default each call spans a full ramp. A missing end holds T constant.
        The compressibility is a tunable coupling parameter, shared by replicas.
        """
        steps, schedule = self._schedule(n_steps, **controls)
        self._check(self._api.eam_gpu_step_block(self._engine, steps, ct.byref(schedule)))

    def step_guided(self, n_steps, guide_force, **controls):
        """Apply a constant external force at both half kicks, with step_block controls.

        Forces in eV/Å broadcast to [B,N,3]. EAM forces, energies and virials
        exclude this bias. Each new block independently selects its guide.
        """
        steps, schedule = self._schedule(n_steps, **controls)
        force = np.ascontiguousarray(
            np.broadcast_to(guide_force, (self.batches, self.atoms, 3)), dtype=np.float64
        )
        if not np.isfinite(force).all():
            raise ValueError("guide_force must be finite")
        schedule.guided = 1
        self._check(self._api.eam_gpu_step_guided(
            self._engine, steps, ct.byref(schedule), force.ctypes.data
        ))

    def get_state(self):
        """Return independent NumPy arrays. Errors raise instead of returning a bad frame."""
        b, n = self.batches, self.atoms
        state = dict(
            q=np.empty((b, n, 3)),
            v=np.empty((b, n, 3)),
            box=np.empty((b, 3)),
            pe=np.empty(b),
            ke=np.empty(b),
            temp=np.empty(b),
            press_xyz=np.empty((b, 3)),
            rebuilds=np.empty(b, dtype=np.int64),
        )
        self._check(self._api.eam_gpu_get_state(self._engine, *_pointers(state.values())))
        return state


def _bulk(cells, a, basis):
    dims = np.broadcast_to(cells, (3,))
    if dims.dtype.kind not in "iu" or np.any(dims <= 0) or not (math.isfinite(a) and a > 0):
        raise ValueError("positive integer cell counts and positive lattice constant required")
    grid = np.indices(dims).reshape(3, -1).T
    return ((grid[:, None, :] + basis) * a).reshape(-1, 3), dims.astype(float) * a


def bulk_fcc(cells, a):
    """Return q[N,3], box[3] for cubic or (nx,ny,nz) conventional FCC cells."""
    return _bulk(cells, a, np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]))


def bulk_bcc(cells, a):
    """Return q[N,3], box[3] for cubic or (nx,ny,nz) conventional BCC cells."""
    return _bulk(cells, a, np.array([[0, 0, 0], [0.5, 0.5, 0.5]]))


def thermal_velocities(material, atoms, temperature, *, batches=1, seed, types=None):
    """Independent Maxwell draws in Å/ps conditioned on zero total momentum."""
    table = potential(material)
    masses = table.masses if isinstance(table, EAMAlloyTable) else (table.mass,)
    ids = _atom_types(types, batches, atoms, len(masses))
    if ids is not None:
        m = np.asarray(masses)[ids, None]
        sigma = math.sqrt(KB_EV * temperature * ACCEL_CONV) / np.sqrt(m)
        v = np.random.default_rng(seed).normal(0.0, sigma, (batches, atoms, 3))
        return v - (m*v).sum(axis=1, keepdims=True) / m.sum(axis=1, keepdims=True)
    sigma = math.sqrt(KB_EV * temperature * ACCEL_CONV / masses[0])
    v = np.random.default_rng(seed).normal(0.0, sigma, (batches, atoms, 3))
    return v - v.mean(axis=1, keepdims=True)


def _combine(crystal, liquid, box, inside, min_distance):
    from scipy.spatial import cKDTree

    solid = np.mod(crystal, box)
    fluid = np.mod(liquid, box)
    solid = solid[inside(solid - box / 2)]
    fluid = fluid[~inside(fluid - box / 2)]
    if not len(solid) or not min_distance > 0:
        raise ValueError("empty crystal or invalid exclusion distance")
    distance, _ = cKDTree(solid, boxsize=box).query(fluid, distance_upper_bound=min_distance)
    fluid = fluid[distance >= min_distance]
    if not len(fluid):
        raise ValueError("empty liquid after interface pruning")
    return np.concatenate((solid, fluid)), box.copy(), np.arange(len(solid) + len(fluid)) < len(solid)


def planar_slab(crystal, liquid, box, thickness, *, min_distance):
    """Center a (001) crystal slab in supplied liquid. Both inputs fill the same box.

    Return q, box, solid mask. Prune cross-interface overlaps from the liquid.
    Equilibrate before sampling. The resulting atom count depends on the snapshot.
    """
    box = np.asarray(box, dtype=float)
    if not 0 < thickness < box[2]:
        raise ValueError("slab thickness must lie between 0 and Lz")
    return _combine(
        crystal, liquid, box, lambda d: (d[:, 2] >= -thickness / 2) & (d[:, 2] < thickness / 2), min_distance
    )


def spherical_seed(crystal, liquid, box, radius, *, min_distance):
    """Embed a centered sphere in supplied liquid, with the planar_slab return contract."""
    box = np.asarray(box, dtype=float)
    if not 0 < radius < 0.5 * box.min():
        raise ValueError("seed diameter must be smaller than the shortest box side")
    return _combine(crystal, liquid, box, lambda d: (d * d).sum(axis=1) < radius**2, min_distance)
