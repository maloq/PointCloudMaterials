"""Batched carbon MD in metal units (angstroms, ps, eV, K, bar).

Both parameter sets have lambda3 = 0. The virial W is a symmetric 3x3
tensor in eV, with pressure (2 K_aa + W_aa) / V along each axis.
The reference needs only NumPy. GPU runs need a CUDA driver, NVRTC,
CUDA development headers and a C++17 compiler.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import functools
import hashlib
import math
import operator
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import tempfile
import weakref

import numpy as np


MODE_NVE, MODE_NVT, MODE_NPT_ISO, MODE_NPZAT = range(4)
ACCEL_CONV = 9648.533215665327
KB_EV = 8.617333262145179e-5
EV_A3_TO_BAR = 1602176.634
MASS = 12.011


@dataclass(frozen=True)
class Parameters:
    A: float
    B: float
    lambda1: float
    lambda2: float
    beta: float
    n: float
    gamma: float
    c: float
    d: float
    h: float
    R: float
    D: float
    m: int
    lambda3: float = 0.
    mass: float = MASS

    @property
    def cutoff(self):
        return self.R + self.D


def _erhart():
    D0, r0, S, beta_ea = 6., 1.4276, 2.167, 2.0099
    l1 = beta_ea * math.sqrt(2*S)
    l2 = beta_ea * math.sqrt(2/S)
    return Parameters(D0/(S-1)*math.exp(l1*r0), S*D0/(S-1)*math.exp(l2*r0),
                      l1, l2, 1., 1., .11233, 181.91, 6.28433, -.5556, 2., .15, 1)


_VARIANTS = {
    "tersoff1989": Parameters(1393.6, 346.74, 3.4879, 2.2119, 1.5724e-7, .72751,
                              1., 38049., 4.3484, -.57058, 1.95, .15, 3),
    "erhart2005": _erhart(),
}


def potential(variant="tersoff1989"):
    if variant not in _VARIANTS:
        raise ValueError(f"unknown carbon potential {variant!r}, expected one of {tuple(_VARIANTS)}")
    return _VARIANTS[variant]


def _crystal(dims, lengths, basis):
    grid = np.indices(dims).reshape(3, -1).T
    return ((grid[:, None, :] + basis)*lengths).reshape(-1, 3), dims*lengths


def bulk_diamond(nc, a=3.567):
    """Return q[N,3], box[3] for nc or (nx,ny,nz) conventional cells."""
    dims = np.broadcast_to(nc, (3,))
    if dims.dtype.kind not in "iu" or np.any(dims <= 0) or not (math.isfinite(a) and a > 0):
        raise ValueError("expected positive integer counts and positive lattice constant")
    fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    return _crystal(dims, float(a), np.vstack((fcc, fcc+.25)))


def init_bulk_carbon(atoms, a=3.567):
    """Choose the least elongated exact conventional or [110] tetragonal tiling.

    The latter has four atoms per cell. For 2048 and 8192 atoms this
    reduces the longest/shortest side ratio from 2 to sqrt(2).
    """
    atoms = operator.index(atoms)
    if atoms <= 0 or atoms % 4 or not (math.isfinite(a) and a > 0):
        raise ValueError("expected a positive multiple of four atoms and positive lattice constant")
    candidates = []
    for count, width in ((8, 1.), (4, math.sqrt(.5))):
        if atoms % count:
            continue
        cells = atoms // count
        for x in range(1, int(cells**(1/3))+2):
            if cells % x:
                continue
            for y in range(x, math.isqrt(cells//x)+1):
                if cells % (x*y):
                    continue
                z = cells//(x*y)
                # The long cell axis gets the fewest repeats.
                sides = (z*width, y*width, x)
                candidates.append((max(sides)/min(sides), count, (z, y, x)))
    _, count, dims = min(candidates)
    if count == 8:
        return bulk_diamond(dims, a)
    lengths = a*np.array([math.sqrt(.5), math.sqrt(.5), 1.])
    basis = np.array([[0, 0, 0], [.5, 0, .25], [.5, .5, .5], [0, .5, .75]])
    return _crystal(np.array(dims), lengths, basis)


def thermal_velocities_carbon(atoms, temp, batches=1, seed=0):
    """Independent Maxwell draws in angstroms/ps, with COM motion removed."""
    if not math.isfinite(temp) or temp < 0 or atoms < 1 or batches < 1:
        raise ValueError("invalid temperature or counts")
    v = np.random.default_rng(seed).normal(0., math.sqrt(KB_EV*temp*ACCEL_CONV/MASS),
                                          (batches, atoms, 3))
    return v - v.mean(axis=1, keepdims=True)


def _edges(q, box, cutoff):
    # Bound temporary storage even for reference checks on large supercells.
    chunks = []
    stride = max(1, 262144//len(q))
    for start in range(0, len(q), stride):
        x = q[None, :, :] - q[start:start+stride, None, :]
        x -= box*np.rint(x/box)
        rr = np.einsum("ijk,ijk->ij", x, x)
        rows = np.arange(len(rr))
        rr[rows, start+rows] = np.inf
        i, j = np.nonzero(rr < cutoff**2)
        chunks.append((i+start, j, x[i, j], np.sqrt(rr[i, j])))
    return tuple(np.concatenate(a) for a in zip(*chunks))


def tersoff_reference(q, box, variant="tersoff1989"):
    """FP64 directed-bond reference for one orthorhombic periodic system.

    Return forces [N,3], total potential energy and the full virial [3,3].
    Includes both legs of every ordered triplet, with x_ij = q_j - q_i.
    """
    p = potential(variant)
    q, box = np.asarray(q, dtype=float), np.asarray(box, dtype=float)
    if q.ndim != 2 or q.shape[1] != 3 or not len(q) or not np.isfinite(q).all():
        raise ValueError("expected finite q[N,3]")
    if box.shape != (3,) or not np.isfinite(box).all() or np.any(box < 2*p.cutoff):
        raise ValueError("each box side must span at least two cutoffs")
    i, j, x, r = _edges(q % box, box, p.cutoff)
    if np.any(r == 0):
        raise ValueError("overlapping atoms")
    unit = x/r[:, None]
    angle = np.minimum((p.cutoff-r)*(math.pi/(4*p.D)), math.pi/2)
    fc = np.sin(angle)**2
    dfc = np.where(r > p.R-p.D, -math.pi/(4*p.D)*np.sin(2*angle), 0.)
    fr = p.A*np.exp(-p.lambda1*r)
    fa = -p.B*np.exp(-p.lambda2*r)

    # e and k index directed edges with the same center, e != k.
    degree = np.bincount(i, minlength=len(q))
    start = degree.cumsum()-degree
    e = np.repeat(np.arange(len(i)), degree[i])
    k = start[i[e]] + np.arange(len(e)) - np.repeat(degree[i].cumsum()-degree[i], degree[i])
    other = e != k
    e, k = e[other], k[other]
    cosine = np.einsum("ij,ij->i", unit[e], unit[k])
    u = cosine-p.h
    denom = p.d**2 + u*u
    # Algebraically cancel the two large nearly equal terms in g.
    g = p.gamma*(1. + (p.c/p.d)**2 * u*u/denom)
    dg = p.gamma*2*p.c**2*u/denom**2
    z = np.bincount(e, weights=fc[k]*g, minlength=len(i))
    power = (p.beta*z)**p.n
    b = (1.+power)**(-.5/p.n)
    db = -.5*b*power/((1.+power)*np.where(z > 0, z, 1.))
    pair = fr + b*fa
    energy = .5*np.dot(fc, pair)
    dr = .5*(dfc*pair - fc*(p.lambda1*fr + b*p.lambda2*fa))
    grad = dr[:, None]*unit
    w = (.5*fc*fa*db)[e]
    dc = w*fc[k]*dg
    np.add.at(grad, e, (dc/r[e])[:, None]*(unit[k]-cosine[:, None]*unit[e]))
    np.add.at(grad, k, (dc/r[k])[:, None]*(unit[e]-cosine[:, None]*unit[k])
              + (w*g*dfc[k])[:, None]*unit[k])
    forces = np.zeros_like(q)
    np.add.at(forces, i, grad)
    np.add.at(forces, j, -grad)
    W = -x.T @ grad
    return forces, float(energy), .5*(W+W.T)


_ERRORS = {
    1: "bin overflow (64 atoms)",
    2: "Verlet list overflow (96 neighbors)",
    3: "invalid box or side shorter than twice the cutoff",
    4: "non-finite position or velocity",
    5: "overlapping atoms",
    6: "short neighbor list overflow (32 neighbors)",
    7: "non-finite force, energy or virial",
    8: "invalid thermodynamics or zero kinetic energy in CSVR",
}
_WINDOWS = sys.platform == "win32"


class _Schedule(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("dt", "start", "end", "tau_t", "pressure", "tau_p", "beta")]
    _fields_ += [("offset", ct.c_longlong), ("duration", ct.c_longlong), ("mode", ct.c_int)]


def _find_cuda_nvrtc():
    """Find a toolkit or CUDA 12/13 split-wheel installation."""
    roots = [Path(os.environ[k]) for k in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(k)]
    if _WINDOWS:
        base = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        roots.extend(sorted((base/"NVIDIA GPU Computing Toolkit/CUDA").glob("v*"), reverse=True))
    else:
        roots += [Path("/usr/local/cuda"), *sorted(Path("/usr/local").glob("cuda-*"), reverse=True)]
    candidates = [(r, r) for r in roots]
    for base in dict.fromkeys([*site.getsitepackages(), site.getusersitepackages(), *sys.path]):
        if not base:
            continue
        root = Path(base)/"nvidia"
        candidates += [(root/"cu13", root/"cu13"), (root/"cuda_runtime", root/"cuda_nvrtc")]
    for rt, nv in candidates:
        inc = list(dict.fromkeys([rt/"include", nv/"include"]))
        if not (inc[0]/"cuda.h").is_file() or not (inc[-1]/"nvrtc.h").is_file():
            continue
        if _WINDOWS:
            dirs = [root/d for root in (rt, nv) for d in ("lib/x64", "lib")]
            libs = [next((d/name for d in dirs if (d/name).is_file()), None)
                    for name in ("cuda.lib", "nvrtc.lib")]
            for folder in (nv/"bin/x64", nv/"bin", nv/"lib"):
                if all(libs) and any(folder.glob("nvrtc64*.dll")):
                    return inc, folder, libs, None
        else:
            for folder in (nv/"lib64", nv/"lib"):
                libs = sorted(p for p in folder.glob("libnvrtc.so*") if ".alt." not in p.name)
                builtins = sorted(p for p in folder.glob("libnvrtc-builtins.so*") if ".alt." not in p.name)
                if libs:
                    return inc, folder, [f"-l:{libs[0].name}", "-l:libcuda.so.1"], builtins[-1] if builtins else None
    raise FileNotFoundError("CUDA headers and NVRTC development libraries not found. Set CUDA_PATH or CUDA_HOME.")


def _compiler():
    """Use a developer prompt or discover Visual Studio Build Tools."""
    env = os.environ.copy()
    if not _WINDOWS:
        return [os.environ.get("CXX", "g++")], env
    if not shutil.which("cl.exe"):
        base = Path(env.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
        vswhere = base/"Microsoft Visual Studio/Installer/vswhere.exe"
        if vswhere.is_file():
            install = subprocess.check_output(
                [str(vswhere), "-latest", "-products", "*", "-requires",
                 "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
                 "-utf8"], encoding="utf-8").strip()
            vcvars = Path(install)/"VC/Auxiliary/Build/vcvars64.bat"
            if install and vcvars.is_file():
                data = subprocess.check_output(f'call "{vcvars}" >nul && set', shell=True,
                                               text=True, errors="replace")
                env.update({k.upper(): v for line in data.splitlines()
                            for k, sep, v in [line.partition("=")] if k and sep})
    if shutil.which("cl.exe", path=env.get("PATH")):
        return ["cl.exe"], env
    if shutil.which("g++.exe"):
        return ["g++.exe"], env
    raise FileNotFoundError("Install Visual Studio C++ Build Tools or use an x64 developer prompt")


def _has_cuda_nvrtc():
    """Probe prerequisites only. Compiler or kernel errors must fail tests."""
    try:
        _find_cuda_nvrtc()
        compiler, env = _compiler()
        if not shutil.which(compiler[0], path=env.get("PATH")):
            return False
        driver = ct.CDLL("nvcuda.dll" if _WINDOWS else "libcuda.so.1")
        count = ct.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ct.byref(count)) == 0 and count.value > 0
    except (OSError, subprocess.SubprocessError):
        return False


@functools.lru_cache(maxsize=1)
def _library():
    inc, folder, libs, builtins = _find_cuda_nvrtc()
    cpp = Path(__file__).resolve().with_suffix(".cpp")
    source = cpp.with_suffix(".cu").read_bytes()
    compiler, env = _compiler()
    msvc = compiler[0] == "cl.exe"
    if msvc:
        flags = [*compiler, "/nologo", "/O2", "/EHsc", "/std:c++17", "/LD", "/MD",
                 *(f"/I{p}" for p in inc), str(cpp), *map(str, libs)]
    else:
        flags = [*compiler, "-O3", "-std=c++17", "-shared", *(f"-I{p}" for p in inc), str(cpp)]
        if not _WINDOWS:
            flags += ["-fPIC", f"-L{folder}", f"-Wl,-rpath,{folder}"]
        flags += list(map(str, libs))
    key = hashlib.sha256(cpp.read_bytes()+source+repr(flags).encode()).hexdigest()
    suffix = "win64" if _WINDOWS else str(os.getuid())
    cache = Path(tempfile.gettempdir())/f"pcm-tersoff-{suffix}"
    cache.mkdir(mode=0o700, exist_ok=True)
    if cache.is_symlink() or (not _WINDOWS and
                              (cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077)):
        raise PermissionError(f"expected a private cache directory at {cache}")
    lib = cache/(key+(".dll" if _WINDOWS else ".so"))
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp)/lib.name
            args = [f"/Fe:{out}"] if msvc else ["-o", str(out)]
            subprocess.run([*flags, *args], cwd=tmp, env=env, check=True)
            try:
                out.replace(lib)
            except PermissionError:
                if not lib.exists():
                    raise
    if builtins:
        ct.CDLL(str(builtins))
    if _WINDOWS:
        # NVRTC loads its builtins lazily at compile time.
        dll_dir = os.add_dll_directory(str(folder))
        api = ct.CDLL(str(lib))
        api._nvrtc_directory = dll_dir
    else:
        api = ct.CDLL(str(lib))
    ptr = ct.c_void_p
    api.tersoff_gpu_create.argtypes = ([ct.POINTER(ptr), ct.c_char_p] + [ct.c_int]*4
                                       + [ct.c_ulonglong, ct.c_double, ct.c_double])
    api.tersoff_gpu_set_state.argtypes = [ptr]*4
    api.tersoff_gpu_eval_forces.argtypes = [ptr]*4
    api.tersoff_gpu_step_block.argtypes = [ptr, ct.c_int, ct.c_int, ct.POINTER(_Schedule)]
    api.tersoff_gpu_get_state.argtypes = [ptr]*10
    api.tersoff_gpu_destroy.argtypes = [ptr]
    api.tersoff_gpu_destroy.restype = None
    api.tersoff_gpu_last_error.argtypes = []
    api.tersoff_gpu_last_error.restype = ct.c_char_p
    return api, source


def _specialize(p, source):
    # The same constants drive the reference and the NVRTC constant folder.
    names = dict(A=p.A, B=p.B, L1=p.lambda1, L2=p.lambda2, N=p.n, BETA=p.beta,
                 GAMMA=p.gamma, C=p.c, DANG=p.d, H=p.h, R=p.R, D=p.D)
    return "".join(f"#define P_{k} ({v!r})\n" for k, v in names.items()).encode() + source


def _pointers(arrays):
    return [a.ctypes.data for a in arrays]


class FastTersoffBatchedGPU:
    """One CUDA graph per engine, one caller per instance.

    Inputs broadcast to [B,N,3] and [B,3]. set_state resets the clock,
    counters and per-replica random streams. A device error invalidates
    the batch until reset. Atomic FP64 sums can vary in their last bits.
    """

    def __init__(self, atoms, batches=1, *, variant="tersoff1989", seed=0, device=0,
                 skin=0.45, remove_com=True):
        self.data = p = potential(variant)
        self.variant = variant
        self.atoms, self.batches = n, b = operator.index(atoms), operator.index(batches)
        if not (2 <= n and 1 <= b <= 65535 and n*b <= 60_000_000):
            raise ValueError("invalid batch or atom count")
        if not 0 <= operator.index(seed) < 2**64 or not math.isfinite(skin) or skin <= 0:
            raise ValueError("expected uint64 seed and finite positive skin")
        self.skin = skin
        self.remove_com = bool(remove_com)
        self.dof = 3*n-3*self.remove_com
        self._api, source = _library()
        self._handle = ct.c_void_p()
        self._check(self._api.tersoff_gpu_create(
            ct.byref(self._handle), _specialize(p, source), operator.index(device), b, n,
            self.remove_com, seed, p.cutoff, skin))
        self._release = weakref.finalize(self, self._api.tersoff_gpu_destroy, self._handle)

    def _check(self, code):
        if code < 0:
            raise RuntimeError(self._api.tersoff_gpu_last_error().decode(errors="replace"))
        if code:
            raise RuntimeError(f"{self.variant} device error {code} ({_ERRORS[code]})")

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

    def set_state(self, q, v, box):
        """Upload orthorhombic states, wrap positions and evaluate initial forces."""
        shape = (self.batches, self.atoms, 3)
        arrays = [np.ascontiguousarray(np.broadcast_to(a, dims), dtype=np.float64)
                  for a, dims in ((q, shape), (v, shape), (box, (self.batches, 3)))]
        if self.remove_com:
            arrays[1] = arrays[1] - arrays[1].mean(axis=1, keepdims=True)
        self._check(self._api.tersoff_gpu_set_state(self._engine, *_pointers(arrays)))

    def eval_forces(self):
        """Return current F[B,N,3], PE[B], W[B,3,3] as independent arrays."""
        b = self.batches
        result = [np.empty((b, self.atoms, 3)), np.empty(b), np.empty((b, 3, 3))]
        self._check(self._api.tersoff_gpu_eval_forces(self._engine, *_pointers(result)))
        return tuple(result)

    def step_block(self, steps, mode=MODE_NPT_ISO, dt=.0005, temp_start=300., temp_end=None,
                   tau_t=.05, pressure=0., tau_p=.5, beta=1.e-6, ramp_offset=0, total_ramp_steps=0,
                   *, nve_substeps=None):
        """Advance steps on device. Times are ps, pressure bar and beta bar^-1.

        Zero ramp duration spans this block. For a split ramp specify its full
        duration and the number of already completed steps as ramp_offset.
        For liquid-carbon NVE, dt above 0.00025 ps defaults to two velocity
        Verlet substeps of dt/2 to reduce cutoff-crossing errors. Set
        nve_substeps=1 for one force evaluation per step. The reported step
        counter always counts intervals of dt. Bath modes use one update.
        """
        steps, offset = operator.index(steps), operator.index(ramp_offset)
        duration = steps if total_ramp_steps is None else operator.index(total_ramp_steps) or steps
        if not (0 < steps < 2**31 and 0 <= offset < 2**63-steps and 0 < duration < 2**63):
            raise ValueError("invalid block length, offset or ramp duration")
        if mode not in (MODE_NVE, MODE_NVT, MODE_NPT_ISO, MODE_NPZAT):
            raise ValueError(f"unknown ensemble {mode}")
        values = (dt, temp_start, temp_start if temp_end is None else temp_end,
                  tau_t, pressure, tau_p, beta)
        if not all(map(math.isfinite, values)):
            raise ValueError("schedule parameters must be finite")
        if nve_substeps is None:
            nve_substeps = 2 if mode == MODE_NVE and dt > .00025 else 1
        nve_substeps = operator.index(nve_substeps)
        if not (1 <= nve_substeps < 2**31) or (mode != MODE_NVE and nve_substeps != 1):
            raise ValueError("substeps must be positive and are supported only in NVE")
        schedule = _Schedule(*values, offset, duration, mode)
        self._check(self._api.tersoff_gpu_step_block(
            self._engine, steps, nve_substeps, ct.byref(schedule)))

    def get_state(self):
        """Return copies of all replicas. Step and rebuild counts include no time before reset."""
        b, n = self.batches, self.atoms
        state = dict(q=np.empty((b, n, 3)), v=np.empty((b, n, 3)), box=np.empty((b, 3)),
                     pe=np.empty(b), ke=np.empty(b), temp=np.empty(b), press_xyz=np.empty((b, 3)),
                     rebuilds=np.empty(b, dtype=np.int64), step=np.empty(b, dtype=np.int64))
        self._check(self._api.tersoff_gpu_get_state(self._engine, *_pointers(state.values())))
        return state
