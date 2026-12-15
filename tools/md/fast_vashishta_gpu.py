"""Periodic Al2O3 in metal units (angstrom, ps, eV, K, bar).

Vashishta et al., J. Appl. Phys. 103, 083504 (2008). Types 0 and 1
are Al and O. The reference also sums periodic images in small cells.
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

MODE_NVE, MODE_NVT, MODE_NPT_ISO = range(3)
ACCEL_CONV = 9648.533215665327
KB_EV = 8.617333262145179e-5
EV_A3_TO_BAR = 1602176.634
_HERE = Path(__file__).resolve().parent

MASSES = np.array([26.981539, 15.9994])
COUL_EV_A = 14.39964547842567
RC, R0 = 6., 2.90
# Pair row = type_i + type_j. Columns H, eta, ZiZj, D (eV A^4), W.
_PAIR = np.array([[12.7506, 7., 2.32166169, 0., 0.],
                  [249.3108, 9., -1.54777446, 25.07610, 0.],
                  [564.7334, 7., 1.03184964, 22.28985, 79.2884]])
_B = np.array([12.4844, 8.1149])
_COS0 = np.array([0., -0.33331])
_CELL = np.array([4.7589, math.sqrt(3.) * 4.7589, 12.991])


def _atom_types(types, batches, atoms):
    a = np.asarray(types)
    if (a.shape not in ((atoms,), (batches, atoms)) or a.dtype.kind not in "iu"
            or not a.size or a.min() < 0 or a.max() > 1):
        raise ValueError("Expected integer types [N] or [B,N], 0=Al and 1=O")
    return np.ascontiguousarray(np.broadcast_to(a, (batches, atoms)), dtype=np.uint8)


def bulk_corundum(nx, ny, nz):
    """Return q[N,3], box[3], types[N] for 60*nx*ny*nz atoms of alpha-Al2O3."""
    dims = np.array([nx, ny, nz])
    if dims.dtype.kind not in "iu" or np.any(dims <= 0):
        raise ValueError("positive integer cell counts required")
    # R-3c (167), hexagonal setting. Complete the 12c and 18e orbits
    # by inversion, then apply the rhombohedral centering translations.
    x, z = .306, .352
    half = np.array([[0, 0, z], [0, 0, .5-z],
                     [x, 0, .25], [0, x, .25], [-x, -x, .25]])
    centers = np.array([[0, 0, 0], [2, 1, 1], [1, 2, 2]]) / 3.
    hexagon = (centers[:, None] + np.vstack((half, -half))).reshape(30, 3)
    # Orthogonal basis (a1, a1 + 2*a2, c), determinant two.
    u, v, w = hexagon.T
    orth = np.column_stack((u - v/2, v/2, w))
    basis = np.vstack((orth, orth + [.5, .5, 0])) % 1.
    grid = np.indices(dims).reshape(3, -1).T
    q = ((grid[:, None] + basis) * _CELL).reshape(-1, 3)
    return q, dims * _CELL, np.tile(np.array([0, 0, 1, 1, 1], np.uint8), len(q)//5)


def init_bulk_al2o3(atoms):
    """Choose the least elongated exact replication. Return q, box, types."""
    atoms = operator.index(atoms)
    if atoms <= 0 or atoms % 60:
        raise ValueError("corundum requires a positive multiple of 60 atoms")

    def factors(n):
        for i in range(1, math.isqrt(n)+1):
            if n % i == 0:
                yield i
                if i*i != n:
                    yield n//i

    n = atoms//60
    options = ((i, j, n//(i*j)) for i in factors(n) for j in factors(n//i))
    dims = min(options, key=lambda d: (_CELL*d).max()/(_CELL*d).min())
    return bulk_corundum(*dims)


def thermal_velocities_al2o3(types, temp, batches=1, seed=0):
    """Return Maxwell velocities [B,N,3] with zero mass-weighted momentum."""
    a = np.asarray(types)
    if a.ndim not in (1, 2) or not math.isfinite(temp) or temp < 0 or batches < 1:
        raise ValueError("expected types [N] or [B,N], nonnegative T and positive batches")
    m = MASSES[_atom_types(a, batches, a.shape[-1]), None]
    v = np.random.default_rng(seed).standard_normal((*m.shape[:2], 3))
    v *= np.sqrt(KB_EV * temp * ACCEL_CONV / m)
    return v - (m*v).sum(axis=1, keepdims=True)/m.sum(axis=1, keepdims=True)


def _unshifted(r, pair):
    h, eta, charges, d, w = np.moveaxis(_PAIR[pair], -1, 0)
    core = h / r**eta
    ionic = charges * COUL_EV_A * np.exp(-r/5.) / r
    dipole = d * np.exp(-r/3.75) / r**4
    dispersion = w / r**6
    derivative = ((-eta*core - ionic + 4*dipole + 6*dispersion)/r
                  - ionic/5. + dipole/3.75)
    return core + ionic - dipole - dispersion, derivative


_UC, _DUC = _unshifted(RC, np.arange(3))


def _pair(r, pair):
    u, du = _unshifted(r, pair)
    return u - _UC[pair] - (r-RC)*_DUC[pair], du - _DUC[pair]


@functools.lru_cache(maxsize=1)
def _splines():
    """FP64 Hermite coefficients in local bin coordinates on [1,6] A."""
    inv = 4096
    r = np.linspace(1., RC, 5*inv+1)
    y, dy = _pair(r, np.arange(3)[:, None])
    slope = dy / inv
    delta = np.diff(y)
    a, b = slope[:, :-1], slope[:, 1:]
    return np.stack((y[:, :-1], a, 3*delta-2*a-b, a+b-2*delta), axis=-1)


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def vashishta_reference(q, box, types):
    """Analytical NumPy reference for one cell. Return forces, total PE, W[3,3].

    W = -dE/d(strain) at fixed fractional coordinates. Explicit image
    enumeration permits testing even a single orthorhombic cell.
    """
    import itertools

    q, box = np.asarray(q, float), np.asarray(box, float)
    if (q.ndim != 2 or q.shape[1] != 3 or box.shape != (3,) or np.any(box <= 0)
            or not np.isfinite(box).all() or not np.isfinite(q).all()):
        raise ValueError("expected finite q[N,3] and positive box[3]")
    n = len(q)
    ids = _atom_types(types, 1, n)[0]
    f, virial, energy = np.zeros_like(q), np.zeros((3, 3)), 0.
    extra = np.ceil(RC / box - .5).astype(int)
    # Limit scratch space for larger replicas. Each block owns entire centers.
    for start in range(0, n, 128):
        d = q[None, :] - q[start:start+128, None]
        d -= box * np.rint(d / box)
        short = []
        for image in itertools.product(*(range(-k, k+1) for k in extra)):
            dr = d + box * image
            rr = _dot(dr, dr)
            if image == (0, 0, 0):
                np.fill_diagonal(rr[:, start:], np.inf)
            i, j = np.nonzero(rr < RC**2)
            if not len(i):
                continue
            r, dx = np.sqrt(rr[i, j]), dr[i, j]
            if np.any(r == 0):
                raise ValueError("overlapping atoms")
            i += start
            pair = ids[i] + ids[j]
            u, du = _pair(r, pair)
            g = (du / r)[:, None] * dx
            np.add.at(f, i, g)
            energy += .5 * u.sum()
            virial -= .5 * dx.T @ g
            keep = (pair == 1) & (r < R0)
            if keep.any():
                short.append((i[keep], j[keep], r[keep], dx[keep]))
        if not short:
            continue
        i, j, r, dx = (np.concatenate(parts) for parts in zip(*short))
        order = np.argsort(i, kind="stable")
        i, j, r, dx = i[order], j[order], r[order], dx[order]
        _, first, counts = np.unique(i, return_index=True, return_counts=True)
        a, b = np.triu_indices(counts.max(), 1)
        rows, col = np.nonzero(b[None, :] < counts[:, None])
        left, right = first[rows] + a[col], first[rows] + b[col]
        center = i[left]
        t = ids[center]
        unit = dx / r[:, None]
        cos = _dot(unit[left], unit[right])
        delta = cos - _COS0[t]
        inv = 1. / (r - R0)
        prefactor = _B[t] * np.exp(inv[left] + inv[right])
        denom = 1. + 10.*delta**2
        e = prefactor * delta**2 / denom
        energy += e.sum()
        angular = 2.*prefactor*delta / denom**2
        for p, other in ((left, right), (right, left)):
            grad = ((angular/r[p])[:, None] * (unit[other] - cos[:, None]*unit[p])
                    - (e*inv[p]**2)[:, None] * unit[p])
            np.add.at(f, center, grad)
            np.add.at(f, j[p], -grad)
            virial -= dx[p].T @ grad
    return f, float(energy), .5*(virial + virial.T)


_ERRORS = {
    1: "bin overflow (256 atoms)",
    2: "Verlet list overflow (320 neighbors)",
    3: "invalid box or side shorter than 4 angstrom",
    4: "non-finite position or velocity",
    5: "overlap or pair below the 1 angstrom spline domain",
    6: "three-body list overflow (32 neighbors)",
    7: "non-finite force, energy or virial",
    8: "invalid thermodynamics or zero kinetic energy in CSVR",
}


def _windows_nvrtc():
    roots = [Path(os.environ[k]) for k in ("NVRTC_HOME", "CUDA_PATH", "CUDA_HOME") if k in os.environ]
    folders = [p / sub for p in roots for sub in ("bin", "bin/x64", ".")]
    for base in [*site.getsitepackages(), site.getusersitepackages()]:
        folders.extend(Path(base) / sub for sub in
                       ("nvidia/cu13/bin/x64", "nvidia/cuda_nvrtc/bin", "torch/lib"))
    for folder in folders:
        libs = sorted(folder.glob("nvrtc64_*.dll"), reverse=True)
        builtins = sorted(folder.glob("nvrtc-builtins64_*.dll"), reverse=True)
        if libs and builtins:
            return libs[0], builtins[0]
    # NVIDIA Broadcast also ships a standalone 12.1 pair. Only accept the
    # known signed binaries when searching outside the toolkit/venv paths.
    ngx = Path(os.environ.get("ProgramData", "C:/ProgramData")) / "NVIDIA/NGX/models/nvbcast/versions"
    for dll in ngx.glob("*/files/*/nvrtc64_120_0.dll"):
        bi = dll.with_name("nvrtc-builtins64_121.dll")
        if (bi.is_file()
                and hashlib.sha256(dll.read_bytes()).hexdigest() ==
                "4106288d6700b067aa81cd46fffc210efe2a2b9b338b80c0ccd070da749d5b0f"
                and hashlib.sha256(bi.read_bytes()).hexdigest() ==
                "d0c6c127f3e188659da606c164bf650b25f4f20e07a9a2e45a1737a72678dde1"):
            return dll, bi
    raise FileNotFoundError("Set NVRTC_HOME to the directory containing NVRTC and its builtins")


class _Schedule(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("dt", "start", "end", "tau_t", "pressure", "tau_p", "beta")]
    _fields_ += [("offset", ct.c_longlong), ("duration", ct.c_longlong), ("mode", ct.c_int)]


@functools.lru_cache(maxsize=1)
def _find_cuda_nvrtc():
    """Auto-discover CUDA headers and libnvrtc across PyTorch venvs (cu12/cu13) and /usr/local/cuda."""
    if os.name == "nt":
        dll, bi = _windows_nvrtc()
        return [], dll.parent, dll.name, bi
    site_dirs = [Path(p) for p in (*site.getsitepackages(), site.getusersitepackages())]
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
    cpp = _HERE / "fast_vashishta_gpu.cpp"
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
        "-l:libcuda.so.1",
        f"-l:{nvrtc_soname}",
    ]
    key = hashlib.sha256(cpp.read_bytes() + source + repr(flags).encode()).hexdigest()
    cache = Path(tempfile.gettempdir()) / f"pcm-vashishta-{os.getuid()}"
    cache.mkdir(mode=0o700, exist_ok=True)
    if cache.is_symlink() or cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
        raise PermissionError(f"Expected a private cache directory at {cache}")
    folder = cache / key
    folder.mkdir(exist_ok=True)
    so = folder / "fast_vashishta_gpu.so"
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
    api.vashishta_gpu_create.argtypes = (
        [ct.POINTER(ptr), ct.c_char_p]
        + [integer] * 5 + [ct.c_ulonglong, real, ptr]
    )
    api.vashishta_gpu_set_state.argtypes = [ptr] * 5
    api.vashishta_gpu_step_block.argtypes = [ptr, integer, ct.POINTER(_Schedule)]
    api.vashishta_gpu_eval_forces.argtypes = [ptr] * 6
    api.vashishta_gpu_get_state.argtypes = [ptr] * 9
    api.vashishta_gpu_destroy.argtypes = [ptr]
    api.vashishta_gpu_destroy.restype = None
    api.vashishta_gpu_last_error.argtypes = []
    api.vashishta_gpu_last_error.restype = ct.c_char_p
    return api, source


def _pointers(arrays):
    return [a.ctypes.data for a in arrays]


def _has_cuda_nvrtc():
    """Probe the driver and NVRTC without compiling or masking kernel errors."""
    try:
        _, lib, name, bi = _find_cuda_nvrtc()
        driver = ct.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        count = ct.c_int()
        if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)) or count.value < 1:
            return False
        if bi:
            ct.CDLL(str(bi))
        ct.CDLL(str(lib / name))
        return True
    except OSError:
        return False


# Windows wheels often ship just the runtime DLLs. Mirror the POD kernel
# arguments here so no MSVC or CUDA headers are needed to run the same graph.
class _System(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in (
        "q v box reference force energy virial x pair_table error counts bins degree "
        "short_degree neighbors short_ids types cells thermo schedule").split()]
    _fields_ += [("radius", ct.c_double)]
    _fields_ += [(k, ct.c_int) for k in ("n", "capacity", "dof", "batches")]
    _fields_ += [("seed", ct.c_ulonglong)]


_THERMO = np.dtype([("pe", "f8"), ("ke", "f8"), ("temp", "f8"), ("press_xyz", "f8", 3),
                    ("virial", "f8", 6), ("rebuilds", "i8")])


def _call(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} failed with code {status}")


@functools.lru_cache(maxsize=8)
def _cubin(major, minor, lanes, source):
    _, lib, name, builtins = _find_cuda_nvrtc()
    ct.CDLL(str(builtins))
    nv = ct.CDLL(str(lib / name))
    options = (ct.c_char_p * 3)(b"--std=c++17", f"--gpu-architecture=sm_{major}{minor}".encode(),
                                f"-DLANES={lanes}".encode())
    prog, size = ct.c_void_p(), ct.c_size_t()
    _call(nv.nvrtcCreateProgram, ct.byref(prog), source, b"fast_vashishta_gpu.cu", 0, None, None)
    try:
        if nv.nvrtcCompileProgram(prog, len(options), options):
            _call(nv.nvrtcGetProgramLogSize, prog, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            _call(nv.nvrtcGetProgramLog, prog, log)
            raise RuntimeError(f"NVRTC compilation failed\n{log.value.decode()}")
        _call(nv.nvrtcGetCUBINSize, prog, ct.byref(size))
        image = ct.create_string_buffer(size.value)
        _call(nv.nvrtcGetCUBIN, prog, image)
        return image.raw
    finally:
        nv.nvrtcDestroyProgram(ct.byref(prog))


class _WindowsEngine:
    def __init__(self, device, b, n, lanes, dof, seed, skin):
        d = self.driver = ct.CDLL("nvcuda.dll")
        self.ctx, self.device = ct.c_void_p(), ct.c_int()
        self.graph, self.stream, self.module = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
        self.allocations = []
        self.ready = False
        _call(d.cuInit, 0)
        _call(d.cuDeviceGet, ct.byref(self.device), device)
        _call(d.cuDevicePrimaryCtxRetain, ct.byref(self.ctx), self.device)
        try:
            with self:
                self.setup(b, n, lanes, dof, seed, skin)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        _call(self.driver.cuCtxPushCurrent_v2, self.ctx)

    def __exit__(self, *exc):
        _call(self.driver.cuCtxPopCurrent_v2, ct.byref(ct.c_void_p()))

    def close(self):
        d = self.driver
        with self:
            if self.stream:
                d.cuStreamSynchronize(self.stream)
            if self.graph:
                d.cuGraphExecDestroy(self.graph)
            for ptr in self.allocations:
                d.cuMemFree_v2(ptr)
            if self.module:
                d.cuModuleUnload(self.module)
            if self.stream:
                d.cuStreamDestroy_v2(self.stream)
        d.cuDevicePrimaryCtxRelease_v2(self.device)

    def setup(self, b, n, lanes, dof, seed, skin):
        d = self.driver
        major, minor = ct.c_int(), ct.c_int()
        _call(d.cuDeviceComputeCapability, ct.byref(major), ct.byref(minor), self.device)
        image = _cubin(major.value, minor.value, lanes, _HERE.joinpath("fast_vashishta_gpu.cu").read_bytes())
        _call(d.cuModuleLoadData, ct.byref(self.module), image)
        _call(d.cuStreamCreate, ct.byref(self.stream), 1)
        size, cap, tile = b*n, max(8, n//8), 32//lanes
        self.s = _System(radius=RC+skin, n=n, capacity=cap, dof=dof, batches=b, seed=seed)
        self.totals = np.empty(b, dtype=_THERMO)
        sizes = dict(q=24*size, v=24*size, box=24*b, reference=24*size, force=24*size,
                     energy=8*size, virial=48*size, x=32*size, pair_table=_splines().nbytes,
                     error=4, counts=4*b*cap, bins=4*b*cap*256, degree=4*size, short_degree=4*size,
                     neighbors=4*((size+tile-1)//tile)*tile*320, short_ids=4*size*32, types=size,
                     cells=120*b, thermo=self.totals.nbytes, schedule=ct.sizeof(_Schedule))
        for field, amount in sizes.items():
            ptr = ct.c_void_p()
            _call(d.cuMemAlloc_v2, ct.byref(ptr), ct.c_size_t(amount))
            self.allocations.append(ptr)
            setattr(self.s, field, ptr.value)
        self.upload("pair_table", _splines())
        _call(d.cuStreamSynchronize, None)
        self.kernels = []
        for name, grid, rows, threads in (
            ("prepare", (b+31)//32, 1, 32), ("drift", (n+127)//128, b, 128),
            ("clear_bins", (cap+127)//128, b, 128), ("fill_bins", (n+127)//128, b, 128),
            ("order_bins", min(cap, max(8, 1024//b)), b, 256), ("build_list", (n+3)//4, b, 128),
            ("pairs", (n*lanes+127)//128, b, 128), ("angles", (n+15)//16, b, 128),
            ("finish", b, 1, 256),
        ):
            fn = ct.c_void_p()
            _call(d.cuModuleGetFunction, ct.byref(fn), self.module, name.encode())
            self.kernels.append((fn, grid, rows, 1, threads, 1, 1, 0, self.stream))
        graph = ct.c_void_p()
        _call(d.cuStreamBeginCapture_v2, self.stream, 1)
        try:
            self.sequence(0)
        finally:
            _call(d.cuStreamEndCapture, self.stream, ct.byref(graph))
        try:
            _call(d.cuGraphInstantiateWithFlags, ct.byref(self.graph), graph, ct.c_ulonglong(0))
        finally:
            d.cuGraphDestroy(graph)

    def sequence(self, init):
        flag = ct.c_int(init)
        args = (ct.c_void_p*2)(ct.addressof(self.s), ct.addressof(flag))
        for kernel in self.kernels:
            _call(self.driver.cuLaunchKernel, *kernel, args, None)

    def upload(self, key, a):
        _call(self.driver.cuMemcpyHtoD_v2, ct.c_void_p(getattr(self.s, key)),
              ct.c_void_p(a.ctypes.data), ct.c_size_t(a.nbytes))

    def download(self, key, a):
        _call(self.driver.cuMemcpyDtoH_v2, ct.c_void_p(a.ctypes.data),
              ct.c_void_p(getattr(self.s, key)), ct.c_size_t(a.nbytes))

    def complete(self):
        _call(self.driver.cuStreamSynchronize, self.stream)
        error = np.empty(1, dtype=np.int32)
        self.download("error", error)
        self.ready = error[0] == 0
        return error[0]

    def require_state(self):
        if not self.ready:
            raise RuntimeError("call set_state before advancing or reading the engine")

    def set_state(self, arrays):
        with self:
            self.ready, self.steps = False, 0
            for key, a in zip(("q", "v", "box", "types"), arrays):
                self.upload(key, a)
            self.upload("error", np.zeros(1, np.int32))
            _call(self.driver.cuStreamSynchronize, None)
            self.sequence(1)
            return self.complete()

    def step_block(self, steps, p):
        self.require_state()
        with self:
            self.ready = False
            p.offset -= self.steps
            self.upload("schedule", np.frombuffer(p, np.uint8))
            _call(self.driver.cuStreamSynchronize, None)
            launch = self.driver.cuGraphLaunch
            for _ in range(steps):
                _call(launch, self.graph, self.stream)
            self.steps += steps
            return self.complete()

    def forces(self, arrays):
        self.require_state()
        with self:
            self.download("force", arrays[0])
            self.download("thermo", self.totals)
            arrays[1][:], arrays[2][:] = self.totals["pe"], self.totals["virial"]
            if len(arrays) > 3:
                self.download("energy", arrays[3])
                self.download("virial", arrays[4])

    def state(self, arrays):
        self.require_state()
        with self:
            self.download("thermo", self.totals)
            for key, a in arrays.items():
                if key in ("q", "v", "box"):
                    self.download(key, a)
                else:
                    a[:] = self.totals[key]


class FastVashishtaBatchedGPU:
    """One atom count and schedule per batch. One caller per instance.

    State arrays have shapes [B,N,3] and [B,3]. Single configurations can be
    broadcast on input. A successful set_state resets the RNG, clock and Verlet
    counters and evaluates initial forces. COM removal is done once per replica
    at initialization (3N-3 degrees of freedom, otherwise 3N). Rebuild counts
    include the initial list. Device errors invalidate the batch until reset.
    Box sides must be at least 4 A. Sides below 12 A require explicit images
    and a rebuild every step. Pair distances below 1 A raise an error.
    """

    def __init__(
        self, atoms, batches=1, *, seed=0, device=0, skin=0.6, remove_com=True, lanes=None
    ):
        self.atoms, self.batches = n, b = operator.index(atoms), operator.index(batches)
        if not (2 <= n and 1 <= b <= 65535 and n * b <= 60_000_000):
            raise ValueError("invalid batch or atom count")
        if not 0 <= operator.index(seed) < 2**64 or not math.isfinite(skin) or skin <= 0:
            raise ValueError("expected uint64 seed and finite positive skin")
        if lanes is None:
            # More blocks for small systems, fewer FP64 shuffles for large batches.
            lanes = 32 if n*b < 1024 else 16 if n*b < 4096 else 8 if n*b < 16384 else 4
        if lanes not in (4, 8, 16, 32):
            raise ValueError("lanes must be 4, 8, 16 or 32")
        self.lanes = lanes = operator.index(lanes)
        device, seed = operator.index(device), operator.index(seed)
        if not 0 <= device < 2**31:
            raise ValueError("invalid CUDA device ordinal")
        self.dof = 3 * n - 3 * bool(remove_com)
        self.skin = skin
        self.n_species = 2
        self._native = os.name != "nt"
        if self._native:
            self._api, source = _library()
            self._handle = ct.c_void_p()
            self._check(self._api.vashishta_gpu_create(
                ct.byref(self._handle), source, device, b, n, lanes, bool(remove_com),
                seed, skin, _splines().ctypes.data))
            self._release = weakref.finalize(self, self._api.vashishta_gpu_destroy, self._handle)
        else:
            self._handle = _WindowsEngine(device, b, n, lanes, self.dof, seed, skin)
            self._release = weakref.finalize(self, self._handle.close)

    def _check(self, code):
        if code < 0:
            raise RuntimeError(self._api.vashishta_gpu_last_error().decode())
        if code:
            raise RuntimeError(f"Al2O3 Vashishta device error {code} ({_ERRORS[code]})")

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

    def set_state(self, q, v, box, types):
        """Upload q, v, orthogonal lengths and integer types [N] or [B,N]."""
        ids = _atom_types(types, self.batches, self.atoms)
        shape = (self.batches, self.atoms, 3)
        arrays = [
            np.ascontiguousarray(np.broadcast_to(a, dims), dtype=np.float64)
            for a, dims in ((q, shape), (v, shape), (box, (self.batches, 3)))
        ]
        if self.dof == 3*self.atoms-3:
            m = MASSES[ids, None]
            arrays[1] = arrays[1] - (m*arrays[1]).sum(1, keepdims=True)/m.sum(1, keepdims=True)
        arrays.append(ids)
        if self._native:
            self._check(self._api.vashishta_gpu_set_state(self._engine, *_pointers(arrays)))
        else:
            self._check(self._engine.set_state(arrays))

    def eval_forces(self, *, per_atom=False):
        """Return F[B,N,3], PE[B], W[B,3,3] and optionally E[B,N], W[B,N,3,3].

        Pair energy and virial are halved between atoms. Angular contributions
        are assigned to the center. Pressure uses the diagonal of the full W.
        """
        b, n = self.batches, self.atoms
        result = [np.empty((b, n, 3)), np.empty(b), np.empty((b, 6))]
        if per_atom:
            result.extend([np.empty((b, n)), np.empty((b, n, 6))])
        if self._native:
            args = _pointers(result) + ([] if per_atom else [None, None])
            self._check(self._api.vashishta_gpu_eval_forces(self._engine, *args))
        else:
            self._engine.forces(result)
        for k in range(2, len(result), 2):
            result[k] = result[k][..., [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
        return tuple(result)

    def step_block(
        self,
        n_steps,
        *,
        mode=MODE_NPT_ISO,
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
        """Advance synchronously at the block boundary. Times in ps, beta in bar^-1.

        Step i=1..n_steps uses min(1,(ramp_offset+i)/total_ramp_steps).
        By default each call spans a full ramp. A missing end holds T constant.
        The compressibility is a tunable coupling parameter, shared by replicas.
        """
        steps = operator.index(n_steps)
        duration = steps if total_ramp_steps is None else operator.index(total_ramp_steps)
        offset = operator.index(ramp_offset)
        if not (0 < steps < 2**31 and 0 <= offset < 2**63 - steps and 0 < duration < 2**63):
            raise ValueError("invalid block length, offset or ramp duration")
        if mode not in (MODE_NVE, MODE_NVT, MODE_NPT_ISO):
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
        if (min(dt, tau_t, tau_p, compressibility) <= 0 or
                (mode != MODE_NVE and min(values[1:3]) <= 0)):
            raise ValueError("invalid timestep or bath parameters")
        schedule = _Schedule(*values, offset, duration, mode)
        if self._native:
            self._check(self._api.vashishta_gpu_step_block(self._engine, steps, ct.byref(schedule)))
        else:
            self._check(self._engine.step_block(steps, schedule))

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
        if self._native:
            self._check(self._api.vashishta_gpu_get_state(self._engine, *_pointers(state.values())))
        else:
            self._engine.state(state)
        return state
