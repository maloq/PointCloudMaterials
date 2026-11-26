"""CUDA EAM/FS forces, analytic force tangents, captured GPU NVE, NPT & FIRE callbacks."""
import functools
import hashlib
import math
import os
from pathlib import Path
import traceback

import numpy as np
import torch
from torch.utils.cpp_extension import load

from .tables import read_eam_fs

_CONV_ACCEL = 9648.533215665327  # eV/(A*amu) -> A/ps^2


@functools.lru_cache(maxsize=1)
def _eam_ext():
    p = Path(__file__).with_name('kernels.cu')
    name = 'pcm_ni_eam_' + hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    return load(name, [str(p)], extra_cuda_cflags=['-O3', '-lineinfo'], verbose=False)


class FastNi:
    """Tabulated EAM/FS GPU evaluator supporting forces and 1..4 analytic force tangents."""

    def __init__(self, potential_file, atoms, *, box=None, dtype=torch.float32,
                 device='cuda', skin=0.6, cuda_graph=True):
        self.data = read_eam_fs(potential_file)
        self.atoms = int(atoms)
        self.dtype = dtype
        self.skin = float(skin)
        self.cutoff = self.data.cutoff + self.skin
        self.native = _eam_ext()
        self.cuda_graph = bool(cuda_graph)
        self.rho = torch.tensor(self.data.density, device=device, dtype=dtype)
        self.device = self.rho.device
        self.embed = torch.tensor(self.data.embedding, device=self.device, dtype=dtype)
        self.pair = torch.tensor(self.data.pair_r, device=self.device, dtype=dtype)
        self.box = None if box is None else torch.as_tensor(box, device=self.device, dtype=dtype).clone()
        self.reference = None
        self.rebuilds = 0
        self.graphs = {}

    def set_box(self, box):
        self.box.copy_(torch.as_tensor(box, device=self.device, dtype=self.dtype))
        self.reference = None
        self.graphs.clear()

    @torch.no_grad()
    def support(self, q):
        x = q.detach().reshape(-1, 3).to(self.dtype).contiguous()
        if self.reference is None or self.reference.shape != x.shape:
            rebuild = True
        else:
            d = x - self.reference
            if self.box is not None:
                d -= self.box * torch.round(d / self.box)
            rebuild = bool(d.square().sum(-1).max() >= 0.25 * self.skin**2)
        if rebuild:
            self._build(x)
        return x

    def _build(self, x):
        batches = len(x) // self.atoms
        if self.box is not None:
            origin = torch.zeros(3, device=x.device, dtype=x.dtype)
            length = self.box
            grid = (length / self.cutoff).floor().long().tolist()
        else:
            origin = x.amin(0) - self.skin
            extent = x.amax(0) - origin + self.skin
            grid = (extent / self.cutoff).floor().long().add(1).tolist()
            length = torch.ones_like(origin)
        if self.reference is None or self.reference.shape != x.shape:
            self.neighbors = torch.empty(len(x), 256, device=x.device, dtype=torch.int32)
            self.count = torch.empty(len(x), device=x.device, dtype=torch.int32)
            self.graphs.clear()
        i32 = dict(device=x.device, dtype=torch.int32)
        cells = math.prod(grid) * batches
        bins = torch.empty(cells, 128, **i32)
        counts = torch.zeros(cells, **i32)
        atom_cells = torch.empty(len(x), 3, **i32)
        error = torch.zeros(1, **i32)
        self.native.build_neighbors(
            x, origin, length, *grid, self.atoms, self.cutoff, self.box is not None,
            counts, bins, atom_cells, self.neighbors, self.count, error,
        )
        self.length = length
        self.reference = x.clone()
        self.rebuilds += 1

    def _buffers(self, x, dirs):
        key = (len(x), dirs)
        if key in self.graphs:
            return self.graphs[key]
        b = dict(
            x=torch.empty_like(x),
            dq=torch.empty(len(x), 3, dirs, device=x.device, dtype=x.dtype),
            fp=torch.empty(len(x), device=x.device, dtype=x.dtype),
            dfp=torch.empty(len(x), dirs, device=x.device, dtype=x.dtype),
            e=torch.empty(len(x), device=x.device, dtype=torch.float64),
            w=torch.empty(len(x), device=x.device, dtype=torch.float64),
            f=torch.empty_like(x),
            h=torch.empty(len(x), 3, dirs, device=x.device, dtype=x.dtype),
            error=torch.zeros(1, device=x.device, dtype=torch.int32),
        )
        b['x'].copy_(x)
        b['dq'].zero_()

        def _eval():
            b['error'].zero_()
            self.native.evaluate(
                b['x'], b['dq'], self.length, self.box is not None, self.neighbors, self.count,
                self.rho, self.embed, self.pair, self.data.dr, self.data.drho, self.data.cutoff,
                b['fp'], b['dfp'], b['e'], b['w'], b['f'], b['h'], b['error'],
            )
            b['energy'] = b['e'].sum()
            b['virial'] = b['w'].sum()

        b['call'] = _eval
        if self.cuda_graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _eval()
            torch.cuda.current_stream().wait_stream(stream)
            b['graph'] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(b['graph']):
                _eval()
        self.graphs[key] = b
        return b

    @torch.no_grad()
    def evaluate(self, q, dq=None):
        x = self.support(q)
        dirs = 0 if dq is None else dq.shape[-1]
        b = self._buffers(x, dirs)
        b['x'].copy_(x)
        if dirs:
            b['dq'].copy_(dq.reshape(len(x), 3, dirs))
        if self.cuda_graph:
            b['graph'].replay()
        else:
            b['call']()
        return (
            b['energy'].clone(),
            b['f'].reshape(q.shape).to(q.dtype).clone(),
            b['virial'].clone(),
            b['h'].reshape(*q.shape, dirs).to(q.dtype).clone(),
        )

    def force(self, q):
        e, f, _, _ = self.evaluate(q)
        return e, f

    def force_tangent(self, q, dq):
        _, f, _, h = self.evaluate(q, dq)
        return f, h


class IsotropicNi(FastNi):
    """FastNi variant supporting isotropic box scaling inside LAMMPS NPT."""

    def support(self, q):
        x = q.detach().to(self.dtype).contiguous()
        rebuild = self.reference is None or not np.array_equal(self.reference_tags, self.current_tags)
        if not rebuild:
            ratio = self.box / self.reference_box
            disp = x - self.reference * ratio
            disp -= self.box * torch.round(disp / self.box)
            bound = ratio.min() * self.cutoff - 2.0 * disp.square().sum(-1).max().sqrt()
            rebuild = bool(bound <= self.data.cutoff + 1e-4)
        if rebuild:
            self._build(x)
            self.reference_box = self.box.clone()
            self.reference_tags = self.current_tags.copy()
        return x


class CapturedNVE:
    """CUDA-graph-captured GPU velocity-Verlet NVE with per-step dynamic Verlet rebuilds."""

    def __init__(self, model: FastNi, q, v, *, dt_ps=0.001, block_steps=100):
        self.model = model
        self.q = q.contiguous().clone()
        self.v = v.contiguous().clone()
        self.dt = float(dt_ps)
        self.block_steps = int(block_steps)
        self.box = model.box.clone()
        self.alpha = _CONV_ACCEL / model.data.mass
        x = model.support(q)
        n = len(x)
        self.x = x.clone()
        self.initial_reference = model.reference.clone()
        self.reference = self.initial_reference.clone()
        self.neighbors = model.neighbors.clone()
        self.count = model.count.clone()
        self.grid = (self.box / model.cutoff).floor().long().tolist()
        i32 = dict(device=q.device, dtype=torch.int32)
        cells = math.prod(self.grid)
        self.bin_counts = torch.empty(cells, **i32)
        self.bins = torch.empty(cells, 128, **i32)
        self.atom_cells = torch.empty(n, 3, **i32)
        self.error = torch.zeros(1, **i32)
        self.rebuild = torch.zeros(1, **i32)
        self.rebuild_count = torch.zeros(1, **i32)
        self.origin = torch.zeros(3, device=q.device, dtype=x.dtype)
        self.fp = torch.empty(n, device=q.device, dtype=x.dtype)
        self.empty = x.new_empty(0)
        self.e = torch.empty(n, device=q.device, dtype=torch.float64)
        self.w = torch.empty_like(self.e)
        self.f = torch.empty_like(x)
        self._evaluate()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._step()
        torch.cuda.current_stream().wait_stream(stream)
        self._restore(q, v)
        with torch.cuda.graph(self.graph):
            for _ in range(self.block_steps):
                self._step()
        self._restore(q, v)

    def _evaluate(self):
        m = self.model
        m.native.evaluate(
            self.x, self.empty, self.box, True, self.neighbors, self.count,
            m.rho, m.embed, m.pair, m.data.dr, m.data.drho, m.data.cutoff,
            self.fp, self.empty, self.e, self.w, self.f, self.empty, self.error,
        )

    def _step(self):
        m = self.model
        m.native.kick(self.q, self.v, self.f, self.x, self.dt, self.alpha, True)
        self.rebuild.zero_()
        m.native.dynamic_neighbors(
            self.x, self.reference, self.box, self.origin, *self.grid, m.atoms, m.cutoff, m.skin,
            self.bin_counts, self.bins, self.atom_cells, self.neighbors, self.count,
            self.rebuild, self.rebuild_count, self.error,
        )
        self._evaluate()
        m.native.kick(self.q, self.v, self.f, self.x, self.dt, self.alpha, False)

    def _restore(self, q, v):
        self.q.copy_(q)
        self.v.copy_(v)
        self.x.copy_(q)
        self.reference.copy_(self.initial_reference)
        self.neighbors.copy_(self.model.neighbors)
        self.count.copy_(self.model.count)
        self.error.zero_()
        self.rebuild_count.zero_()
        self._evaluate()

    def run(self, steps):
        for _ in range(steps // self.block_steps):
            self.graph.replay()
        return self.q.clone(), self.v.clone()

    def total_energy(self):
        return self.e.sum() + 0.5 * self.model.data.mass / _CONV_ACCEL * self.v.square().sum()


class FixedBoxFIRE:
    """CUDA-graph-captured LAMMPS external force callback for fast fixed-box FIRE relaxation."""

    def __init__(self, native, potential_file, *, dtype=torch.float32):
        self.native = native
        self.atoms = int(native.get_natoms())
        self.calls = 0
        self.tags = None
        low, high, *_ = native.extract_box()
        self.low = np.asarray(low)
        self.box = np.subtract(high, low)
        m = self.model = FastNi(potential_file, self.atoms, box=self.box, dtype=dtype)
        self.grid = (m.box / m.cutoff).floor().long().tolist()
        n, dev = self.atoms, m.device
        i32 = dict(device=dev, dtype=torch.int32)
        f32 = dict(device=dev, dtype=dtype)
        self.host_in = torch.empty(n * 3 + 1, dtype=torch.float64, pin_memory=True)
        self.input_array = self.host_in.numpy()
        self.device_in = self.host_in.to(dev)
        self.x = torch.zeros(n, 3, **f32)
        self.reference = torch.zeros_like(self.x)
        self.neighbors = torch.empty(n, 256, **i32)
        self.count = torch.empty(n, **i32)
        cells = math.prod(self.grid)
        self.bin_counts = torch.empty(cells, **i32)
        self.bins = torch.empty(cells, 128, **i32)
        self.atom_cells = torch.empty(n, 3, **i32)
        self.error = torch.zeros(1, **i32)
        self.rebuild = torch.zeros(1, **i32)
        self.rebuild_count = torch.zeros(1, **i32)
        self.origin = torch.zeros(3, **f32)
        self.fp = torch.empty(n, **f32)
        self.empty = torch.empty(0, **f32)
        self.f = torch.empty_like(self.x)
        self.e = torch.empty(n, device=dev, dtype=torch.float64)
        self.w = torch.empty_like(self.e)
        self.packed = torch.empty(n * 3 + 4, device=dev, dtype=torch.float64)
        self.host_out = torch.empty_like(self.packed, device='cpu', pin_memory=True)
        self.output_array = self.host_out.numpy()
        self.graph = None

    def _evaluate(self):
        m = self.model
        self.x.copy_(self.device_in[:-1].view(self.atoms, 3))
        self.error.zero_()
        d = self.x - self.reference
        d -= m.box * torch.round(d / m.box)
        bound = m.cutoff - 2.0 * d.square().sum(-1).max().sqrt()
        self.rebuild.copy_((bound <= m.data.cutoff + 1e-4) | (self.device_in[-1] != 0))
        m.native.dynamic_neighbors(
            self.x, self.reference, m.box, self.origin, *self.grid, m.atoms, m.cutoff, m.skin,
            self.bin_counts, self.bins, self.atom_cells, self.neighbors, self.count,
            self.rebuild, self.rebuild_count, self.error,
        )
        m.native.evaluate(
            self.x, self.empty, m.box, True, self.neighbors, self.count,
            m.rho, m.embed, m.pair, m.data.dr, m.data.drho, m.data.cutoff,
            self.fp, self.empty, self.e, self.w, self.f, self.empty, self.error,
        )
        self.packed[:-4].copy_(self.f.flatten())
        self.packed[-4].copy_(self.e.sum())
        self.packed[-3].copy_(self.w.sum())
        self.packed[-2:].copy_(torch.cat((self.error, self.rebuild_count)))

    @torch.no_grad()
    def __call__(self, caller, step, nlocal, tags, positions, forces):
        try:
            q = self.input_array[:-1].reshape(self.atoms, 3)
            np.subtract(positions, self.low, out=q)
            np.remainder(q, self.box, out=q)
            changed = self.tags is None or not np.array_equal(self.tags, tags)
            self.input_array[-1] = changed
            if changed:
                self.tags = np.array(tags, copy=True)
            self.device_in.copy_(self.host_in, non_blocking=True)
            if self.graph is None:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self._evaluate()
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self._evaluate()
                self.rebuild_count.zero_()
            self.graph.replay()
            self.host_out.copy_(self.packed, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            forces[:] = self.output_array[:-4].reshape(self.atoms, 3)
            self.native.fix_external_set_energy_global('gpu_eam', float(self.output_array[-4]))
            w = float(self.output_array[-3])
            self.native.fix_external_set_virial_global('gpu_eam', [w / 3.0] * 3 + [0.0, 0.0, 0.0])
            self.calls += 1
        except BaseException:
            traceback.print_exc()
            os._exit(72)


def install_gpu_npt(native, potential_file, *, dtype=torch.float32):
    """Attach an IsotropicNi GPU force/virial callback inside a LAMMPS instance."""
    native.commands_string(
        'pair_style zero 1.0\npair_coeff * *\n'
        'fix gpu_eam all external pf/callback 1 1\n'
        'fix_modify gpu_eam energy yes virial yes'
    )
    atoms = int(native.get_natoms())
    low, high, *_ = native.extract_box()
    model = IsotropicNi(potential_file, atoms, box=np.subtract(high, low), dtype=dtype)

    def _callback(caller, step, nlocal, tags, positions, forces):
        try:
            lo, hi, *_ = native.extract_box()
            box = np.subtract(hi, lo)
            q = torch.tensor(np.remainder(positions - lo, box), device=model.device, dtype=torch.float64)
            model.box.copy_(torch.as_tensor(box, device=model.device, dtype=model.dtype))
            model.current_tags = np.asarray(tags)
            energy, force, virial, _ = model.evaluate(q)
            forces[:] = force.cpu().numpy()
            native.fix_external_set_energy_global('gpu_eam', float(energy))
            native.fix_external_set_virial_global('gpu_eam', [float(virial) / 3.0] * 3 + [0.0, 0.0, 0.0])
        except BaseException:
            traceback.print_exc()
            os._exit(72)

    native.set_fix_external_callback('gpu_eam', _callback)
    return _callback
