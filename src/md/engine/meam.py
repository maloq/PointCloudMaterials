"""Differentiable 2NN MEAM GPU/PyTorch engine (Lee2003 Al defaults, config-overridable).

Provides exact analytic forces, force-Jacobian tangents (HVPs), diagonal virials
for isotropic LAMMPS NPT, and a compact float64 BAOAB/NVE integrator.
"""
from __future__ import annotations

import functools
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.md.trajectory import Frame, TrajectoryWriter

LEE2003_AL: dict[str, Any] = {
    "rc": 4.5,
    "delr": 0.1,
    "re": 2.86,
    "ec": 3.36,
    "embed": 1.16,
    "alpha": 4.68559768,
    "cmin": 0.49,
    "cmax": 2.80,
    "beta": (3.2, 2.6, 6.0, 2.6),
    "t": (3.05, 0.51, 7.75),
    "mass_amu": 26.9815,
}

# Constants kept for direct compatibility with the CUDA screening kernel (Lee2003 Al).
RC, DELR, RE, EC, EMBED = 4.5, 0.1, 2.86, 3.36, 1.16
ALPHA, CMIN, CMAX = 4.68559768, 0.49, 2.80
EBOUND = CMAX**2 / (4.0 * (CMAX - 1.0))
DR = 1.1 * RC / 1000.0


@functools.lru_cache(maxsize=1)
def _meam_extension():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("meam_topology.cu")
    tag = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    return load(
        f"pcm_meam_topology_{tag}",
        [str(source)],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=False,
    )


def meam_cutoff(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return (x * (4.0 + x * (-6.0 + x * (4.0 - x)))).square()


def build_pair_table(params: dict[str, Any] | None = None) -> tuple[np.ndarray, float, float]:
    """Build the 1000-point 2NN cubic spline pair table and reference density."""
    p = {**LEE2003_AL, **(params or {})}
    rc, re, ec, embed, alpha = p["rc"], p["re"], p["ec"], p["embed"], p["alpha"]
    cmin, cmax, beta0 = p["cmin"], p["cmax"], p["beta"][0]
    dr = 1.1 * rc / 1000.0
    ratio = math.sqrt(2.0)
    c = 4.0 / (ratio * ratio) - 1.0
    screening = (1.0 - (1.0 - (c - cmin) / (cmax - cmin)) ** 4) ** 8
    rho_ref = 12.0 + 6.0 * screening * math.exp(-beta0 * (ratio - 1.0))

    def phi(r: float) -> float:
        density = 12.0 * math.exp(-beta0 * (r / re - 1.0)) + 6.0 * screening * math.exp(
            -beta0 * (ratio * r / re - 1.0)
        )
        if density <= 1e-14 or r == 0.0:
            return 0.0
        rhobar = density / rho_ref
        emb = embed * ec * rhobar * math.log(rhobar)
        astar = alpha * (r / re - 1.0)
        rose = -ec * (1.0 + astar + 0.05 * astar**3) * math.exp(-astar)
        return (rose - emb) / 6.0

    values = np.empty(1000, dtype=np.float64)
    b2 = -screening / 2.0
    for j in range(1000):
        r = j * dr
        values[j] = phi(r)
        for n in range(1, 11):
            term = (b2**n) * phi(r * (ratio**n))
            if abs(term) < 1e-20:
                break
            values[j] += term

    slope = np.zeros_like(values)
    slope[0] = values[1] - values[0]
    slope[1] = 0.5 * (values[2] - values[0])
    slope[-2] = 0.5 * (values[-1] - values[-3])
    slope[2:-2] = ((values[:-4] - values[4:]) + 8.0 * (values[3:-1] - values[1:-3])) / 12.0
    quadratic = np.zeros_like(values)
    cubic = np.zeros_like(values)
    quadratic[:-1] = 3.0 * np.diff(values) - 2.0 * slope[:-1] - slope[1:]
    cubic[:-1] = slope[:-1] + slope[1:] - 2.0 * np.diff(values)
    return np.stack([values, slope, quadratic, cubic], -1), rho_ref, dr


def meam_energy(model: Lee2003Al, q: torch.Tensor, support, strain: torch.Tensor | None = None) -> torch.Tensor:
    i, j, pair, k = support
    x = q.reshape(-1, 3).to(model.table.dtype)

    def delta(d: torch.Tensor) -> torch.Tensor:
        if model.periodic_box is not None:
            d = d - model.periodic_box * torch.round(d / model.periodic_box)
        return d if strain is None else d * strain

    vector = delta(x[j] - x[i])
    r2 = vector.square().sum(-1)
    r = r2.sqrt()
    ik2 = delta(x[k] - x[i[pair]]).square().sum(-1)
    jk2 = delta(x[k] - x[j[pair]]).square().sum(-1)
    a = 1.0 - ((ik2 - jk2) / r2[pair]).square()
    c = (2.0 * (ik2 + jk2) / r2[pair] + a - 2.0) / a
    partial = meam_cutoff((c - model.cmin) / (model.cmax - model.cmin))
    positive = partial > 0
    log_screen = r.new_zeros(i.shape[0]).index_add(0, pair, torch.where(positive, partial, 1.0).log())
    blocked = r.new_zeros(i.shape[0]).index_add(0, pair, (~positive).to(r.dtype))
    screen = log_screen.exp() * (blocked == 0).to(r.dtype) * meam_cutoff((model.rc - r) / model.delr)

    radial = torch.exp(-(r[:, None] / model.re - 1.0) * model.beta) * screen[:, None]
    unit = vector / r[:, None]
    u, v, w = unit.unbind(-1)
    order2 = torch.stack([u * u, u * v, u * w, v * v, v * w, w * w], -1)
    order3 = torch.stack(
        [u * u * u, u * u * v, u * u * w, u * v * v, u * v * w, u * w * w, v * v * v, v * v * w, v * w * w, w * w * w],
        -1,
    )
    contributions = torch.cat(
        [
            radial[:, :1],
            radial[:, 1:2] * unit,
            radial[:, 2:3],
            radial[:, 2:3] * order2,
            radial[:, 3:4] * unit,
            radial[:, 3:4] * order3,
        ],
        -1,
    )
    density = x.new_zeros(len(x), 24).index_add(0, i, contributions).index_add(0, j, contributions * model.parity)
    rho0 = density[:, 0]
    rho1 = density[:, 1:4].square().sum(-1)
    rho2 = (density[:, 5:11].square() * model.v2).sum(-1) - density[:, 4].square() / 3.0
    rho3 = (density[:, 14:24].square() * model.v3).sum(-1) - 0.6 * density[:, 11:14].square().sum(-1)
    gamma = (torch.stack([rho1, rho2, rho3], -1) * model.weights).sum(-1) / torch.where(rho0 > 0, rho0.square(), 1.0)
    rhobar = rho0 * (2.0 * torch.sigmoid(gamma)) / model.rho_ref
    embedding = model.embed * model.ec * rhobar * torch.where(rhobar > 0, rhobar, 1.0).log()

    coordinate = r / model.dr
    index = coordinate.detach().long().clamp_max(998)
    fraction = (coordinate - index).clamp_max(1.0)
    coeff = model.table[index]
    pair_energy = ((coeff[:, 3] * fraction + coeff[:, 2]) * fraction + coeff[:, 1]) * fraction + coeff[:, 0]
    return embedding.sum(dtype=torch.float64) + (pair_energy * screen).sum(dtype=torch.float64)


class Lee2003Al(nn.Module):
    """Pure-PyTorch differentiable 2NN MEAM potential (CPU or CUDA)."""

    def __init__(
        self,
        atoms: int,
        *,
        box=None,
        device: str = "cuda",
        dtype: torch.dtype = torch.float64,
        skin: float = 0.6,
        params: dict[str, Any] | None = None,
    ):
        super().__init__()
        p = {**LEE2003_AL, **(params or {})}
        self.atoms = int(atoms)
        self.skin = float(skin)
        self.rc, self.delr, self.re = float(p["rc"]), float(p["delr"]), float(p["re"])
        self.ec, self.embed = float(p["ec"]), float(p["embed"])
        self.cmin, self.cmax = float(p["cmin"]), float(p["cmax"])
        self.ebound = self.cmax**2 / (4.0 * (self.cmax - 1.0))
        table, self.rho_ref, self.dr = build_pair_table(p)

        for name, value in {
            "table": table,
            "beta": p["beta"],
            "weights": p["t"],
            "v2": [1, 2, 2, 1, 2, 1],
            "v3": [1, 3, 3, 3, 6, 3, 1, 3, 3, 1],
            "parity": [1] + [-1] * 3 + [1] * 7 + [-1] * 13,
        }.items():
            self.register_buffer(name, torch.as_tensor(value, device=device, dtype=dtype))
        self.register_buffer(
            "periodic_box",
            None if box is None else torch.as_tensor(box, device=device, dtype=dtype),
        )
        self.reference = None
        self.rebuilds = 0

    @torch.no_grad()
    def support(self, q: torch.Tensor):
        batch = 1 if q.ndim == 2 and q.shape[1] == 3 else len(q)
        x = q.reshape(batch, self.atoms, 3).to(self.table.dtype)
        cutoff = self.rc * math.sqrt(self.ebound) + self.skin
        if (
            self.reference is None
            or self.reference.shape != x.shape
            or bool(2.0 * (x - self.reference).norm(dim=-1).max() >= self.skin)
        ):
            chunks = []
            for start in range(0, self.atoms, 256):
                diff = x[:, start : start + 256, None] - x[:, None]
                if self.periodic_box is not None:
                    diff = diff - self.periodic_box * torch.round(diff / self.periodic_box)
                d2 = diff.square().sum(-1)
                b, i, j = ((d2 < cutoff**2) & (d2 > 0)).nonzero(as_tuple=True)
                chunks.append(torch.stack([b * self.atoms + i + start, b * self.atoms + j]))
            all_i, all_j = torch.cat(chunks, 1)
            order = torch.argsort(all_i, stable=True)
            all_i, all_j = all_i[order], all_j[order]
            counts = torch.bincount(all_i, minlength=batch * self.atoms)
            width = int(counts.max())
            starts = counts.cumsum(0) - counts
            slots = torch.arange(len(all_i), device=x.device) - starts[all_i]
            neighbors = torch.full((batch * self.atoms, width), -1, device=x.device, dtype=torch.long)
            neighbors[all_i, slots] = all_j
            half = all_i < all_j
            self.pair_i, self.pair_j = all_i[half], all_j[half]
            self.neighbors = neighbors
            self.reference = x.clone()
            self.rebuilds += 1

        flat = x.flatten(0, 1)
        i, j = self.pair_i, self.pair_j

        def delta(d: torch.Tensor) -> torch.Tensor:
            return d if self.periodic_box is None else d - self.periodic_box * torch.round(d / self.periodic_box)

        d2 = delta(flat[j] - flat[i]).square().sum(-1)
        inside = d2 < self.rc**2
        i, j, d2 = i[inside], j[inside], d2[inside]
        k = self.neighbors[i]
        ik2 = delta(flat[k.clamp_min(0)] - flat[i, None]).square().sum(-1)
        jk2 = delta(flat[k.clamp_min(0)] - flat[j, None]).square().sum(-1)
        a = 1.0 - ((ik2 - jk2) / d2[:, None]).square()
        valid = (
            (k >= 0)
            & (k != j[:, None])
            & (a > 0)
            & (ik2 <= self.ebound * d2[:, None])
            & (jk2 <= self.ebound * d2[:, None])
        )
        c = (2.0 * (ik2 + jk2) / d2[:, None] + a - 2.0) / torch.where(valid, a, 1.0)
        alive = ~(valid & (c <= self.cmin)).any(-1)
        i, j, k, c, valid = i[alive], j[alive], k[alive], c[alive], valid[alive]
        pair, slot = (valid & (c > self.cmin) & (c < self.cmax)).nonzero(as_tuple=True)
        return i, j, pair, k[pair, slot]

    def energy_with_support(self, q: torch.Tensor, support) -> torch.Tensor:
        return meam_energy(self, q, support)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return self.energy_with_support(q, self.support(q))


class MeamTopology:
    """CUDA cell-list and screening support builder for FastAl."""

    def __init__(self, atoms: int, skin: float, box: torch.Tensor | None):
        self.atoms = atoms
        self.skin = skin
        self.box = box
        self.cutoff = RC * math.sqrt(EBOUND) + skin
        self.reference = None
        self.rebuilds = 0
        self.native = _meam_extension()

    @torch.no_grad()
    def __call__(self, q: torch.Tensor):
        x = q.detach().reshape(-1, 3).contiguous()
        if self.reference is None or self.reference.shape != x.shape:
            rebuild = True
        else:
            d = x - self.reference
            if self.box is not None:
                d = d - self.box * torch.round(d / self.box)
            rebuild = bool(2.0 * d.norm(dim=-1).max() >= self.skin)
        if rebuild:
            self.build(x)
        self.counts.zero_()
        self.native.screening(
            x,
            self.length,
            self.box is not None,
            self.neighbors,
            self.nneigh,
            self.pair_i,
            self.pair_j,
            self.npairs,
            self.out_i,
            self.out_j,
            self.out_pair,
            self.out_k,
            self.counts,
        )
        pairs, triplets, error = self.counts.tolist()
        if error:
            raise RuntimeError(f"MEAM screening capacity exceeded: pairs={pairs}, triplets={triplets}")
        return self.out_i[:pairs], self.out_j[:pairs], self.out_pair[:triplets], self.out_k[:triplets]

    def build(self, x: torch.Tensor) -> None:
        batches = len(x) // self.atoms
        if self.box is not None:
            origin = torch.zeros(3, device=x.device, dtype=x.dtype)
            length = self.box.to(x)
            grid = (length / self.cutoff).floor().long().tolist()
        else:
            origin = x.amin(0) - self.skin
            extent = x.amax(0) - origin + self.skin
            grid = (extent / self.cutoff).floor().long().add(1).tolist()
            length = torch.ones(3, device=x.device, dtype=x.dtype)
        integer = dict(device=x.device, dtype=torch.int32)
        index = dict(device=x.device, dtype=torch.int64)
        cells = math.prod(grid) * batches
        bin_counts = torch.zeros(cells, **integer)
        bins = torch.empty(cells, 128, **integer)
        atom_cells = torch.empty(len(x), 3, **integer)
        self.neighbors = torch.empty(len(x), 128, **integer)
        self.nneigh = torch.empty(len(x), **integer)
        capacity = len(x) * 64
        self.pair_i = torch.empty(capacity, **integer)
        self.pair_j = torch.empty(capacity, **integer)
        pair_count = torch.zeros(1, **integer)
        error = torch.zeros(1, **integer)
        self.native.build_neighbors(
            x,
            origin,
            length,
            *grid,
            self.atoms,
            self.cutoff,
            self.box is not None,
            bin_counts,
            bins,
            atom_cells,
            self.neighbors,
            self.nneigh,
            self.pair_i,
            self.pair_j,
            pair_count,
            error,
        )
        if int(error):
            raise RuntimeError(f"MEAM neighbor capacity error {int(error)}")
        self.npairs = int(pair_count)
        self.out_i = torch.empty(capacity, **index)
        self.out_j = torch.empty(capacity, **index)
        self.out_pair = torch.empty(capacity * 8, **index)
        self.out_k = torch.empty(capacity * 8, **index)
        self.counts = torch.zeros(3, **integer)
        self.length = length
        self.reference = x.clone()
        self.rebuilds += 1


class FastAl(Lee2003Al):
    """CUDA-accelerated Lee2003 Al MEAM with compiled analytic forces & HVPs."""

    def __init__(
        self,
        atoms: int,
        *,
        box=None,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        skin: float = 0.6,
        compile_grad: bool = True,
        compile_tangents: bool = False,
        params: dict[str, Any] | None = None,
    ):
        super().__init__(atoms, box=box, device=device, dtype=dtype, skin=skin, params=params)
        self.topology = MeamTopology(self.atoms, self.skin, self.periodic_box)
        self.gradient = torch.func.grad_and_value(self.energy_with_support)
        self.compiled_gradient = (
            torch.compile(self.gradient, dynamic=True, fullgraph=True) if compile_grad else self.gradient
        )
        self.compiled_tangent = (
            torch.compile(self._force_tangent, dynamic=True, fullgraph=True)
            if compile_tangents
            else self._force_tangent
        )

    def support(self, q: torch.Tensor):
        return self.topology(q.to(self.table.dtype))

    def force(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grad, e = self.compiled_gradient(q, self.support(q))
        return e.detach(), -grad.detach()

    def _force_tangent(self, q: torch.Tensor, dq: torch.Tensor, support):
        def force_fn(x):
            return -self.gradient(x, support)[0]

        val, pullback = torch.func.vjp(force_fn, q)
        cols = [pullback(dq[..., j].contiguous())[0] for j in range(dq.shape[-1])]
        tangent = torch.stack(cols, -1) if cols else q.new_empty(*q.shape, 0)
        return val, tangent

    def force_tangent(self, q: torch.Tensor, dq: torch.Tensor):
        f, h = self.compiled_tangent(q, dq, self.support(q))
        return f.detach(), h.detach()

    def virial_trace(self, q: torch.Tensor) -> torch.Tensor:
        scale = q.new_ones((), requires_grad=True)
        e = meam_energy(self, q, self.support(q), scale)
        return -torch.autograd.grad(e, scale)[0].detach()


class IsotropicAl(FastAl):
    """FastAl with analytic normal-strain virials for isotropic LAMMPS NPT."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.normal_strain = torch.ones(3, device=self.table.device, dtype=self.table.dtype)
        self.compiled_stress = torch.compile(
            torch.func.grad_and_value(self.strained_energy, argnums=(0, 1)),
            dynamic=True,
            fullgraph=True,
        )

    def strained_energy(self, q: torch.Tensor, strain: torch.Tensor, support):
        return meam_energy(self, q, support, strain)

    def force_normal_virial(self, q: torch.Tensor, box):
        self.periodic_box.copy_(torch.as_tensor(box, device=q.device, dtype=self.table.dtype))
        self.topology.reference = None
        (grad, stress), val = self.compiled_stress(q, self.normal_strain, self.support(q))
        return val.detach(), -grad.detach(), -stress.detach()


def install_gpu_meam_npt(
    native,
    *,
    dtype: torch.dtype = torch.float32,
    params: dict[str, Any] | None = None,
    fix_name: str = "gpu_meam",
):
    """Attach CUDA IsotropicAl forces and diagonal virials to a LAMMPS instance."""
    native.commands_string(
        f"pair_style zero 1.0\npair_coeff * *\n"
        f"fix {fix_name} all external pf/callback 1 1\n"
        f"fix_modify {fix_name} energy yes virial yes"
    )
    atoms = int(native.get_natoms())
    low, high, *_ = native.extract_box()
    model = IsotropicAl(atoms, box=np.subtract(high, low), dtype=dtype, params=params)

    def callback(_caller, _step, _nlocal, _tags, positions, forces):
        lo, hi, *_ = native.extract_box()
        box = np.subtract(hi, lo)
        q = torch.as_tensor(np.remainder(positions - lo, box), device="cuda", dtype=torch.float64)
        value, force, normal = model.force_normal_virial(q, box)
        forces[:] = force.cpu().numpy()
        native.fix_external_set_energy_global(fix_name, float(value))
        native.fix_external_set_virial_global(fix_name, normal.tolist() + [0.0, 0.0, 0.0])

    native.set_fix_external_callback(fix_name, callback)
    return model, callback


def run_meam_md(
    positions: np.ndarray,
    box: np.ndarray,
    *,
    steps: int,
    dt_fs: float = 2.0,
    temperature_K: float = 450.0,
    friction_fs: float = 500.0,
    sample_every: int = 50,
    nve: bool = False,
    seed: int = 0,
    force_dtype: str = "float32",
    output_dir: str | Path | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run float64 BAOAB Langevin (or NVE) MD with FastAl CUDA MEAM."""
    from ase import units

    p = {**LEE2003_AL, **(params or {})}
    mass = float(p["mass_amu"])
    q0 = np.asarray(positions, dtype=np.float64)
    box_arr = np.asarray(box, dtype=np.float64)
    n_atoms = len(q0)
    kbt = units.kB * float(temperature_K)
    dt = float(dt_fs) * units.fs

    rng = np.random.default_rng(seed)
    mom = rng.standard_normal(q0.shape) * math.sqrt(mass * kbt)
    mom -= mom.mean(0)

    potential = FastAl(
        n_atoms,
        box=box_arr,
        dtype=getattr(torch, force_dtype),
        params=p,
    )
    x = torch.tensor(q0, device="cuda", dtype=torch.float64)
    momentum = torch.tensor(mom, device="cuda", dtype=torch.float64)
    e, force = potential.force(x)

    decay = 1.0 if nve else math.exp(-dt_fs / friction_fs)
    noise_scale = math.sqrt(mass * kbt * (1.0 - decay * decay))
    writer = TrajectoryWriter(output_dir) if output_dir is not None else None
    thermo: list[dict[str, float]] = []
    saved_frames: list[np.ndarray] = []

    for step in range(steps + 1):
        if step > 0:
            momentum = momentum + 0.5 * dt * force
            x = x + 0.5 * dt * momentum / mass
            if not nve:
                noise = torch.as_tensor(rng.standard_normal(q0.shape) * noise_scale, device="cuda")
                momentum = decay * momentum + noise
            x = x + 0.5 * dt * momentum / mass
            e, force = potential.force(x)
            momentum = momentum + 0.5 * dt * force
        if step % sample_every == 0:
            q_np = np.remainder(x.cpu().numpy(), box_arr)
            p_np = momentum.cpu().numpy()
            ke = float((p_np * p_np).sum() / (2.0 * mass))
            pe = float(e)
            centered = p_np - p_np.mean(0)
            temp = float((centered * centered).sum() / (mass * (3 * n_atoms - 3) * units.kB))
            thermo.append(
                {
                    "step": float(step),
                    "time_ps": step * dt_fs / 1000.0,
                    "pe_per_atom": pe / n_atoms,
                    "ke_per_atom": ke / n_atoms,
                    "temp_K": temp,
                }
            )
            if writer is not None:
                writer.append(Frame(positions=q_np, box=box_arr, timestep=step))
            else:
                saved_frames.append(q_np.astype(np.float32))

    if writer is not None:
        writer.finish(metadata={"engine": "FastAl", "nve": nve, "temperature_K": temperature_K, "dt_fs": dt_fs})
    return {
        "thermo": thermo,
        "positions": np.stack(saved_frames) if saved_frames else None,
        "final_positions": x.cpu().numpy(),
        "final_momenta": momentum.cpu().numpy(),
    }
