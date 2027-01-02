"""Cubic frame and protocol conventions. The external clock is always in ps."""
from dataclasses import dataclass
from typing import NamedTuple
import torch
from torch import Tensor

STEP_PS = 0.1


def grid_cells(n_atoms, atoms_per_cell=4.0):
    return max(4, int(round((n_atoms/atoms_per_cell)**(1/3))))


@dataclass(frozen=True)
class PhaseConfig:
    history_frames: int = 17
    max_h: int = 6
    substeps: int = 10
    cutoff: float = 2.05
    skin: float = .30
    skin_rebuild: int = 3
    max_neighbors: int = 80
    amp_bf16: bool = True
    hidden: int = 96
    use_memory: bool = True
    multi_law: bool = False
    z_law_dim: int = 24
    rank: int = 4
    code_step: float = .05
    z_max: float = 2.
    mod_gain: float = 1.
    atoms_per_cell: float = 4.
    law_l1: float = 1e-3

    def __post_init__(self):
        if not (self.mod_gain > 0 and self.atoms_per_cell > 0 and self.law_l1 >= 0):
            raise ValueError("Expected positive gain and cell occupancy and nonnegative code penalty")
        if self.cutoff <= .22 or self.skin < 0 or min(
                self.substeps, self.skin_rebuild, self.history_frames, self.max_h, self.hidden,
                self.max_neighbors, self.z_law_dim, self.rank, self.code_step, self.z_max) <= 0:
            raise ValueError("Invalid dimensions, cutoff or code scale")

    @property
    def noise_width(self):
        return 6  # Two local xyz kicks. The last row holds both baths and the box.

    def timing(self, steps):
        return dict(step_ps=STEP_PS, operator_step_ps=STEP_PS, history_frames=self.history_frames,
                    history_steps=self.history_frames-1, history_ps=(self.history_frames-1)*STEP_PS,
                    forecast_frames=steps, forecast_steps=steps, forecast_ps=steps*STEP_PS,
                    substeps=self.substeps, substep_ps=STEP_PS/self.substeps)


class ProtocolControl(NamedTuple):
    mode: int = 2
    temp_start: float = 1.
    temp_end: float | None = None
    tau_t: float = .1
    p_target: float = 0.
    tau_p: float = .5
    compressibility: float = 1e-6

    def features(self, batch, device=None, dtype=torch.float32):
        """Transport both temperatures intact until the prefix reference is known."""
        def field(x):
            if isinstance(x, (int, float)):
                return torch.full((batch,), x, device=device, dtype=dtype)
            return torch.as_tensor(x, device=device, dtype=dtype).reshape(-1).expand(batch)

        mode = field(self.mode)
        start = field(self.temp_start).clamp_min(1e-12)
        end = start if self.temp_end is None else field(self.temp_end).clamp_min(1e-12)
        return torch.stack((mode == 0, mode == 1, mode == 2, end, start,
                            field(self.p_target).asinh(), (field(self.tau_t).clamp_min(1e-9)/STEP_PS).log(),
                            (field(self.tau_p).clamp_min(1e-9)/STEP_PS).log(),
                            field(self.compressibility).clamp_min(1e-12).log()), -1)


def controls(protocol, q, t_ref=1.):
    if isinstance(protocol, Tensor):
        return protocol.to(q).expand(len(q), 9)
    if isinstance(protocol, dict):
        protocol = ProtocolControl(**protocol)
    return (protocol or ProtocolControl(temp_start=t_ref)).features(len(q), q.device, q.dtype)


def relative_controls(p, t_ref):
    end = p[:, 3:4]
    return torch.cat((p[:, :3], (end/t_ref).log(), (end/p[:, 4:5]).log(), p[:, 5:8]), -1)


class PhaseState(NamedTuple):
    q: Tensor  # unit torus storage, local coordinates in units of L / N**(1/3)
    v: Tensor  # units of prefix component RMS
    length: Tensor
    v_ref: Tensor
    l_ref: Tensor
    t_ref: Tensor  # [batch, 1] prefix temperature, fixed across interventions
    m: Tensor  # [batch, particles, 28] invariant scalars followed by four polar vectors
    dl: Tensor
    force_scale: Tensor  # external conversion from physical acceleration to force
    types: Tensor | None = None

    def select(self, index):
        return PhaseState(*(None if x is None else x[index] for x in self))

    def detach(self):
        return PhaseState(*(None if x is None else x.detach() for x in self))


def box_sides(box, q):
    x = torch.as_tensor(box, device=q.device, dtype=q.dtype)
    if x.ndim == q.ndim:
        x = x.squeeze(-2)
    if x.shape == q.shape[:-2]:
        x = x[..., None]
    if q.ndim == 4 and x.ndim == 2 and len(x) == len(q):
        x = x[:, None]
    return x.expand(*q.shape[:-2], 3)


def side(box, q):
    x = box_sides(box, q)
    if not torch.allclose(x, x[..., :1].expand_as(x)) or not ((x > 0) & x.isfinite()).all():
        raise ValueError("Expected finite positive cubic boxes")
    return x[..., None, :1]


def state_to_physical(s):
    return s.q*s.length, s.v*s.v_ref, s.length[:, 0].expand(-1, 3)
