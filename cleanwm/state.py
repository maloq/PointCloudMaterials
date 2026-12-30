"""Cubic physical input frames in angstrom and ps. Internal positions are fractional."""
from typing import NamedTuple
import torch
from torch import Tensor

from .config import STEP_PS


class CleanState(NamedTuple):
    q: Tensor
    v: Tensor
    d: Tensor
    m: Tensor
    length: Tensor
    dl: Tensor
    dl_ema: Tensor
    v_ref: Tensor
    l_ref: Tensor
    types: Tensor | None = None

    def detach(self):
        return CleanState(*(x.detach() if x is not None else None for x in self))


class ProtocolControl(NamedTuple):
    mode: int = 2
    temp_start: float = 476.
    temp_end: float | None = None
    tau_t: float = .1
    p_target: float = 0.
    tau_p: float = .5
    compressibility: float = 3e-6

    def features(self, batch, device=None, dtype=torch.float32):
        def field(x):
            return torch.as_tensor(x, device=device, dtype=dtype).reshape(-1).expand(batch)

        def log_positive(x):
            return torch.where(x > 0, x.clamp_min(1e-30).log(), 0.)

        mode = field(self.mode)
        start = field(self.temp_start)
        end = start if self.temp_end is None else field(self.temp_end)
        ramp = torch.where((start > 0) & (end > 0), log_positive(end)-log_positive(start), 0.)
        return torch.stack((mode == 0, mode == 1, mode == 2, log_positive(end/300), ramp,
                            torch.asinh(field(self.p_target)/1e4), -log_positive(field(self.tau_t)/STEP_PS),
                            -log_positive(field(self.tau_p)/STEP_PS),
                            log_positive(field(self.compressibility)*1e6)), -1)


def protocol_features(protocol, q):
    if isinstance(protocol, Tensor):
        return protocol.to(q).expand(len(q), 9)
    if isinstance(protocol, dict):
        protocol = ProtocolControl(**protocol)
    return (protocol or ProtocolControl()).features(len(q), q.device, q.dtype)


def image(x):
    return x - x.round()


def side(box, q, *, validate=False):
    """Broadcast scalar, [...,3] or [...,1,1] cubic sides over leading frame axes."""
    x = torch.as_tensor(box, device=q.device, dtype=q.dtype)
    if x.shape == q.shape[:-2]:
        x = x[..., None]
    if x.ndim == q.ndim:
        x = x.squeeze(-2)
    if q.ndim == 4 and x.ndim == 2 and x.size(0) == len(q):
        x = x[:, None]
    x = x.expand(*q.shape[:-2], 3)
    if validate and not torch.allclose(x, x[..., :1].expand_as(x)):
        raise ValueError("Only cubic boxes are supported")
    return x[..., None, :1]


def compute_step_increments(q0, v_phys0, L0, q1, v_phys1, L1):
    """q0 and q1 are fractional. Each move must lie in the minimum-image chart."""
    old, new = side(L0, q0), side(L1, q1)
    return new * image(q1-q0), v_phys1-v_phys0, (new/old).log()


def reconstruct_step(q, v_phys, length, dx, dv, dl):
    new = side(length, q)*dl.exp()
    return (q+dx/new).remainder(1), v_phys+dv, new


def state_to_physical(state):
    return state.q*state.length, state.v*state.v_ref, state.length[:, 0].expand(-1, 3)


def init_state_from_frames(q_phys, v_phys, box, types=None):
    if q_phys.ndim != 4 or q_phys.shape != v_phys.shape or q_phys.shape[-1] != 3:
        raise ValueError("Expected [batch,time,atoms,3] physical frames")
    b, t, n, _ = q_phys.shape
    if t not in (1, 17):
        raise ValueError("Provide either one frame or a 17-frame prefix")
    L = side(box, q_phys, validate=True)
    if not ((L > 0) & L.isfinite()).all():
        raise ValueError("Invalid box length")
    q = (q_phys/L).remainder(1)
    ref = v_phys[:, 0].square().mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    dl = avg = L[:, 0]*0
    d = torch.zeros_like(q[:, 0])
    if t > 1:
        dx, _, changes = compute_step_increments(q[:, :-1], v_phys[:, :-1], L[:, :-1],
                                                 q[:, 1:], v_phys[:, 1:], L[:, 1:])
        d = dx[:, -1]/(ref*STEP_PS)
        for dl in changes.unbind(1):
            avg = avg.lerp(dl, .1)
    tags = None if types is None else torch.as_tensor(types, device=q.device, dtype=torch.int32).expand(b, n)
    return CleanState(q[:, -1], v_phys[:, -1]/ref, d, q.new_zeros(b, n, 64),
                      L[:, -1], dl, avg, ref, L[:, 0], tags)


def init_state_from_single(q_phys, v_phys, box, types=None):
    L = side(box, q_phys, validate=True)
    return init_state_from_frames(q_phys[:, None], v_phys[:, None], L[:, None], types)
