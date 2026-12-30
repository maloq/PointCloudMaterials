"""FastEAM restarts, paired continuations and weighted branching."""
from dataclasses import dataclass
from typing import NamedTuple
import torch

from atomwm.neighbors import gather
from .model import _graphs
from .state import image
from .config import STEP_PS
from .objectives import Path, physical_path
from .state import CleanState, ProtocolControl, init_state_from_single, state_to_physical


@dataclass
class Branches:
    # Rows are origin-major, with one conditioning frame and k subsequent frames.
    path: Path
    valid: torch.Tensor
    mechanics: tuple | None
    errors: dict
    time_ps: torch.Tensor

    def endpoint(self):
        q, v, L = (x[:, -1] for x in self.path)
        return init_state_from_single(q*L, v, L)


class Pair(NamedTuple):
    state_a: CleanState
    state_b: CleanState
    tau_a: Path
    tau_b: Path
    valid: torch.Tensor


class Walker(NamedTuple):
    state: CleanState
    weight: float


def weighted_ensemble_step(md_pool, score_fn, *, splits=2, count=1):
    """Split the highest priority walkers. Subsequent MD calls must use fresh RNGs."""
    if splits < 1 or count < 0:
        raise ValueError("Invalid split budget")
    priority = sorted(range(len(md_pool)), key=lambda i: float(score_fn(md_pool[i][0])), reverse=True)
    chosen = set(priority[:count])
    children = []
    for i, (state, weight) in enumerate(md_pool):
        m = splits if i in chosen else 1
        children.extend(Walker(state, weight/m) for _ in range(m))
    return children


class FastEAMOracle:
    weighted_ensemble_step = staticmethod(weighted_ensemble_step)

    def __init__(self, material="Al", gpu=0, engine=None, *, min_box_A=13.5, min_pair_A=1.45):
        self.min_box_A, self.min_pair_A = min_box_A, min_pair_A
        if engine is None:
            from tools.md.fast_eam_gpu import FastEAMBatchedGPU
            engine = FastEAMBatchedGPU
        self.material, self.gpu, self.engine = material, gpu, engine

    @torch.no_grad()
    def branch_short(self, q_phys, v_phys, box_phys, protocol, steps_01ps, branches=2,
                     greybox=False, seed=0, types=None, material=None):
        if steps_01ps < 0 or branches < 1:
            raise ValueError("Invalid MD horizon or branch count")
        q = torch.as_tensor(q_phys)
        if not q.is_floating_point():
            q = q.float()
        b, n, _ = q.shape
        box = torch.as_tensor(box_phys, device=q.device).expand(b, 3)
        v = torch.as_tensor(v_phys, device=q.device).expand_as(q)
        finite = torch.isfinite(q).all((1, 2)) & torch.isfinite(v).all((1, 2)) & box.isfinite().all(1)
        ok = finite & (box.amin(1) > self.min_box_A)
        close = torch.zeros_like(ok)
        if n > 1 and self.min_pair_A > 0 and ok.any():
            lengths = box[ok, None]
            frac = (q[ok]/lengths).remainder(1)
            radius = self.min_pair_A/float(lengths.min())+1e-6
            capacity = min(16, n)
            while True:
                idx, overflow = _graphs.cell_list_radius_graph(frac, radius, capacity)
                delta = image(gather(frac, idx)-frac[:, :, None])*lengths[:, :, None]
                other = idx != torch.arange(n, device=q.device)[None, :, None]
                hit = (other & (delta.norm(dim=-1) < self.min_pair_A)).any((1, 2))
                if not overflow or hit.all():
                    break
                capacity = min(2*capacity, n)
            close[ok] = hit
        ok = ok & ~close

        def repeat(x):
            return torch.as_tensor(x, device=q.device).repeat_interleave(branches, 0).cpu().numpy()
        inputs = [repeat(x) for x in (q, v, box)]
        tags = None if types is None else repeat(torch.as_tensor(types).expand(b, n))
        size = b*branches
        controls = protocol._asdict() if isinstance(protocol, ProtocolControl) else dict(protocol)
        steps = round(STEP_PS/.001)
        ticks = torch.arange(steps_01ps+1, dtype=torch.float64)*steps
        data = [q.new_full((size, steps_01ps+1, *shape), float("nan"))
                for shape in ((n, 3), (n, 3), (3,))]
        mech = tuple(q.new_full(shape, float("nan")) for shape in
                     ((size, n, 3), (size,), (size, 3))) if greybox else None
        valid = torch.zeros(size, device=q.device, dtype=torch.bool)
        errors = {}
        for i in (~ok).nonzero().flatten().tolist():
            reason = (f"precheck close contact r_min < {self.min_pair_A:g}A" if close[i] else
                      f"precheck box <= {self.min_box_A:g}A" if finite[i] else "precheck nonfinite state")
            for j in range(branches):
                errors[i*branches+j] = reason

        def run(lo, hi):
            try:
                with self.engine(material or self.material, n, batches=hi-lo, device=self.gpu, seed=seed+lo) as md:
                    md.set_state(*(x[lo:hi] for x in inputs), None if tags is None else tags[lo:hi])
                    if greybox:
                        for dst, src in zip(mech, md.eval_forces(), strict=True):
                            dst[lo:hi] = torch.as_tensor(src, device=q.device)
                    for i in range(steps_01ps+1):
                        if i:
                            md.step_block(steps, dt=.001, ramp_offset=(i-1)*steps,
                                          total_ramp_steps=steps_01ps*steps, **controls)
                        if md.elapsed_steps != i*steps:
                            raise ValueError("MD clock discontinuity at a restart")
                        frame = md.get_state()
                        for dst, key in zip(data, ("q", "v", "box")):
                            dst[lo:hi, i] = torch.as_tensor(frame[key], device=q.device)
                    valid[lo:hi] = True
            except RuntimeError as err:
                if not any(k in str(err).lower() for k in
                           ("eam device error", "close contact", "close-contact", "too close",
                            "overlap", "pair distance")):
                    raise
                if hi-lo == 1:
                    errors[lo] = str(err)
                else:
                    mid = (lo+hi)//2
                    run(lo, mid)
                    run(mid, hi)

        # Preserve the row-to-seed mapping when skipping invalid origins.
        start = 0
        for stop in sorted(errors)+[size]:
            if stop > start:
                run(start, stop)
            start = stop+1
        good = torch.stack([x.reshape(size, -1).isfinite().all(1) for x in data+list(mech or ())]).all(0)
        good &= data[2].amin((1, 2)) > self.min_box_A
        rms = data[1].square().sum(-1).mean(-1).sqrt()
        initial = v.square().sum(-1).mean(1).sqrt().repeat_interleave(branches)
        good &= rms.amax(1) <= 4*initial.clamp_min(2.)
        if greybox:
            good &= mech[0].abs().amax((1, 2)) < 5e3
        for i in (valid & ~good).nonzero().flatten().tolist():
            errors[i] = "postcheck overlap energy/force spike"
        valid &= good
        return Branches(physical_path(*data), valid, mech, errors, ticks*.001)

    @torch.no_grad()
    def paired_continuation(self, state_prefix, model, protocol, b_steps=16, r_steps=64,
                            seed=0, *, z_law=None, null=False, material=None):
        """Use common restart seeds on both r-step suffixes. Null uses two independent MD prefixes."""
        s = state_prefix
        def simulate(x, k, offset):
            return self.branch_short(*state_to_physical(x), protocol, k, 1, seed=seed+offset, types=x.types,
                                     material=material)
        prefix = simulate(s, b_steps, 0)
        if not prefix.valid.any():
            empty = Path(*(x.new_full((len(x), r_steps, *x.shape[2:]), float("nan"))
                           for x in prefix.path))
            return Pair(s, s, empty, empty, prefix.valid)
        if not prefix.valid.all():
            # Keep invalid rows finite for batched graph operations. They remain excluded.
            keep = prefix.valid[:, None, None]
            s = CleanState(*(x if x is None or x.ndim < 3 else torch.where(
                keep, x, torch.ones_like(x) if key in ("length", "l_ref", "v_ref") else torch.zeros_like(x))
                for key, x in zip(s._fields, s)))
        def endpoint(branch):
            q, v, L = (x[:, -1] for x in branch.path)
            keep = branch.valid[:, None, None]
            return init_state_from_single(torch.where(keep, q*L, s.q*s.length),
                                          torch.where(keep, v, s.v*s.v_ref),
                                          torch.where(keep, L, s.length), s.types)
        a = endpoint(prefix)
        valid = prefix.valid
        if null:
            other = simulate(s, b_steps, 100003)
            b = endpoint(other)
            valid = valid & other.valid
        else:
            rng = torch.Generator(device=s.q.device).manual_seed(seed+100003)
            noise = torch.randn(b_steps, len(s.q), s.q.size(1)+1, model.noise_width,
                                device=s.q.device, dtype=s.q.dtype, generator=rng)
            active = CleanState(*(x[valid] if x is not None else None for x in s))
            code = z_law
            if code is not None and code.ndim == 2 and len(code) == len(valid):
                code = code[valid]
            end = active
            for end in model.rollout(active, b_steps, protocol, code, noise=noise[:, valid]):
                pass
            def restore(x, y):
                if x is None:
                    return None
                result = x.clone()
                result[valid] = y
                return result
            b = CleanState(*(restore(x, y) for x, y in zip(s, end)))
        left, right = simulate(a, r_steps, 200003), simulate(b, r_steps, 200003)
        return Pair(a, b, left.path.select((slice(None), slice(1, None))),
                    right.path.select((slice(None), slice(1, None))), valid & left.valid & right.valid)
