"""Short physical restarts. Rows are ordered by parent, then replica."""
from typing import NamedTuple
import torch

from .config import STEP_PS, PhaseState, box_sides, state_to_physical
from .graph import cell_list, gather
from .objectives import Path, physical_path


class Branches(NamedTuple):
    path: Path
    valid: torch.Tensor
    mechanics: tuple | None
    errors: dict
    time_ps: torch.Tensor


class Pair(NamedTuple):
    state_a: PhaseState
    state_b: PhaseState
    tau_a: Path
    tau_b: Path
    valid: torch.Tensor


def _restart_errors(q, v, box, replicas):
    """Check each parent once, before duplicating its state for the native engine."""
    bad_box = ~(box.isfinite() & (box > 8.) & (box == box[:, :1])).all(1)
    bad_state = ~(q.isfinite() & v.isfinite()).all((1, 2))
    eligible = ~(bad_box | bad_state)
    close = torch.zeros_like(eligible)
    if q.size(1) > 1 and eligible.any():
        x, length = q[eligible], box[eligible, None]
        # A lower bound in reduced units keeps the bin count <= N in dilute boxes.
        radius = max(1., 1.36*q.size(1)**(1/3)/float(length.min()))
        idx = cell_list(x/length, radius, 1)
        delta = gather(x, idx).squeeze(2)-x
        dr = delta-length*(delta/length).round()
        other = idx[..., 0] != torch.arange(q.size(1), device=q.device)
        close[eligible] = (other & (dr.norm(dim=-1) < 1.35)).any(1)
    # Transfer all guard results together, including for large failed batches.
    reasons = ("", "nonfinite initial state", "invalid cubic box or side <= 8.0 A", "close contact r_min < 1.35 A")
    codes = torch.where(close, 3, torch.where(bad_box, 2, bad_state.long()))
    return {i: reasons[c] for i, c in enumerate(codes.repeat_interleave(replicas).tolist()) if c}


class FastEAMOracle:
    def __init__(self, material=None, gpu=0, engine=None):
        if engine is None:
            from tools.md.fast_eam_gpu import FastEAMBatchedGPU
            engine = FastEAMBatchedGPU
        self.material, self.gpu, self.engine = material, gpu, engine

    @torch.no_grad()
    def branch_short(self, q_phys, v_phys, box_phys, protocol, steps_01ps=1, replicas=2,
                     greybox=False, seed=0, types=None, material=None):
        """Return frame zero and every 0.1 ps thereafter. Only greybox requests labels."""
        if steps_01ps < 0 or replicas < 1:
            raise ValueError("Invalid horizon or replica count")
        q = torch.as_tensor(q_phys)
        if not q.is_floating_point():
            q = q.float()
        b, n, _ = q.shape
        rows, frames = b*replicas, steps_01ps+1
        controls = protocol._asdict() if hasattr(protocol, "_asdict") else dict(protocol)
        ticks = round(STEP_PS/.001)

        box = box_sides(box_phys, q)
        v = torch.as_tensor(v_phys, device=q.device).expand_as(q)
        errors = _restart_errors(q, v, box, replicas)
        inputs = [x.cpu().repeat_interleave(replicas, 0).numpy() for x in (q, v, box)]
        tags = None if types is None else torch.as_tensor(types).cpu().expand(b, n).repeat_interleave(replicas, 0).numpy()
        data = [torch.zeros(rows, frames, *x.shape[1:], dtype=q.dtype) for x in inputs]
        mech = [torch.zeros(rows, *shape, dtype=q.dtype) for shape in ((n, 3), (), (3,))] if greybox else []
        valid = torch.zeros(rows, dtype=torch.bool)

        def run(lo, hi):
            try:
                with self.engine(material or self.material, n, batches=hi-lo, device=self.gpu, seed=seed+lo) as md:
                    md.set_state(*(x[lo:hi] for x in inputs), None if tags is None else tags[lo:hi])
                    if greybox:
                        for dst, src in zip(mech, md.eval_forces(), strict=True):
                            dst[lo:hi] = torch.as_tensor(src)
                    for i in range(frames):
                        if i:
                            md.step_block(ticks, dt=.001, ramp_offset=(i-1)*ticks,
                                          total_ramp_steps=steps_01ps*ticks, **controls)
                        if md.elapsed_steps != i*ticks:
                            raise ValueError("Discontinuous MD restart clock")
                        snapshot = md.get_state()
                        for dst, key in zip(data, ("q", "v", "box")):
                            dst[lo:hi, i] = torch.as_tensor(snapshot[key])
                    # Preserve frame-zero labels while validating the final forces.
                    final = md.eval_forces()[0] if greybox and steps_01ps else None
                    valid[lo:hi] = True if final is None else torch.as_tensor(final).isfinite().all((1, 2))
            except RuntimeError as err:
                # Device errors invalidate the whole batch. Retry to isolate bad rows.
                if not any(k in str(err).lower() for k in ("eam device error", "overlap", "close contact")):
                    raise
                if hi-lo == 1:
                    errors[lo] = str(err)
                else:
                    mid = (lo+hi)//2
                    run(lo, mid)
                    run(mid, hi)

        start = 0
        for stop in sorted(errors)+[rows]:
            if stop > start:
                run(start, stop)
            start = stop+1
        for x in data+mech:
            valid &= x.reshape(rows, -1).isfinite().all(1)
        valid &= ((data[2] > 0) & (data[2] == data[2][..., :1])).all((1, 2))
        # Compare squared RMS speeds on the host without another device transfer.
        initial = torch.as_tensor(inputs[1]).double().square().sum(-1).mean(1)
        fast = data[1][:, -1].double().square().sum(-1).mean(1) > 36*initial.clamp_min(1.)
        valid &= ~fast
        for i in (~valid).nonzero().flatten().tolist():
            errors.setdefault(i, "final RMS speed spike" if fast[i] else "nonfinite state/forces or invalid box")
        for x in data+mech:
            x[~valid] = 1 if x is data[2] else 0
        path = physical_path(*(x.to(q.device) for x in data))
        labels = tuple(x.to(q.device) for x in mech) if greybox else None
        return Branches(path, valid.to(q.device), labels, errors, torch.arange(frames, dtype=torch.float64)*STEP_PS)

    @torch.no_grad()
    def paired_continuation(self, state_prefix, model, protocol, b_steps=16, r_steps=64,
                            seed=0, *, z_law=None, null=False, material=None):
        """Compare MD and WM handoffs with identically seeded MD suffixes."""
        s = state_prefix

        def simulate(state, steps, offset):
            return self.branch_short(*state_to_physical(state), protocol, steps, 1, seed=seed+offset,
                                     types=state.types, material=material)

        def endpoint(branch):
            # Keep rejected handoffs out of later neighbor searches.
            fallback = (s.q, s.v*s.v_ref, s.length)
            q, v, length = (torch.where(branch.valid[:, None, None], x[:, -1], old)
                            for x, old in zip(branch.path, fallback))
            return model.initialize(q*length, v, length, types=s.types, protocol=protocol)

        first = simulate(s, b_steps, 0)
        a, valid = endpoint(first), first.valid
        if null:
            second = simulate(s, b_steps, 100003)
            b, valid = endpoint(second), valid & second.valid
        else:
            rng = torch.Generator(device=s.q.device).manual_seed(seed+100003)
            noise = s.q.new_empty(b_steps, len(s.q), s.q.size(1)+1, model.noise_width).normal_(generator=rng)
            b = s
            for b in model.rollout(s, b_steps, protocol, z_law, noise=noise):
                pass
        left, right = simulate(a, r_steps, 200003), simulate(b, r_steps, 200003)
        suffix = (slice(None), slice(1, None))
        return Pair(a, b, left.path.select(suffix), right.path.select(suffix), valid & left.valid & right.valid)
