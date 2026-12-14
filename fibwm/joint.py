"""Coupling learned on training histories. At inference only the prefix is visible."""

from pathlib import Path
import hashlib
import torch

from .collective import measure, restore_collective


def regression(y, state):
    x = torch.cat(y).double()
    z = torch.cat(state).double()
    center = x.mean(0)
    scale = x.std(0).clamp_min(1.0e-7)
    a = (x - center) / scale
    offset = z.mean(0)
    eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    linear = torch.linalg.solve(a.T @ a / len(x) + 0.01 * eye, a.T @ (z - offset) / len(x))
    tensors = dict(
        center=center, scale=scale, offset=offset, linear=linear, lo=z.amin(0), hi=z.amax(0)
    )
    return {k: v.float() for k, v in tensors.items()}


@torch.no_grad()
def response(model, groups, h):
    y, state = [], []
    for items in groups.values():
        for data, _ in items:
            for obs in data:
                y.append(measure(obs[h - 1 :]))
                windows = obs.unfold(0, h, 1).movedim(-1, 1)
                for history in windows.split(48):
                    z = model.encoder(model.normalize(history), False)[0]
                    state.append(model.operator.coarse(z))
    return regression(y, state)


def forecast(slow, history, steps):
    """Two draws remain independent. Future observations are not an argument."""
    modes, rs, rc = slow.initialize(measure(history))
    moments = slow.advance(modes, steps)[0]
    return slow.drive(moments), moments, rs, rc


def collective_loss(slow, moments, future, reduce):
    y = measure(future)
    a, b = moments.chunk(2)

    def norm(x):
        return ((x / slow.delta).square().mean(-1) + 1e-6).sqrt()

    return 0.5 * reduce(norm(a - y) + norm(b - y) - norm(a - b))


class Coupling:
    """One shared pretrained slow model, then local response, then joint gradients."""

    def __init__(self, path, mode, *, unit, device, start=9, unfreeze=11, lr_ratio=0.1, weight=0.1):
        if mode not in ("post", "frozen", "joint") or not 1 < start < unfreeze:
            raise ValueError("Invalid training phases")
        self.slow, self.meta = restore_collective(path, device, unit=unit)
        if self.slow.feedback is not None or self.meta["beta"] != 0:
            raise ValueError("Expected unbound slow pretraining without a KL charge")
        self.slow.requires_grad_(False)
        self.mode, self.start, self.unfreeze = mode, start, unfreeze
        self.lr_ratio, self.weight = lr_ratio, weight
        self.phase = "local"
        self.tuned = 0

    @property
    def settings(self):
        return dict(
            mode=self.mode,
            start=self.start,
            unfreeze=self.unfreeze,
            lr_ratio=self.lr_ratio,
            collective_weight=self.weight,
        )

    def begin(self, epoch):
        if self.mode == "joint" and epoch >= self.unfreeze:
            self.phase = "joint"
        elif self.mode != "post" and epoch >= self.start:
            self.phase = "frozen"
        else:
            self.phase = "local"
        if self.phase != "local" and self.slow.feedback is None:
            raise ValueError("Missing source-only response map")
        self.slow.requires_grad_(self.phase == "joint")
        self.slow.train(self.phase == "joint")
        return None if self.phase == "local" else self.slow

    def save(self, model, groups, h, epoch, local, parents):
        # The map is kept fixed after the first coupled step, including evaluation.
        if self.phase == "local":
            self.slow.bind(response(model, groups, h))
        folder = local.parent.parent / "global"
        folder.mkdir(exist_ok=True)
        meta = dict(
            self.meta,
            feedback=self.slow.feedback,
            model=self.slow.state_dict(),
            local_sha256=hashlib.sha256(Path(local).read_bytes()).hexdigest(),
            response_parents=sorted(parents),
            local_epoch=epoch,
            phase=self.phase,
            joint_updates=self.tuned,
            coupling=self.settings,
        )
        tmp = folder / "weights.tmp"
        torch.save(meta, tmp)
        tmp.replace(folder / "weights.pt")
        (folder / f"epoch-{epoch}.pt").hardlink_to(folder / "weights.pt")
