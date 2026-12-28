"""Archive I/O. Plain AtomWM arrays inherit the fixed clock when metadata is absent."""
import json
from pathlib import Path
from typing import NamedTuple
import numpy as np
import torch
from . import STEP_PS, HISTORY
from .state import lengths, zero_momentum
from .neighbors import image


def check_clock(times, frames):
    t = np.asarray(times, dtype=np.float64)
    if t.shape != (frames,) or not np.isfinite(t).all() or not np.allclose(
            np.diff(t), STEP_PS, atol=1e-5, rtol=0):
        raise ValueError("Expected consecutive 0.1 ps frames including segment boundaries")


class Archive(NamedTuple):
    q: torch.Tensor
    v: torch.Tensor
    box: torch.Tensor
    types: torch.Tensor | None = None

    @property
    def available(self):
        return len(self.q) - HISTORY - 1

    def window(self, offset, horizon, device="cpu"):
        if offset < 0 or offset+horizon > self.available or horizon < 0:
            raise IndexError("Window outside archive")
        sl = slice(offset, offset+HISTORY+1+horizon)
        return Archive(*(x[sl].to(device) for x in self[:3]),
                       None if self.types is None else self.types.to(device))


def write_archive(path, q, v, box, types=None, *, compact=None, time_ps=None):
    """Write FP32 .npy with a clock/tag sidecar or self-contained compact .npz."""
    path = Path(path)
    compact = path.suffix == ".npz" if compact is None else compact
    if path.suffix != (".npz" if compact else ".npy"):
        raise ValueError("Use .npz for compact, .npy for FP32")
    q, v, box = [np.asarray(torch.as_tensor(x).detach().cpu(), dtype=np.float32) for x in (q, v, box)]
    f, n, _ = q.shape
    box = np.broadcast_to(box.reshape(f, -1), (f, 3))
    times = np.arange(f)*STEP_PS if time_ps is None else np.asarray(time_ps)
    check_clock(times, f)
    _validate(q, v, box)
    tags = {} if types is None else dict(types=np.asarray(torch.as_tensor(types).cpu(), np.int32).reshape(n))
    if compact:
        pos = np.rint(np.remainder(q.astype(np.float64)/box[:, None], 1)*65536) % 65536
        np.savez(path, q_frac=pos.astype(np.uint16), v=v.astype(np.float16), box_A=box,
                 time_ps=times, step_ps=STEP_PS, **tags)
    else:
        bank = np.zeros((f, n+1, 6), np.float32)
        bank[:, :-1, :3], bank[:, :-1, 3:], bank[:, -1, :3] = q, v, box
        np.save(path, bank, allow_pickle=False)
        np.savez(path.with_suffix(".meta.npz"), time_ps=times, step_ps=STEP_PS, **tags)


def _validate(q, v, box):
    if (q.ndim != 3 or q.shape[-1] != 3 or q.shape != v.shape or box.shape != (len(q), 3)
            or not np.allclose(box, box[:, :1], rtol=1e-6) or np.any(box <= 0)
            or not all(np.isfinite(x).all() for x in (q, v, box))):
        raise ValueError("Expected finite phase space and positive cubic boxes")


def read_archive(path):
    path = Path(path)
    meta = path
    if path.suffix == ".npy":
        bank = np.load(path, mmap_mode="c", allow_pickle=False)
        if bank.dtype != np.float32 or bank.ndim != 3 or bank.shape[-1] != 6:
            raise ValueError("Expected FP32 [F,N+1,6]")
        q, v, box = bank[:, :-1, :3], bank[:, :-1, 3:], bank[:, -1, :3]
        meta = path.with_suffix(".meta.npz")
    tags = None
    if meta.exists():
        with np.load(meta, allow_pickle=False) as a:
            if meta == path:
                box = a["box_A"].astype(np.float32)
                box = np.broadcast_to(box.reshape(len(box), -1), (len(box), 3)).copy()
                if "q_frac" in a:
                    q = a["q_frac"].astype(np.float32) * (box[:, None]/65536)
                    v = a["v"].astype(np.float32)
                else:
                    q, v = a["positions_A"], a["velocities_A_ps"]
            if "step_ps" in a and not np.isclose(float(a["step_ps"]), STEP_PS):
                raise ValueError("Incompatible clock")
            if "time_ps" in a:
                check_clock(a["time_ps"], len(q))
            if "md_step" in a:
                dt = json.loads(str(a["metadata"]))["md_step_ps"] if "metadata" in a else a["md_step_ps"]
                check_clock(a["md_step"] * dt, len(q))
            if "types" in a:
                tags = torch.as_tensor(a["types"], dtype=torch.int32).reshape(q.shape[1])
    _validate(q, v, box)
    return Archive(*(torch.as_tensor(x, dtype=torch.float32) for x in (q, v, box)), tags)


def archive_paths(folders):
    if isinstance(folders, (str, Path)):
        folders = [folders]
    for folder in map(Path, folders):
        if folder.is_file():
            yield folder
        elif (folder/"manifest.json").is_file():
            info = json.loads((folder/"manifest.json").read_text())
            if not np.isclose(info.get("step_ps", STEP_PS), STEP_PS):
                raise ValueError("Archive clock mismatch")
            for row in info["rows"]:
                if row.get("split", "train") == "train":
                    stem = folder / str(row["parent"])
                    yield stem.with_suffix(".npy" if stem.with_suffix(".npy").exists() else ".npz")
        else:
            yield from sorted(p for p in folder.glob("*.np[yz]") if not p.name.endswith(".meta.npz"))


def batch_windows(archives, samples, horizon, device):
    rows = [archives[p].window(t, horizon, device) for p, t in samples]
    tags = None
    if any(x.types is not None for x in rows):
        tags = torch.stack([x.types if x.types is not None else torch.zeros(
            x.q.size(1), device=device, dtype=torch.int32) for x in rows])
    return Archive(*(torch.stack(a) for a in list(zip(*rows))[:3]), tags)


def observed_path(q, v, box, sig):
    L = lengths(box)
    frac = q / L
    dx = zero_momentum(image(frac[:, 1:] - frac[:, :-1]), sig[:, None]) * L[:, 1:]
    vel = zero_momentum(v[:, 1:], sig[:, None])
    dl = (L[:, 1:] / L[:, :-1]).log().expand_as(dx[..., :1])
    return torch.cat((dx, vel, dl), -1)
