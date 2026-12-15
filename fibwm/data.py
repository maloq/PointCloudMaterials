"""Read saved MD clocks and convert causal windows to a single field format."""

import json
from pathlib import Path

import numpy as np

from . import STEP_PS, timing
from . import velocity
from .fields import PITCH, SCALES, WIDTH, estimate_r0, grid, project

FORMAT = "fibwm.spheres.1"


def check_clock(steps, md_step_ps, step_ps=STEP_PS):
    steps = np.asarray(steps)
    if (
        steps.ndim < 1
        or steps.shape[-1] < 2
        or not (np.isfinite(step_ps) and step_ps > 0)
        or not (np.isfinite(steps).all() and np.isfinite(md_step_ps) and md_step_ps > 0)
    ):
        raise ValueError("Missing or invalid timestamps")
    intervals = np.diff(steps.astype(np.float64), axis=-1) * md_step_ps
    if not np.allclose(intervals, step_ps, atol=1e-10, rtol=0):
        raise ValueError(f"Expected consecutive {step_ps} ps MD frames, including segment joins")


def read_md(path):
    """Read an MD trajectory. Only the original Ni release has a manifest-based split."""
    path = Path(path)
    with np.load(path) as a:
        meta = json.loads(str(a["metadata"]))
        steps = a["md_step"]
        micro = meta["md_step_ps"] if "md_step_ps" in meta else meta["dt"]
        check_clock(steps, micro)
        ids = a["atom_id"]
        np.testing.assert_array_equal(ids, np.arange(1, len(ids) + 1))
        q, boxes = a["positions_A"], a["box_A"].astype(float)
    if q.shape != (len(steps), len(ids), 3) or boxes.shape != (len(steps), 3):
        raise ValueError(f"Inconsistent MD arrays in {path}")
    if "split" not in meta:
        manifest = json.loads(path.with_name("manifest.json").read_text())
        if not any(
            r["source"] == path.stem == meta["source"]
            and r["seed"] == meta["seed"]
            and r["replicate"] == meta["replicate"]
            for r in manifest
        ):
            raise ValueError(f"No split for {path}")
        meta["split"] = "train" if meta["replicate"] < 3 else "test"
    return dict(
        positions=q,
        box=boxes,
        timesteps=steps,
        md_step_ps=micro,
        source=path.stem,
        seed=meta["seed"],
        split=meta["split"],
    )


def read_segments(source, start, count):
    """Load only the requested range from a sources.json row. Stop is exclusive."""
    stop = start + count
    if start < 0 or stop > source["frames"] or count < 2:
        raise ValueError("Invalid segment range")
    ids = None
    positions, boxes, ticks = [], [], []
    for part in source["parts"]:
        first = part["first_frame"]
        lo, hi = max(start, first), min(stop, part["stop_frame"])
        if lo >= hi:
            continue
        offset = part["raw_start"] - first
        window = slice(lo + offset, hi + offset)

        def load(name):
            return np.load(Path(part["path"]) / (name + ".npy"), mmap_mode="r")

        current = load("atom_ids")
        if ids is None:
            ids = current.copy()
        elif not np.array_equal(ids, current):
            raise ValueError("Atom order changed across segments")
        positions.append(load("positions")[window])
        boxes.append(load("box_high")[window] - load("box_low")[window])
        ticks.append(load("timesteps")[window])
    steps = np.concatenate(ticks)
    stride = source["stride_md_steps"]
    if len(steps) != count or steps[0] != source["first_step"] + start * stride:
        raise ValueError("Missing or shifted segment")
    micro = source["dt_ps"] / stride
    check_clock(steps, micro)
    return dict(
        positions=np.concatenate(positions),
        box=np.concatenate(boxes).astype(float),
        timesteps=steps,
        md_step_ps=micro,
        source=source["source"],
        seed=source["seed"],
        split=source["split"],
    )


def prepare(md, output, *, start=0, history=16, forecast=16, windows=1, pitch=PITCH,
            device=None, batch_frames=64, velocities=None):
    """Store each selected field once and index causal windows into that sequence."""
    clock = timing(history, forecast)
    q, boxes, ticks = md["positions"], md["box"], md["timesteps"]
    if device is not None:
        from . import gpu_fields
        if batch_frames < 1:
            raise ValueError("Expected positive batch_frames")
    if boxes.ndim == 3:
        diagonal = boxes.diagonal(axis1=1, axis2=2)
        if not np.array_equal(boxes, diagonal[:, None] * np.eye(3)):
            raise ValueError("Triclinic boxes are unsupported")
        boxes = diagonal.copy()
    check_clock(ticks, md["md_step_ps"])
    if md["split"] not in ("train", "test"):
        raise ValueError("Invalid split")
    if (
        boxes.shape != (len(q), 3)
        or len(ticks) != len(q)
        or not np.isfinite(boxes).all()
        or (boxes <= 0).any()
    ):
        raise ValueError("Expected positive orthorhombic box lengths")
    width = history + forecast
    last = len(q) - width - 1
    if start < 0 or windows < 1 or start + windows - 1 > last:
        raise ValueError("Insufficient frames")
    origin = start + history
    if device is None:
        r0 = estimate_r0(q[origin], boxes[origin])
    else:
        r0 = gpu_fields.estimate_r0(q[origin], boxes[origin], device=device)
    # Both projectors use the MD box, with one volume-equivalent grid pitch.
    length = np.cbrt(boxes[origin].astype(float).prod())
    side, spacing = grid(np.full(3, length), r0, pitch)
    rows = np.linspace(start, last, windows, dtype=int)[:, None] + np.arange(width + 1)
    frames, indices = np.unique(rows[:, 1:].ravel(), return_inverse=True)
    fields = np.empty((len(frames), side**3, SCALES, WIDTH), np.float16)
    extra = {}
    if velocities is not None:
        if device is None or velocities.shape != q.shape or not np.isfinite(velocities).all():
            raise ValueError("Expected finite aligned velocities and a tensor projection device")
        extra["velocity_format"] = velocity.FORMAT
        extra["velocity"] = np.empty((*fields.shape[:-1], velocity.WIDTH), np.float16)
    if device is None:
        for i, k in enumerate(frames):
            prev = q[k - 1].astype(float) / boxes[k - 1] * boxes[k]
            fields[i] = project(q[k], prev, boxes[k], r0, side)
    else:
        # Stream only referenced frames and their true predecessors, including gaps.
        for i in range(0, len(frames), batch_frames):
            ids = frames[i:i+batch_frames]
            selected = np.union1d(ids-1, ids)
            values = gpu_fields.project_trajectory(
                q[selected], boxes[selected], r0=r0, side=side, device=device,
                frames=np.searchsorted(selected, ids), batch_frames=batch_frames,
                velocities=None if velocities is None else velocities[selected])
            values = values.half().cpu().numpy()
            fields[i:i+len(ids)] = values[..., :WIDTH]
            if velocities is not None:
                extra["velocity"][i:i+len(ids)] = values[..., WIDTH:]
    if not np.isfinite(fields).all() or (extra and not np.isfinite(extra["velocity"]).all()):
        raise FloatingPointError(md["source"])
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        np.savez(
            stream,
            format=FORMAT,
            fields=fields,
            indices=indices.reshape(windows, width),
            frame_ids=frames,
            rows=rows,
            md_steps=ticks[rows],
            md_step_ps=md["md_step_ps"],
            source=md["source"],
            seed=md["seed"],
            split=md["split"],
            side=side,
            n_atoms=len(q[0]),
            r0_A=r0,
            pitch_r0=spacing,
            target_pitch=pitch,
            **extra,
            **clock,
        )


def load(path, *, training=False):
    with np.load(path, allow_pickle=False) as a:
        if str(a["format"]) != FORMAT:
            raise ValueError(f"Unknown field format in {path}")
        meta = {
            k: a[k].item()
            for k in (
                "side",
                "pitch_r0",
                "target_pitch",
                "r0_A",
                "n_atoms",
                "source",
                "seed",
                "split",
                "md_step_ps",
                "history_fields",
                "forecast_steps",
            )
        }
        h, f = meta["history_fields"], meta["forecast_steps"]
        if (
            meta["split"] not in ("train", "test")
            or training
            and (meta["split"] != "train" or f < 1)
        ):
            raise ValueError(f"Invalid training input {path}")
        for k, v in timing(h, f).items():
            if a[k].item() != v:
                raise ValueError(f"Invalid clock {k}")
            meta[k] = v
        ticks, rows = a["md_steps"], a["rows"]
        check_clock(ticks, meta["md_step_ps"])
        if (
            ticks.ndim != 2
            or ticks.shape != rows.shape
            or rows.shape[1] != h + f + 1
            or len(rows) < 1
        ):
            raise ValueError("Incomplete window")
        if not np.all((ticks - ticks[0, 0]) == (rows - rows[0, 0]) * (ticks[0, 1] - ticks[0, 0])):
            raise ValueError("Broken frame mapping")
        idx, frames = a["indices"], a["frame_ids"]
        if (
            not np.array_equal(np.unique(rows[:, 1:]), frames)
            or idx.min() < 0
            or idx.max() >= len(frames)
            or not np.array_equal(frames[idx], rows[:, 1:])
        ):
            raise ValueError("Invalid field index")
        x = a["fields"]
        if x.shape != (len(frames), meta["side"] ** 3, SCALES, WIDTH) or not np.isfinite(x).all():
            raise ValueError(f"Broken field payload in {path}")
        if not all(
            np.isfinite(meta[k]) and meta[k] > 0
            for k in ("pitch_r0", "target_pitch", "r0_A", "n_atoms")
        ):
            raise ValueError("Invalid geometry")
        return x[idx], meta, ticks


def load_velocity(path, meta):
    """Use the field packet's validated index and clock, never a second file/clock."""
    with np.load(path, allow_pickle=False) as a:
        if ("velocity_format" not in a or str(a["velocity_format"]) != velocity.FORMAT
                or any(a[k].item() != meta[k] for k in ("seed", "side", "split", "md_step_ps"))):
            raise ValueError(f"Missing or mismatched velocity payload in {path}")
        check_clock(a["md_steps"], meta["md_step_ps"])
        idx = a["indices"]
        v = a["velocity"]
        if (v.shape != (len(a["frame_ids"]), meta["side"]**3, SCALES, velocity.WIDTH)
                or not np.isfinite(v).all() or not np.array_equal(a["frame_ids"][idx], a["rows"][:, 1:])):
            raise ValueError(f"Invalid instantaneous velocity mapping in {path}")
        return v[idx]
