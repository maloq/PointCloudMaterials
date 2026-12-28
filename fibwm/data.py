"""Read saved MD clocks and convert causal windows to a single field format."""

from pathlib import Path
import struct
import zipfile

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
            device=None, batch_frames=64, velocities=None, types=None, chem_fields: bool = False,
            vel_fields: bool = False):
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
    obs_width = WIDTH + 2 * chem_fields + velocity.COLLECTIVE_WIDTH * vel_fields
    fields = np.empty((len(frames), side**3, SCALES, obs_width), np.float16)
    extra = {}
    if chem_fields:
        extra["chem_fields"] = bool(chem_fields)
        if types is None:
            types = md.get("atom_types")
        if types is not None and np.shape(types) == q.shape[:2]:
            if not (types == types[0]).all():
                raise ValueError("Atom types changed during trajectory")
            types = types[0]
    if vel_fields or velocities is not None:
        if np.shape(velocities) != q.shape or not np.isfinite(velocities).all():
            raise ValueError("Expected finite aligned velocities")
    if vel_fields:
        extra["vel_fields"] = True
    elif velocities is not None:
        if device is None:
            raise ValueError("Expected a tensor projection device for prefix velocities")
        extra["velocity_format"] = velocity.FORMAT
        extra["velocity"] = np.empty((*fields.shape[:-1], velocity.WIDTH), np.float16)
    if device is None:
        for i, k in enumerate(frames):
            prev = q[k - 1].astype(float) / boxes[k - 1] * boxes[k]
            fields[i] = project(q[k], prev, boxes[k], r0, side, types=types, chem_fields=chem_fields,
                                vel=velocities[k] if vel_fields else None, vel_fields=vel_fields)
    else:
        # Stream only referenced frames and their true predecessors, including gaps.
        for i in range(0, len(frames), batch_frames):
            ids = frames[i:i+batch_frames]
            selected = np.union1d(ids-1, ids)
            values = gpu_fields.project_trajectory(
                q[selected], boxes[selected], r0=r0, side=side, device=device,
                frames=np.searchsorted(selected, ids), batch_frames=batch_frames,
                velocities=None if velocities is None else velocities[selected],
                types=types, chem_fields=chem_fields, vel_fields=vel_fields)
            values = values.half().cpu().numpy()
            fields[i:i+len(ids)] = values[..., :obs_width]
            if "velocity" in extra:
                extra["velocity"][i:i+len(ids)] = values[..., obs_width:]
    if not _finite_fields(fields) or ("velocity" in extra and not _finite_fields(extra["velocity"])):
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


def _finite_fields(x):
    """Bound temporary storage even for multi-GB half-precision packets."""
    if x.dtype != np.float16:
        return np.isfinite(x).all()
    bits = x.view(np.uint16).ravel(order="K")
    chunk = 1 << 20
    return all(((bits[i:i+chunk] & 0x7fff) < 0x7c00).all()
               for i in range(0, bits.size, chunk))


def _windows(x, idx):
    """Return a view for regular windows, gathering only irregular layouts."""
    if idx.ndim == 2 and idx.size:
        starts = idx[:, 0]
        width = idx.shape[1]
        stride = int(starts[1]) - int(starts[0]) if len(starts) > 1 else width
        if (stride > 0 and starts[0] >= 0 and starts[-1] + width <= len(x)
                and np.all(np.diff(starts) == stride) and np.all(np.diff(idx, axis=1) == 1)):
            if stride == width:
                return x[starts[0]:starts[-1]+width].reshape(*idx.shape, *x.shape[1:])
            windows = np.lib.stride_tricks.sliding_window_view(
                x, width, axis=0, writeable=x.flags.writeable)
            return np.moveaxis(windows[starts[0]:starts[-1]+1:stride], -1, 1)
    return x[idx]


def _mmap_member(npz, path, name):
    """Memory-map an uncompressed .npy member directly inside a ZIP_STORED .npz."""
    info = npz.zip.getinfo(f"{name}.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        return npz[name]
    with open(path, "rb") as stream:
        stream.seek(info.header_offset)
        header = stream.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            return npz[name]
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        stream.seek(info.header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            return npz[name]
        data_offset = stream.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=data_offset,
                     shape=shape, order="F" if fortran else "C")


def load(path, *, training=False, with_velocity=False, mmap=False, vel_fields: bool = False):
    """Infer the observation layout from the packet. vel_fields requires a dynamic packet."""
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
        x = _mmap_member(a, path, "fields") if mmap else a["fields"]
        for key in ("chem_fields", "vel_fields"):
            if key in a:
                meta[key] = bool(a[key].item())
        if vel_fields and not meta.get("vel_fields"):
            raise ValueError(f"Missing collective velocity fields in {path}")
        obs_width = WIDTH + 2 * meta.get("chem_fields", False)
        obs_width += velocity.COLLECTIVE_WIDTH * meta.get("vel_fields", False)
        if x.shape != (len(frames), meta["side"] ** 3, SCALES, obs_width) or (
                not mmap and not _finite_fields(x)):
            raise ValueError(f"Broken field payload in {path}")
        if not all(
            np.isfinite(meta[k]) and meta[k] > 0
            for k in ("pitch_r0", "target_pitch", "r0_A", "n_atoms")
        ):
            raise ValueError("Invalid geometry")
        packet = _windows(x, idx), meta, ticks
        if with_velocity:
            return (*packet, _velocity(a, path, meta, mmap=mmap))
        return packet


def load_velocity(path, meta, *, mmap=False):
    """Use the field packet's validated index and clock, never a second file/clock."""
    with np.load(path, allow_pickle=False) as a:
        return _velocity(a, path, meta, mmap=mmap)


def _velocity(a, path, meta, *, mmap=False):
    if ("velocity_format" not in a or str(a["velocity_format"]) != velocity.FORMAT
            or any(a[k].item() != meta[k] for k in ("seed", "side", "split", "md_step_ps"))):
        raise ValueError(f"Missing or mismatched velocity payload in {path}")
    check_clock(a["md_steps"], meta["md_step_ps"])
    idx = a["indices"]
    v = _mmap_member(a, path, "velocity") if mmap else a["velocity"]
    if (v.shape != (len(a["frame_ids"]), meta["side"]**3, SCALES, velocity.WIDTH)
            or (not mmap and not _finite_fields(v))
            or not np.array_equal(a["frame_ids"][idx], a["rows"][:, 1:])):
        raise ValueError(f"Invalid instantaneous velocity mapping in {path}")
    return _windows(v, idx)
