"""Single-machine liquid experiments with independent parent trajectories.

python -m tools.liquid.local_70_30 run --raw raw --out local --forecast 16 --updates 100
Use prepare, train and eval with the same --out to run stages separately.
"""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from fibwm import data, STEP_PS, timing
from fibwm.budget import HARD
from fibwm.geometry import geometry
from fibwm.graph import GraphStep, compile_hot_paths, graphs_enabled, warmup
from fibwm.model import Config, WorldModel
from fibwm.velocity import MODES, WIDTH as VELOCITY_WIDTH
from fibwm.train import (Beta, METRICS, amp_context, checkpoint_config, clip_gradients,
                         configure_precision, objective, restore, training_panels)
from tools.growth import readout
from tools.growth.report import temperature_table
from tools.liquid import local_audit, meter
from tools.liquid.gpu_labels import COLUMNS, label_trajectory

HISTORY = 16
BASE = dict(cap_only=False, lagged_env=True, conditional_prior=True, cage_env=True,
            coherence_loss=True, products=True, directed=True, physical=True,
            conserve_mass=True, micro_noise=True, bits=None, allocation="none")
MULTI_RATE = dict(BASE, trajectory_loss=True, multi_rate=True)
ARMS = {
    "base96": BASE,
    "v4_full96": MULTI_RATE,
    "v4_nocap96": dict(MULTI_RATE, conditional_prior=False),
    **{f"v42_{mode}": dict(MULTI_RATE, velocity=mode) for mode in MODES[1:]},
}


def config(*, allocation="none", **kwargs):
    kwargs.setdefault("reference", "persistence")
    kwargs.setdefault("bits", None if allocation == "none" else 64.0)
    return Config(allocation=allocation, **kwargs)


class _MetadataReader(pickle.Unpickler):
    """Allow NumPy scalar-dict envelopes without enabling pickle on the archive."""
    def find_class(self, module, name):
        if (module, name) in (("numpy", "ndarray"), ("numpy", "dtype")) or (
            module in ("numpy.core.multiarray", "numpy._core.multiarray")
            and name in ("_reconstruct", "scalar")
        ):
            return super().find_class(module, name)
        raise ValueError("Unsupported metadata object")


def _metadata(a):
    if "metadata" not in a:
        return {}
    try:
        value = a["metadata"].item()
    except ValueError:
        with a.zip.open("metadata.npy") as stream:
            fmt = np.lib.format
            version = fmt.read_magic(stream)
            header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
            shape, _, dtype = header(stream)
            if shape not in ((), (1,)) or dtype != np.dtype(object):
                raise ValueError("Expected scalar metadata")
            value = _MetadataReader(stream).load().item()
    return value if isinstance(value, dict) else json.loads(value)


def read_raw(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as a:
        meta = _metadata(a)

        def get(*names, default=None):
            for name in names:
                if name in meta:
                    return meta[name]
                if name in a:
                    return a[name].item()
            return default

        q = a["positions_A" if "positions_A" in a else "positions"]
        ticks = a["md_step" if "md_step" in a else "timesteps"]
        if "box_A" in a or "box" in a:
            b = a["box_A" if "box_A" in a else "box"].astype(float)
        else:
            low = a["box_low"].astype(float)
            b = a["box_high"] - low
            q = q - (low[:, None] if low.ndim == 2 else low)
        if b.ndim == 3:
            diag = b.diagonal(axis1=1, axis2=2)
            if not np.array_equal(b, diag[:, None]*np.eye(3)):
                raise ValueError(f"Triclinic box in {path}")
            b = diag.copy()
        if b.shape == (3,):
            b = np.broadcast_to(b, (len(q), 3)).copy()
        if (q.ndim != 3 or q.shape[-1] != 3 or ticks.shape != (len(q),)
                or b.shape != (len(q), 3) or not np.isfinite(q).all()
                or not np.isfinite(b).all() or (b <= 0).any()):
            raise ValueError(f"Inconsistent trajectory in {path}")
        for key in ("atom_id", "atom_ids"):
            if key in a:
                ids = a[key]
                if ids.ndim == 2 and ids.shape == q.shape[:2] and (ids == ids[0]).all():
                    ids = ids[0]
                if ids.shape != (q.shape[1],) or len(np.unique(ids)) != len(ids):
                    raise ValueError(f"Inconsistent atom IDs in {path}")
        micro = get("md_step_ps", "dt")
        if micro is None:
            micro = float(get("dt_ps"))
            # Some legacy headers report the saved interval rather than MD dt.
            stride = get("stride_md_steps", "save_every")
            if stride and np.isclose(micro, STEP_PS):
                micro /= stride
        micro = float(micro)
        data.check_clock(ticks, micro)
        seed = int(get("parent", "parent_seed", "seed"))
        material = str(get("material") or "").strip()
        if not material:
            material = re.split(r"[0-9_.-]", path.stem, maxsplit=1)[0].strip()
        if len(material) <= 2:
            material = material.capitalize()
        temp = float(get("T", "temperature_K", "temperature"))
        if not material or not np.isfinite(temp):
            raise ValueError(f"Invalid material or temperature in {path}")
        hold = get("hold_index")
        if hold is None:
            hold = max(0, round((float(get("cooling_ps", default=0))-ticks[0]*micro)/STEP_PS))
        elif ticks[0] > 0 and round(ticks[0]*micro/STEP_PS) == int(hold):
            hold = 0
        if not 0 <= int(hold) == hold < len(q):
            raise ValueError(f"Invalid hold_index in {path}")
        # Canonicalize storage dtype and origins across the two file formats.
        digest = hashlib.sha256()
        for value in (q[0], b[0]):
            digest.update(np.asarray(value, dtype="<f4").tobytes())
        initial = str(get("initial", "initial_sha256", default=digest.hexdigest())).lower()
        if not re.fullmatch("[0-9a-f]{64}", initial):
            raise ValueError(f"Invalid initial SHA-256 in {path}")
        row = dict(parent=seed, material=material, T=temp, initial=initial,
                   coordinate_hash=digest.hexdigest(), hold_index=int(hold), n_atoms=q.shape[1],
                   source=path.stem)
        md = dict(positions=q, box=b, timesteps=ticks, md_step_ps=micro,
                  seed=seed, source=path.stem)
        return row, md


def split_parents(rows):
    """Nearest feasible global 70%, apportion rounding by stratum remainder."""
    groups = defaultdict(list)
    parents, hashes = set(), set()
    for r in rows:
        if r["parent"] in parents:
            raise ValueError("Duplicate parent seed")
        keys = {r["initial"], r.get("coordinate_hash", r["initial"])}
        if hashes & keys:
            raise ValueError("Duplicate initial SHA-256")
        hashes.update(keys)
        parents.add(r["parent"])
        groups[r["material"], r["T"]].append(r)
    if not groups or min(map(len, groups.values())) < 2:
        raise ValueError("Need at least two independent parents per (material, T)")
    sizes = {k: len(v) for k, v in groups.items()}
    train = {k: 7*n//10 for k, n in sizes.items()}
    goal = min(len(parents)-len(groups), (7*len(parents)+5)//10)
    while sum(train.values()) < goal:
        eligible = [k for k in sizes if train[k] < sizes[k]-1]
        k = min(eligible, key=lambda k: (10*train[k]-7*sizes[k], k))
        train[k] += 1
    return [dict(r, split="train" if i < train[k] else "test")
            for k in sorted(groups)
            for i, r in enumerate(sorted(groups[k], key=lambda r: r["parent"]))]


def prepare(raw, out, *, forecast=16, device="cuda", batch_frames=64, extra_train=(),
            with_velocity=False):
    raw, out = Path(raw), Path(out)
    if forecast < 1 or batch_frames < 1:
        raise ValueError("Expected a positive forecast and frame batch")
    paths = sorted(p for p in raw.rglob("*.npz") if p.name != "diagnostics.npz"
                   and not p.resolve().is_relative_to(out.resolve()))
    rows = []
    for path in paths:
        row, md = read_raw(path)
        if len(md["positions"]) <= row["hold_index"]+HISTORY+forecast:
            raise ValueError(f"Insufficient frames in {path}")
        rows.append(dict(row, raw_path=str(path.relative_to(raw))))
    rows = split_parents(rows)
    seen_parents = {r["parent"] for r in rows}
    seen_hashes = {k for r in rows for k in (r["initial"], r.get("coordinate_hash", r["initial"]))}
    extra_sources = {}
    for folder in extra_train or ():
        folder = Path(folder)
        epaths = sorted(p for p in folder.rglob("*.npz") if p.name != "diagnostics.npz"
                        and not p.resolve().is_relative_to(out.resolve()))
        for path in epaths:
            resolved = path.resolve()
            row, md = read_raw(resolved)
            if len(md["positions"]) <= row["hold_index"]+HISTORY+forecast:
                raise ValueError(f"Insufficient frames in {resolved}")
            keys = {row["initial"], row.get("coordinate_hash", row["initial"])}
            if row["parent"] in seen_parents or (seen_hashes & keys):
                raise ValueError(f"Duplicate parent or initial hash in extra-train {resolved}")
            seen_parents.add(row["parent"])
            seen_hashes.update(keys)
            entry = dict(row, raw_path=str(resolved), split="train", extra_train=True)
            extra_sources[row["parent"]] = resolved
            rows.append(entry)
    out.mkdir(parents=True, exist_ok=True)
    (out/"fields").mkdir()
    (out/"labels").mkdir()
    clock = timing(HISTORY, forecast)
    for row in rows:
        src = extra_sources[row["parent"]] if row.get("extra_train") else raw/row["raw_path"]
        current, md = read_raw(src)
        if any(row[k] != v for k, v in current.items()):
            raise ValueError("Raw parent changed during preparation")
        md["split"] = row["split"]
        name = f"{row['parent']}.npz"
        start = row["hold_index"]
        velocities = None
        if with_velocity:
            with np.load(src, allow_pickle=False) as a:
                if "velocities_A_ps" not in a:
                    raise ValueError(f"Instantaneous velocities missing in {src}")
                velocities = a["velocities_A_ps"]
        data.prepare(md, out/"fields"/name, start=start, history=HISTORY, forecast=forecast,
                     device=device, batch_frames=batch_frames, velocities=velocities)
        with np.load(out/"fields"/name) as f:
            row["side"] = int(f["side"])
        # Include up to four preceding raw frames for causal survival at the hold.
        first = start+1
        sl = slice(max(0, first-4), first+HISTORY+forecast)
        y, local = label_trajectory(md["positions"][sl], md["box"][sl], row["material"],
                                    row["side"], device=device, batch_frames=batch_frames)
        keep = slice(first-sl.start, None)
        np.savez(out/"labels"/name, targets=y[keep].int().cpu().numpy(),
                 local=local[keep].int().cpu().numpy(), columns=COLUMNS, **clock, **row,
                 ticks=md["timesteps"][sl][keep], connectivity=26)
        print("Prepared", row["parent"], row["split"], row["side"], flush=True)
    (out/"manifest.json").write_text(json.dumps(dict(rows=rows, **clock), indent=2))
    return rows


def _validate_manifest(manifest):
    rows = manifest["rows"]
    core = [r for r in rows if not r.get("extra_train")]
    extra = [r for r in rows if r.get("extra_train")]
    if manifest.get("subset") is True:
        # Linked packets retain the pooled assignments, including global rounding.
        if any(r.get("split") not in ("train", "test") for r in rows):
            raise ValueError("Invalid split in subset manifest")
        splits = defaultdict(set)
        for r in core:
            splits[r["material"], r["T"]].add(r["split"])
        if not splits or any(v != {"train", "test"} for v in splits.values()):
            raise ValueError("Each core (material, T) needs both train and test parents")
    elif split_parents(core) != core:
        raise ValueError("Changed parent assignments")
    if any(r["split"] != "train" for r in extra):
        raise ValueError("Extra training rows must remain in train split")
    parents = [r["parent"] for r in rows]
    hashes = [k for r in rows for k in {r["initial"], r.get("coordinate_hash", r["initial"])}]
    if len(set(parents)) != len(parents) or len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate parent or initial hash in manifest")
    n = manifest["forecast_steps"]
    if any(manifest[k] != v for k, v in timing(HISTORY, n).items()):
        raise ValueError("Incorrect clock")
    return rows, n


def _manifest(out):
    return _validate_manifest(json.loads((out/"manifest.json").read_text()))


def subset(src, out, materials):
    """Keep the original benchmark split and share its immutable packet directories."""
    src, out = Path(src).resolve(), Path(out)
    manifest = json.loads((src/"manifest.json").read_text())
    rows, _ = _validate_manifest(manifest)
    wanted = set(materials)
    missing = wanted - {r["material"] for r in rows if not r.get("extra_train")}
    if not wanted or missing:
        raise ValueError(f"Expected core benchmark materials, missing {sorted(missing)}")
    manifest["rows"] = [r for r in rows if r["material"] in wanted]
    manifest["subset"] = True
    _validate_manifest(manifest)
    packets = ["fields", "labels"]
    if (src/"labels_ptm").is_dir():
        packets.append("labels_ptm")
    for name in packets:
        if not (src/name).is_dir():
            raise FileNotFoundError(src/name)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected empty subset directory: {out}")
    for name in packets:
        source, link = (src/name).resolve(), out/name
        try:
            link.symlink_to(source, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            # Directory junctions don't require Windows symlink privileges.
            import _winapi
            _winapi.CreateJunction(str(source), str(link.absolute()))
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest["rows"]


def _ptm_dir(out):
    direct = out / "labels_ptm"
    if direct.is_dir():
        return direct
    labels = out / "labels"
    if labels.exists():
        sibling = labels.resolve().parent / "labels_ptm"
        if sibling.is_dir():
            return sibling
    return None


def _fields(out, row, *, with_velocity=False, mmap=True):
    packet = data.load(out/"fields"/f"{row['parent']}.npz", training=row["split"] == "train",
                       with_velocity=with_velocity, mmap=mmap)
    meta = packet[1]
    if (meta["seed"] != row["parent"] or meta["split"] != row["split"]
            or meta["n_atoms"] != row["n_atoms"] or meta["side"] != row["side"]):
        raise ValueError("Mismatched field parent")
    return packet


def _panel(out, row, label_dir="labels", *, packet=None):
    name = f"{row['parent']}.npz"
    x, meta, steps = _fields(out, row) if packet is None else packet[:3]
    base = Path(label_dir) if Path(label_dir).is_absolute() else out / label_dir
    with np.load(base/name) as a:
        if (any(a[k] != v for k, v in row.items()) or tuple(a["columns"]) != COLUMNS
                or not np.array_equal(steps[0, 1:], a["ticks"])):
            raise ValueError("Mismatched field and label packet")
        return x, meta, a["targets"], a["local"]


def _stage(x, device):
    if torch.device(device).type == "cuda":
        return x.pin_memory().to(device, dtype=torch.float32, non_blocking=True)
    return x.to(device, dtype=torch.float32)


def _adamw(parameters, device, *, state=None, **options):
    fused = torch.device(device).type == "cuda"
    opt = torch.optim.AdamW(parameters, fused=fused, **options)
    if state is not None:
        # load_state_dict replaces group options. Set fused before it casts
        # the step counters so older unfused checkpoints resume on CUDA.
        groups = [dict(group, fused=fused, foreach=None) for group in state["param_groups"]]
        opt.load_state_dict(dict(state, param_groups=groups))
    return opt


def _fit_readers(out, rows, updates, device, rng, label_dir="labels"):
    graph = meter.Meter().to(device)
    global_head = readout.GrowthMeter().to(device)
    bank = []
    with torch.no_grad(), ThreadPoolExecutor(max_workers=4) as pool:
        # Bound outstanding full packets. Consume them in manifest order so
        # thread scheduling cannot change the reader sampling stream.
        pending = deque(pool.submit(_panel, out, row, label_dir) for row in rows[:4])
        for i, row in enumerate(rows):
            x, meta, targets, local = pending.popleft().result()
            if i + 4 < len(rows):
                pending.append(pool.submit(_panel, out, rows[i+4], label_dir))
            # Sample complete five-frame histories, with equal weight per parent.
            idx = rng.integers(4, x.shape[1], size=8)
            signals = _stage(torch.from_numpy(x[0, idx[:, None]+np.arange(-4, 1), :, :, 19:41]), device)
            geo = geometry(row["side"], signals.new_full((len(idx),), meta["pitch_r0"]), 3.6, 2.8, .75)
            features = graph.inputs(signals, geo)[:, 0]
            bank.append((features.cpu(), torch.from_numpy(local[idx]),
                         torch.from_numpy(targets[idx]), row["n_atoms"]))
        moments = []
        for f, *_ in bank:
            a = f[..., :22].double()
            moments.append(torch.stack([a.mean((0, 1)), a.square().mean((0, 1))]))
        center, power = torch.stack(moments).mean(0)
        for head in (graph, global_head):
            head.center.copy_(center)
            head.scale.copy_((power-center.square()).clamp_min(1e-8).sqrt())
    heads = torch.nn.ModuleList([graph, global_head])
    opt = _adamw(heads.parameters(), device, lr=.002)
    for _ in range(updates):
        f, local, target, atoms = bank[rng.integers(len(bank))]
        f = _stage(f, device)
        with amp_context(device):
            pred = global_head(f[..., :22]).float() * (atoms/readout.N)
            loss = meter.loss(graph, f, _stage(local, device))
        loss = loss.float() + readout.score(pred, _stage(target, device)).float().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_gradients(heads.parameters())
        opt.step()
    return graph.state_dict(), global_head.state_dict()


class PrefixSampler:
    """Shuffle occupied strata, then shuffle parents within each stratum."""

    def __init__(self, items, rows, rng):
        self.rng = rng
        by_condition = defaultdict(list)
        for i, ((x, _), row) in enumerate(zip(items, rows, strict=True)):
            if row["split"] != "train" or x.size(1) < HISTORY:
                raise ValueError("Sampling requires complete training prefixes")
            q = x[:, :HISTORY, :, 0, 28:41].float()
            activity = float(q.diff(dim=1).square().mean())
            by_condition[row["material"], row["T"]].append((i, activity))
        self.groups = defaultdict(list)
        for key, entries in by_condition.items():
            cuts = np.quantile([v for _, v in entries], [1/3, 2/3])
            for i, value in entries:
                self.groups[(*key, int(np.searchsorted(cuts, value)))].append(i)
        self.begin_stage()

    def begin_stage(self):
        self.pending = []
        self.parents = defaultdict(list)

    def indices(self, batch):
        result = []
        for _ in range(batch):
            if not self.pending:
                self.pending = list(self.groups)
                self.rng.shuffle(self.pending)
            key = self.pending.pop()
            if not self.parents[key]:
                self.parents[key] = self.rng.permutation(self.groups[key]).tolist()
            result.append(self.parents[key].pop())
        return result


def velocity_prefix(values, offset, mode, parent):
    """Translate the whole input history in the control. Preserve the two radial scales."""
    v = values[0, offset:offset+HISTORY]
    if len(v) != HISTORY:
        raise ValueError("Incomplete velocity history")
    if mode == "shift":
        side = round(v.size(1)**(1/3))
        rng = np.random.default_rng([971, int(parent), int(offset)])
        shifts = tuple(int(i) for i in rng.integers(1, side, size=3))
        v = v.unflatten(1, (side,)*3).roll(shifts, (1, 2, 3)).flatten(1, 3)
    return v


def _stages(steps, updates, batch, curriculum):
    """Double the warm-up horizon, allocating more updates to shorter stages."""
    if min(steps, updates, batch) < 1:
        raise ValueError("Positive horizon, updates and batch required")
    if not curriculum or steps == 1 or updates == 1:
        return [(steps, updates, batch, "origin")]
    n = min(HISTORY, steps // 2)
    horizons = []
    while n < steps and len(horizons) < updates - 1:
        horizons.append(n)
        n *= 2
    all_h = [*horizons, steps]
    weights = [h ** -0.25 for h in all_h]
    total_w = sum(weights)
    counts = [1] * len(all_h)
    extra = updates - len(all_h)
    if extra > 0:
        raw = [extra * w / total_w for w in weights]
        add = [int(v) for v in raw]
        for i in sorted(range(len(all_h)), key=lambda i: raw[i] - add[i], reverse=True)[:extra - sum(add)]:
            add[i] += 1
        counts = [c + a for c, a in zip(counts, add)]
    def cap(h):
        return min(batch, 8 if h <= 32 else (4 if h <= 128 else 2))
    return [(h, u, cap(h), "origin" if i == len(all_h) - 1 else "local")
            for i, (h, u) in enumerate(zip(all_h, counts))]


def _side_updates(groups, count):
    """Apportion a stage by parent count, preserving each side's full quota when possible."""
    total = sum(len(items) for items in groups.values())
    quotas = {s: count * len(groups[s]) for s in sorted(groups)}
    minimum = int(count >= len(groups))
    allocated = {s: max(minimum, q // total) for s, q in quotas.items()}
    # Keep remainders in integer units. A side lifted to the minimum is
    # already above quota and should not receive another rounding update.
    def remainder(s):
        return quotas[s] - allocated[s] * total

    left = count - sum(allocated.values())
    if left > 0:
        for s in sorted(quotas, key=lambda s: (-remainder(s), s))[:left]:
            allocated[s] += 1
    while left < 0:
        # Several forced minima can exceed the budget even before rounding.
        donors = (s for s in quotas if allocated[s] > minimum)
        s = min(donors, key=lambda s: (remainder(s), -s))
        allocated[s] -= 1
        left += 1
    return allocated


def _exceeds_budget(cfg, rate):
    return cfg.allocation in HARD and rate > cfg.bits + .002


def _peak_rate(cfg, bits):
    """Check time budgets at every prefix, spatial budgets at every step."""
    rates = bits.mean(-1)
    if cfg.allocation == "time":
        lengths = torch.arange(1, rates.size(1) + 1, device=rates.device)
        rates = rates.cumsum(1) / lengths
    return rates.amax()


def _save(path, state):
    # Concurrent beta runs may publish the same shared reader.
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        torch.save(state, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _retain_steps(device, side, size, steps, pools=1):
    """Budget private graph pools together, leaving room for FFTs and recomputation."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0
    idx = torch.cuda.current_device() if dev.index is None else dev.index
    free, total = torch.cuda.mem_get_info(idx)
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    fraction = get_fraction(idx) if get_fraction else 1.
    available = min(free, int(total * fraction) - torch.cuda.memory_reserved(idx))
    sites = side**3 * size
    # Reserve one shared workspace allowance for FFTs and recomputation,
    # then charge each private graph pool for both draws across the horizon.
    workspace = max(8 * 2**30, available // 5)
    budget = (available - workspace) // pools - steps * sites * 8 * 1024
    # A retained transition and decoder block include their backward inputs.
    blocks = max(0, budget // (16 * sites * 112 * 1024))
    return min(steps, blocks * 16)


def train(out, *, arm="v4_full96", seed=777, updates=100, batch=1,
          reader_updates=200, device="cuda", curriculum=False, operator_beta=.008,
          correlation_weight=.3, lr=None):
    out = Path(out)
    rows, steps = _manifest(out)
    train_rows = [r for r in rows if r["split"] == "train"]
    if min(updates, reader_updates, batch) < 1:
        raise ValueError("Positive training budgets required")
    if lr is not None and not (np.isfinite(lr) and lr > 0):
        raise ValueError("Expected a positive learning rate")
    if not np.isfinite(correlation_weight) or correlation_weight < 0:
        raise ValueError("Invalid correlation weight")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    configure_precision(device)
    cfg = config(**ARMS[arm])
    paths = sorted(out/"fields"/f"{r['parent']}.npz" for r in train_rows)
    velocities = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        specs, groups = training_panels(paths, "cpu", executor=pool, mmap=True)
        if cfg.velocity != "none":
            def load_v(path, sp):
                return data.load_velocity(path, sp, mmap=True)
            velocities = {sp["seed"]: torch.from_numpy(np.array(v, copy=False)) for sp, v in
                          zip(specs, pool.map(load_v, paths, specs), strict=True)}
    lookup = {row["parent"]: row for row in train_rows}
    sources = defaultdict(list)
    for sp, path in zip(specs, paths, strict=True):
        if (sp["seed"] != int(path.stem) or sp["forecast_steps"] != steps
                or sp["history_fields"] != HISTORY):
            raise ValueError("Incorrect training source or horizon")
        row = lookup[sp["seed"]]
        if (row["side"], row["n_atoms"]) != (sp["side"], sp["n_atoms"]):
            raise ValueError("Training geometry differs from manifest")
        sources[sp["side"]].append(row)
    samplers = {side: PrefixSampler(items, sources[side], rng) for side, items in groups.items()}
    beta = Beta(operator=operator_beta)
    stages = _stages(steps, updates, batch, curriculum)
    clock = timing(HISTORY, steps)
    plan = [dict(updates=u, batch=b, sampling=kind, **timing(HISTORY, n))
            for n, u, b, kind in stages]
    meta = dict(format=data.FORMAT, time_unit="ps", config=asdict(cfg), sources=specs,
                seed=seed, arm=arm, train_rows=train_rows, reader_updates=reader_updates,
                curriculum=curriculum, plan=plan, loss_all_steps=True, beta=asdict(beta),
                correlation_weight=correlation_weight, lr=lr, **clock)
    weights, resume, done = out/f"{arm}.pt", out/"resume.pt", out/"done.json"
    last = None
    completed = json.loads(done.read_text()) if done.exists() else None
    if curriculum and resume.exists():
        last = torch.load(resume, map_location="cpu", weights_only=True)
    if last:
        # Compare normalized configurations when resuming older v4 stages.
        last["meta"]["config"] = asdict(checkpoint_config(last["meta"]["config"]))
        if completed:
            completed["config"] = asdict(checkpoint_config(completed["config"]))
    if last and last["meta"] != meta:
        if completed != last["meta"]:
            raise ValueError("Changed inputs for unfinished curriculum")
        last = None
    if last and completed == meta and weights.exists():
        return weights
    model = WorldModel(cfg).to(device)
    opt = _adamw(model.parameters(), device, lr=lr if lr is not None else .001,
                 weight_decay=.0001, state=last["optimizer"] if last else None)
    first = update = 0
    metrics = out/"metrics.jsonl"
    cuda = model.center.is_cuda
    if last:
        model.load_state_dict(last["model"])
        rng.bit_generator.state = last["numpy_rng"]
        torch.set_rng_state(last["cpu_rng"])
        if cuda != (last["cuda_rng"] is not None):
            raise ValueError("Resume on the same device type to replay transition noise")
        if cuda:
            torch.cuda.set_rng_state(last["cuda_rng"], device)
        first, update = last["stage"], last["updates"]
        # A failed stage may have appended partial metrics after the checkpoint.
        metrics.write_bytes(b"".join(metrics.read_bytes().splitlines(True)[:update]))
    else:
        model.calibrate(x.to(device) for group in groups.values() for x, _ in group)
    compile_hot_paths(model)
    if cuda:
        torch.cuda.empty_cache()
    with metrics.open("a" if last else "w") as log:
        for index in range(first, len(stages)):
            n, count, size, kind = stages[index]

            def drop_retained():
                nonlocal retain_steps
                retain_steps = 0

            def backward(packed, warm):
                obs = packed[:, :-2]
                velocity = None
                if velocities:
                    width = obs.size(1) // ((HISTORY+n)*44 + HISTORY*VELOCITY_WIDTH)
                    extra = HISTORY * width * VELOCITY_WIDTH
                    velocity = obs[:, -extra:].view(len(packed), HISTORY, -1, 2, VELOCITY_WIDTH)
                    obs = obs[:, :-extra]
                x = obs.view(len(packed), HISTORY+n, -1, 2, 44)
                with amp_context(device):
                    stats = objective(model, x, packed[:, -1], HISTORY, beta, warm=warm,
                                      correlation_weight=correlation_weight, atoms=packed[:, -2],
                                      history_velocity=velocity, checkpoint_steps=16,
                                      retain_steps=retain_steps)
                stats[0].backward()
                return stats.detach()

            for side, side_count in _side_updates(groups, count).items():
                if not side_count:
                    continue
                samplers[side].begin_stage()
                items = groups[side]
                retain_steps = _retain_steps(device, side, size, n, 1)
                runner = GraphStep(model, backward)
                for _ in range(side_count):
                    ids = samplers[side].indices(size)
                    offsets = [0 if kind == "origin" or steps <= n or (update + j) % 2 == 0
                               else int(rng.integers(steps - n + 1))
                               for j in range(len(ids))]
                    x = _stage(torch.stack([items[i][0][0, t:t+HISTORY+n]
                                            for i, t in zip(ids, offsets)]), device)
                    tail = x.new_tensor([[sources[side][i]["n_atoms"], items[i][1]] for i in ids])
                    parts = [x.flatten(1)]
                    if velocities:
                        parents = [sources[side][i]["parent"] for i in ids]
                        v = torch.stack([velocity_prefix(velocities[p], t, cfg.velocity, p)
                                         for p,t in zip(parents, offsets, strict=True)])
                        parts.append(_stage(v, device).flatten(1))
                    packed = torch.cat((*parts, tail), 1)
                    del parts
                    warm = min(1., (update+1)/50) if curriculum else 1.
                    step_lr = lr
                    if step_lr is None:
                        step_lr = (.0015, .0004, .00014)[min(index, 2)] * warm if curriculum else .001
                    opt.param_groups[0]["lr"] = step_lr
                    opt.zero_grad(set_to_none=True)
                    stats = runner(packed, warm, n, on_oom=drop_retained if retain_steps else None)
                    norm = clip_gradients(model.parameters())
                    values = stats.tolist()
                    metrics_by_name = dict(zip(METRICS, values, strict=True))
                    if not np.isfinite(values).all() or _exceeds_budget(cfg, metrics_by_name["op_bpc_step"]):
                        raise FloatingPointError("Invalid training loss or rate")
                    opt.step()
                    update += 1
                    entry = dict(update=update, stage=index+1, sampling=kind, batch=size,
                                 parents=[sources[side][i]["parent"] for i in ids],
                                 side=side, retain_steps=retain_steps, grad=float(norm), lr=step_lr,
                                 graph=runner.active, **timing(HISTORY, n), **metrics_by_name)
                    print(json.dumps(entry, allow_nan=False), file=log, flush=True)
                    del x, packed, tail, stats, norm
                # GraphStep and parameter gradients both hold the private pool.
                del runner, items
                opt.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.empty_cache()
            if curriculum:
                _save(resume, dict(meta=meta, stage=index+1, updates=update,
                                   model=model.state_dict(), optimizer=opt.state_dict(),
                                   numpy_rng=rng.bit_generator.state, cpu_rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state(device) if cuda else None))
    del groups, opt, velocities
    # Freeze the same reader training stream across architecture comparisons.
    graph, structural = _cached_readers(out, train_rows, seed, reader_updates, device, out/"labels")
    _save(weights, dict(**meta, updates=update, model=model.state_dict(), graph=graph,
                        structural=structural, trained_steps=steps, trained_ps=steps*STEP_PS))
    if curriculum:
        tmp = done.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(done)
    return weights


EVENTS = ("1%", "5%", "10%", "20%", "50%", "largest30", "core8", "core15", "core30")


def _onsets(curves, atoms):
    """One-based confirmed onsets. Core already includes five-frame persistence."""
    if curves.size(-2) < 5:
        times = curves.new_full((*curves.shape[:-2], len(EVENTS)), -1, dtype=torch.long)
    else:
        total, largest, core = curves.float().unbind(-1)
        thresholds = total.new_tensor([atoms*p/100 for p in (1, 5, 10, 20, 50)])
        masks = torch.cat((total[..., None] >= thresholds, largest[..., None] >= 30), -1)
        confirmed = masks.unfold(-2, 5, 1).all(-1)
        persistent = core[..., 4:, None] >= core.new_tensor([8, 15, 30])
        found, first = torch.cat((confirmed, persistent), -1).byte().max(-2)
        times = torch.where(found.bool(), first + 1, -1)
    return dict(zip(EVENTS, times.unbind(-1), strict=True))


def _cached_readers(out, rows, seed, updates, device, label_dir, *, local_path=None):
    labels = Path(label_dir).resolve()
    meta = dict(train_rows=rows, seed=seed, reader_updates=updates, label_dir=str(labels))
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    path = labels.parent / "readers_cache" / f"{digest}.pt"
    if path.is_file():
        saved = torch.load(path, map_location=device, weights_only=True)
    else:
        torch.manual_seed(seed + 1)
        graph, structural = _fit_readers(out, rows, updates, device, np.random.default_rng(seed + 1),
                                         label_dir=labels)
        saved = dict(**meta, graph=graph, structural=structural)
        path.parent.mkdir(exist_ok=True)
        _save(path, saved)
    if local_path is not None:
        _save(local_path, saved)
    return saved["graph"], saved["structural"]


def _load_or_fit_ptm_readers(out, arm, ck, train_rows, reader_updates, device, ptm_dir):
    path = out / f"{arm}_ptm_readers.pt"
    updates = ck.get("reader_updates", 200) if reader_updates is None else reader_updates
    if updates < 1:
        raise ValueError("Positive reader training budget required")
    if path.is_file():
        saved = torch.load(path, map_location=device, weights_only=True)
        labels = str(ptm_dir.resolve())
        # Legacy sidecars without a budget can still be evaluated as saved.
        compatible = saved.get("reader_updates") == updates or (
            "reader_updates" not in saved and reader_updates is None)
        if (compatible and saved.get("train_rows") == train_rows and saved.get("seed") == ck["seed"]
                and saved.get("label_dir", labels) == labels):
            return saved["graph"], saved["structural"]
    return _cached_readers(out, train_rows, ck["seed"], updates, device, ptm_dir, local_path=path)


def _write_eval_outputs(dest, records, audit, summary):
    dest.mkdir(parents=True, exist_ok=True)
    parents = pd.DataFrame(records)
    parents.to_csv(dest / "parents.csv", index=False)
    points, scores = [], []
    for (n, side), frame in parents.groupby(["n_atoms", "side"]):
        p, s = temperature_table(frame)
        stats = frame.groupby(["material", "meter", "event"], as_index=False)[
            ["total_mae", "largest_mae", "core5_mae"]].mean()
        points.append(p.assign(n_atoms=n, side=side, **summary))
        scores.append(s.merge(stats).assign(n_atoms=n, side=side, **summary))
    pd.concat(points).to_csv(dest / "points.csv", index=False)
    pd.concat(scores).to_csv(dest / "scores.csv", index=False)
    local_audit.write(dest / "eval", audit, summary)


class _InferenceBlock:
    """One reusable graph per batch shape. Only the next state crosses blocks."""

    def __init__(self, model):
        self.model = model
        self.enabled = graphs_enabled()
        self.warmed = False
        self.graph = None

    def _run(self, state, noise, count):
        with amp_context(state.z.device):
            seq, costs = zip(*self.model.rollout(state, count))
            z = torch.stack([s.z for s in seq], 1)
            obs = self.model.decode_eval(seq[-1]._replace(z=z), observation_noise=noise)
            return seq[-1], torch.stack([c.total for c in costs], 1), obs

    def __call__(self, state, noise, count):
        if not (self.enabled and state.z.is_cuda and count == 16):
            return self._run(state, noise, count)
        device = state.z.device
        if not self.warmed:
            self.warmed = True
            return warmup(device, self._run, state, noise, count)

        from torch.utils._pytree import tree_map

        if self.graph is None:
            before = torch.cuda.get_rng_state(device)
            try:
                # Include pitch, masks, atom counts and any time-bank state.
                self.inputs = tree_map(lambda t: t.clone() if torch.is_tensor(t) else t,
                                       (state, noise))
                with torch.cuda.device(device):
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph):
                        self.outputs = self._run(*self.inputs, count)
                self.graph.replay()
            except RuntimeError as err:
                self.enabled = False
                print(f"CUDA inference graph disabled: {err}", flush=True)
            if not self.enabled:
                self.graph = self.inputs = self.outputs = None
                torch.cuda.set_rng_state(before, device)
                torch.cuda.empty_cache()
                return self._run(state, noise, count)
        else:
            def copy(dst, src):
                if torch.is_tensor(dst) and dst is not src:
                    dst.copy_(src)
            tree_map(copy, self.inputs, (state, noise))
            self.graph.replay()
        # Outputs are borrowed until the next replay.
        return self.outputs


def _decoder_noise(hist, rows, seed, start, count, draws):
    # Independent per-parent streams keep observation noise out of the dynamics
    # generator. The graph takes fresh noise as an input on every replay.
    noise = hist.new_empty(len(hist), count, *hist.shape[2:])
    generator = torch.Generator(device=hist.device)
    for row, part in zip(rows, noise.split(draws), strict=True):
        generator.manual_seed(seed + 100000 + start + row["parent"])
        part.normal_(generator=generator)
    return noise


def _load_parent(out, row, velocity_mode, label_dirs):
    """Keep the prefix and only the held-out fields needed for scoring."""
    packet = _fields(out, row, with_velocity=velocity_mode != "none")
    x, meta = packet[:2]
    labels = {}
    for mode, directory in label_dirs.items():
        _, _, targets, local = _panel(out, row, label_dir=directory, packet=packet)
        labels[mode] = (targets[HISTORY:, [0, 4, 6]].copy(), local[HISTORY:, :, 1].copy())
    velocity = None
    if velocity_mode != "none":
        velocity = velocity_prefix(torch.from_numpy(packet[3]), 0, velocity_mode, row["parent"]).clone()
    return (x[0, :HISTORY].copy(), meta["pitch_r0"], velocity,
            x[0, HISTORY-1:, :, 0, 28:41].copy(), x[0, HISTORY, :, 0, 41:44].copy(), labels)


def _score_mode(row, md, sim, shared, extra, cfg, labels, pred, connected, summary, records, audit):
    steps, atoms = sim.size(1), row["n_atoms"]
    truth = _stage(torch.from_numpy(labels[0]), sim.device)
    if truth.size(0) != steps:
        raise ValueError("Incorrect test horizon")
    alive = torch.from_numpy(labels[1]).to(sim.device)
    curves = torch.stack((pred[..., [0, 4, 6]], connected[..., :3]))
    errors = (curves.mean(1) - truth).abs().mean(1)
    times = _onsets(torch.cat((truth[None], curves.flatten(0, 1))), atoms)
    names = ("structural", "graph")
    hits = {"MD": {event: t[0] for event, t in times.items()}}
    for i, reader in enumerate(names):
        hits[reader] = {event: t[1:].view(2, -1)[i] for event, t in times.items()}
    values = local_audit.measure_mode(row, md, sim, connected, hits, alive, shared)
    # All event times, errors, checks and audit scalars cross the device boundary together.
    valid = torch.isfinite(pred).all() & torch.isfinite(connected).all()
    scalars = torch.stack([valid, *extra.values(), *values.values()])
    packed = torch.cat((scalars, errors.flatten(), torch.stack(list(times.values())).flatten()))
    host = packed.cpu().numpy()
    metrics = dict(zip(extra, host[1:1+len(extra)].tolist(), strict=True))
    rate = metrics.pop("max_bits")
    if (not host[0] or not metrics.pop("finite") or not np.isfinite(host[1:1+len(extra)]).all()
            or _exceeds_budget(cfg, rate)):
        raise FloatingPointError("Invalid simulation or rate")
    audit.extend(local_audit.records(row, values, host[1+len(extra):len(scalars)].tolist()))
    mae = host[len(scalars):len(scalars)+6].reshape(2, 3).tolist()
    onsets = host[len(scalars)+6:].reshape(len(EVENTS), -1).astype(np.int64)
    censor = max(1, steps-4)
    for reader, error, draws in zip(names, mae, np.split(onsets[:, 1:], 2, axis=1), strict=True):
        for event, actual, estimates in zip(EVENTS, onsets[:, 0], draws, strict=True):
            probability = float((estimates > 0).mean())
            records.append(dict(**summary, **metrics, parent=row["parent"], material=row["material"],
                strict=row.get("strict"), cooling_ps=row.get("cooling_ps"),
                temperature=row["T"], n_atoms=atoms, side=row["side"], meter=reader,
                event=event, truth=int(actual > 0), pred=probability, max_bits=rate,
                truth_ps=STEP_PS*(actual if actual > 0 else censor),
                estimate_ps=STEP_PS*np.where(estimates > 0, estimates, censor).mean(),
                first=(estimates == 1).mean(), fp=probability*(actual < 0),
                miss=(1-probability)*(actual > 0), total_mae=error[0],
                largest_mae=error[1], core5_mae=error[2]))


def _evaluate_batch(out, rows, model, readers, block, draws, steps, seed, device, summaries,
                    packets=None):
    if packets is None:
        dirs = {mode: reader[2] for mode, reader in readers.items()}
        packets = [_load_parent(out, row, model.cfg.velocity, dirs) for row in rows]
    atoms = rows[0]["n_atoms"]
    hist = _stage(torch.from_numpy(np.stack([p[0] for p in packets])), device)
    hist = hist.repeat_interleave(draws, dim=0)
    pitch = hist.new_tensor([p[1] for p in packets]).repeat_interleave(draws)
    velocity = None
    if model.cfg.velocity != "none":
        velocity = _stage(torch.stack([p[2] for p in packets]), device).repeat_interleave(draws, dim=0)
    with amp_context(device):
        state, initial_cost, env_cost = model.initialize(
            hist, pitch, atoms=torch.full_like(pitch, atoms), velocity=velocity)

    shape = (len(hist), steps, hist.size(2))
    bits_batch = hist.new_empty(shape)
    compact_batch = hist.new_empty((*shape, 13))
    signal = hist.new_empty((len(hist), 4+min(steps, 16), hist.size(2), 2, 22))
    signal[:, :4].copy_(hist[:, -4:, ..., 19:41])
    per_mode = {mode: (hist.new_empty((*shape[:2], 7)), hist.new_empty((*shape[:2], 5)))
                for mode in readers}
    for start in range(0, steps, 16):
        count = min(16, steps-start)
        window = slice(start, start+count)
        noise = (_decoder_noise(hist, rows, seed, start, count, draws)
                 if model.cfg.micro_noise else None)
        state, cost, (angular, dx) = block(state, noise, count)
        bits_batch[:, window].copy_(cost)
        compact_batch[:, window].copy_(angular[..., 0, 9:])
        if start == 0:
            next_dx = dx.unflatten(0, (len(rows), draws)).mean(1)
        signal[:, 4:4+count].copy_(angular)
        del angular, dx, noise
        features, q6 = readout.descriptors(signal[:, :4+count], state.geometry, return_q6=True)
        for mode, (graph, structural, *_) in readers.items():
            pred, connected = per_mode[mode]
            with amp_context(device):
                pred[:, window] = structural(features).float() * (atoms/readout.N)
                local = graph.observe_features(features, q6)[1].half()
            connected[:, window] = meter.components_gpu(local, rows[0]["side"])
            del local
        del features, q6
        if start + count < steps:
            signal[:, :4].copy_(signal[:, -4:])

    for i, (row, packet) in enumerate(zip(rows, packets, strict=True)):
        sl = slice(i*draws, (i+1)*draws)
        bits, sim = bits_batch[sl], compact_batch[sl]
        md = _stage(torch.from_numpy(packet[3]), device)
        truth_dx = hist.new_tensor(packet[4])
        extra = dict(finite=torch.isfinite(sim).all(), initial_site_bits=initial_cost.total[sl].mean(),
                     environment_bits=env_cost[sl].mean(),
                     next_dx_mse=(next_dx[i]-truth_dx).square().mean(),
                     mean_site_step_bits=bits.mean(), max_bits=_peak_rate(model.cfg, bits))
        for n in (1, 16, 80):
            if n <= steps:
                pred_map = sim[:, n-1].norm(dim=-1).mean(0)
                extra[f"q6_mse_{n}"] = (pred_map-md[n].norm(dim=-1)).square().mean()
        shared = local_audit.measure_shared(row, md, sim, bits)
        for mode, (_, _, _, _, records, audit) in readers.items():
            pred, connected = (t[sl] for t in per_mode[mode])
            _score_mode(row, md, sim, shared, extra, model.cfg, packet[5][mode],
                        pred, connected, summaries[mode], records, audit)


def _parent_batch_size(side, draws, device="cpu"):
    limit = 4 if side <= 8 else 2
    if torch.device(device).type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        gib = free / 2**30
        limit = limit * (4 if gib >= 80 else 2 if gib >= 24 else 1)
        if gib < 12:
            limit = 1
    return max(1, min(limit, limit * 16 // draws))


def evaluate(out, *, arm="v4_full96", draws=4, device="cuda", labels="auto", reader_updates=None):
    out = Path(out).resolve()
    rows, steps = _manifest(out)
    configure_precision(device)
    model, ck = restore(out/f"{arm}.pt", device)
    train_rows = [r for r in rows if r["split"] == "train"]
    if (ck["train_rows"] != train_rows or ck["forecast_steps"] != steps or draws < 1
            or {s["seed"] for s in ck["sources"]} != {r["parent"] for r in train_rows}):
        raise ValueError("Incompatible checkpoint or draw count")

    ptm_dir = _ptm_dir(out)

    def ptm_loader():
        return _load_or_fit_ptm_readers(out, arm, ck, train_rows, reader_updates, device, ptm_dir)

    test = [r for r in rows if r["split"] == "test"]
    _run_evaluation(out, out, test, steps, model, ck, arm, draws, device, labels,
                    ptm_dir, ptm_loader)


def transfer_eval(checkpoint, target, out, *, draws=16, split="test", labels="auto", device="cuda"):
    """Evaluate frozen source dynamics and readers. Target labels are used only for scoring."""
    checkpoint, target, out = Path(checkpoint), Path(target).resolve(), Path(out)
    if split not in ("test", "all") or draws < 1:
        raise ValueError("Expected test or all and a positive draw count")
    rows, steps = _manifest(target)
    selected = [r for r in rows if not r.get("extra_train") and (split == "all" or r["split"] == "test")]
    configure_precision(device)
    model, ck = restore(checkpoint, device)
    if ck["history_fields"] != HISTORY or ck["step_ps"] != STEP_PS:
        raise ValueError("Incompatible source history or time step")
    arm = ck.get("arm", checkpoint.stem)
    materials = sorted({r["material"] for r in ck["train_rows"]})
    path = checkpoint.parent / f"{arm}_ptm_readers.pt"
    ptm_dir = target/"labels_ptm"
    if labels == "auto" and not path.is_file():
        labels = "steinhardt"

    def ptm_loader():
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved.get("train_rows") != ck["train_rows"] or saved.get("seed") != ck["seed"]:
            raise ValueError("PTM readers do not match the source checkpoint")
        return saved["graph"], saved["structural"]

    _run_evaluation(target, out, selected, steps, model, ck, arm, draws, device, labels,
                    ptm_dir if ptm_dir.is_dir() else None, ptm_loader, split=split,
                    source_arm=arm, source_materials=",".join(materials), target_split=split)


def _run_evaluation(target, out, rows, steps, model, ck, arm, draws, device, labels,
                    ptm_dir, ptm_loader, *, split="test", **provenance):
    if labels not in ("auto", "steinhardt", "ptm", "both"):
        raise ValueError(f"Unsupported labels mode: {labels}")
    if labels == "auto":
        modes = ("steinhardt", "ptm") if ptm_dir is not None else ("steinhardt",)
    else:
        modes = ("steinhardt", "ptm") if labels == "both" else (labels,)
    readers, summaries = {}, {}
    for mode in modes:
        g_mod = meter.Meter().to(device).eval()
        s_mod = readout.GrowthMeter().to(device).eval()
        if mode == "steinhardt":
            g_sd, s_sd = ck["graph"], ck["structural"]
            label_dir, dest = "labels", out
        else:
            if ptm_dir is None:
                raise FileNotFoundError(f"Missing PTM labels directory for {target}")
            g_sd, s_sd = ptm_loader()
            label_dir, dest = ptm_dir, out / "ptm"
        g_mod.load_state_dict(g_sd)
        s_mod.load_state_dict(s_sd)
        readers[mode] = (g_mod, s_mod, label_dir, dest, [], [])
        summaries[mode] = dict(arm=arm, seed=ck["seed"], draws=draws, split=split,
                               label_source=mode, **timing(HISTORY, steps), **provenance)

    compile_hot_paths(model)
    groups = defaultdict(list)
    for row in rows:
        groups[row["side"], row["n_atoms"]].append(row)
    label_dirs = {mode: reader[2] for mode, reader in readers.items()}
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as pool:
        torch.manual_seed(ck["seed"])
        for (side, _), group in groups.items():
            size = _parent_batch_size(side, draws, device)
            pending = deque()
            block = None
            offset = 0
            while offset < len(group):
                batch = group[offset:offset+size]
                # One batch of lookahead, including labels. Reuse packet futures on retry.
                while len(pending) < min(2*size, len(group)-offset):
                    row = group[offset+len(pending)]
                    pending.append(pool.submit(_load_parent, target, row, model.cfg.velocity, label_dirs))
                packets = [pending[j].result() for j in range(len(batch))]
                if block is None or len(batch) != size:
                    block = _InferenceBlock(model)
                before = torch.cuda.get_rng_state(device) if model.center.is_cuda else None
                lengths = [(len(r[4]), len(r[5])) for r in readers.values()]
                try:
                    _evaluate_batch(target, batch, model, readers, block, draws, steps,
                                    ck["seed"], device, summaries, packets)
                except torch.cuda.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                    # A late OOM may have already scored some parents.
                    for reader, (nr, na) in zip(readers.values(), lengths, strict=True):
                        del reader[4][nr:], reader[5][na:]
                    if before is not None:
                        torch.cuda.set_rng_state(before, device)
                    block = None
                    size = len(batch) // 2
                else:
                    offset += len(batch)
                    for _ in batch:
                        pending.popleft()
                    del packets
                    continue
                # Release traceback-held tensors before retrying with a smaller graph.
                torch.cuda.empty_cache()
            del block
            if model.center.is_cuda:
                torch.cuda.empty_cache()
    order = {row["parent"]: i for i, row in enumerate(rows)}
    for mode in modes:
        _, _, _, dest, records, audit = readers[mode]
        records.sort(key=lambda r: order[r["parent"]])
        audit.sort(key=lambda r: order[r["parent"]])
        _write_eval_outputs(dest, records, audit, summaries[mode])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("prepare", "label-ptm", "train", "eval", "run", "subset", "transfer-eval"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--out", type=Path, required=True)
        if name == "subset":
            cmd.add_argument("--src", type=Path, required=True)
            cmd.add_argument("--materials", nargs="+", required=True)
            continue
        if name == "transfer-eval":
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--target", type=Path, required=True)
            cmd.add_argument("--split", choices=("test", "all"), default="test")
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name in ("prepare", "label-ptm", "run"):
            cmd.add_argument("--raw", type=Path, required=True)
        if name in ("prepare", "run"):
            cmd.add_argument("--extra-train", type=Path, action="append", default=[])
            cmd.add_argument("--forecast", "--steps", type=int, default=16)
            cmd.add_argument("--batch-frames", type=int, default=64)
            cmd.add_argument("--with-velocity", action="store_true")
        if name in ("label-ptm", "prepare", "run"):
            cmd.add_argument("--ptm-packets", type=Path)
            cmd.add_argument("--ptm-workers", type=int, default=8)
        if name in ("train", "eval", "run"):
            cmd.add_argument("--arm", choices=ARMS, default="v4_full96")
        if name in ("train", "run"):
            cmd.add_argument("--updates", type=int, default=100)
            cmd.add_argument("--reader-updates", type=int, default=200)
            cmd.add_argument("--batch", type=int, default=1)
            cmd.add_argument("--seed", type=int, default=777)
            cmd.add_argument("--curriculum", action="store_true")
            cmd.add_argument("--operator-beta", type=float, default=.008)
            cmd.add_argument("--correlation-weight", type=float, default=.3)
            cmd.add_argument("--lr", type=float)
        if name in ("eval", "run", "transfer-eval"):
            cmd.add_argument("--draws", type=int, default=16 if name == "transfer-eval" else 4)
            cmd.add_argument("--labels", choices=("auto", "steinhardt", "ptm", "both"), default="auto")
        if name in ("eval", "run"):
            cmd.add_argument("--ptm-reader-updates", type=int)
    args = cli.parse_args(argv)
    if args.command == "subset":
        subset(args.src, args.out, args.materials)
        return
    if args.command == "transfer-eval":
        transfer_eval(args.checkpoint, args.target, args.out, draws=args.draws,
                      split=args.split, labels=args.labels, device=args.device)
        return
    if args.command == "label-ptm":
        from tools.liquid.ptm_labels import prepare_ptm_labels
        prepare_ptm_labels(args.raw, args.out, packet_dir=args.ptm_packets, workers=args.ptm_workers)
        return
    if args.command == "run" and args.curriculum and (args.out/"manifest.json").is_file():
        rows, steps = _manifest(args.out)
        if steps != args.forecast:
            raise ValueError("Prepared forecast differs from requested curriculum")
        for row in rows:
            src = Path(row["raw_path"]) if row.get("extra_train") else args.raw/row["raw_path"]
            current, _ = read_raw(src)
            if any(row[k] != v for k, v in current.items()):
                raise ValueError("Raw parent differs from prepared curriculum")
    elif args.command in ("prepare", "run"):
        prepare(args.raw, args.out, forecast=args.forecast, device=args.device,
                batch_frames=args.batch_frames, extra_train=args.extra_train,
                with_velocity=args.with_velocity or (args.command == "run" and
                                                    "velocity" in ARMS[args.arm]))
    if args.command == "run" and args.labels in ("ptm", "both"):
        from tools.liquid.ptm_labels import prepare_ptm_labels
        prepare_ptm_labels(args.raw, args.out, packet_dir=args.ptm_packets, workers=args.ptm_workers)
    if args.command in ("train", "run"):
        train(args.out, arm=args.arm, seed=args.seed, updates=args.updates, batch=args.batch,
              reader_updates=args.reader_updates, device=args.device,
              curriculum=args.curriculum, operator_beta=args.operator_beta,
              correlation_weight=args.correlation_weight, lr=args.lr)
    if args.command in ("eval", "run"):
        evaluate(args.out, arm=args.arm, draws=args.draws, device=args.device,
                 labels=args.labels, reader_updates=args.ptm_reader_updates)


if __name__ == "__main__":
    main()
