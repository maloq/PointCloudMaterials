"""Single-machine liquid experiments with independent parent trajectories.

python -m tools.liquid.local_70_30 run --raw raw --out local --forecast 16 --updates 100
Use prepare, train and eval with the same --out to run stages separately.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import re

import numpy as np
import pandas as pd
import torch

from fibwm import data, STEP_PS, timing
from fibwm.budget import HARD
from fibwm.geometry import geometry
from fibwm.graph import GraphStep
from fibwm.model import WorldModel
from fibwm.velocity import MODES, WIDTH as VELOCITY_WIDTH
from fibwm.train import Beta, METRICS, clip_gradients, objective, restore, training_panels
from tools.growth import readout
from tools.growth.report import temperature_table
from tools.liquid import local_audit, meter
from tools.liquid.gpu_labels import COLUMNS, label_trajectory
from tools.liquid.pilot import config

HISTORY = 16
BASE = dict(cap_only=False, lagged_env=True, conditional_prior=True, cage_env=True,
            coherence_loss=True, products=True, directed=True, physical=True,
            conserve_mass=True, micro_noise=True, bits=None, allocation="none")
TRAJECTORY = dict(BASE, trajectory_loss=True)
MULTI_RATE = dict(TRAJECTORY, multi_rate=True)
ARMS = {
    "base96": BASE,
    "v4_traj96": TRAJECTORY,
    "v4_full96": MULTI_RATE,
    **{f"v42_{mode}": dict(MULTI_RATE, velocity=mode) for mode in MODES[1:]},
    "v4_nocap96": dict(MULTI_RATE, conditional_prior=False),
    "v4_channel16": dict(MULTI_RATE, cap_only=True, allocation="channel", bits=16.),
    "v4_space16": dict(MULTI_RATE, cap_only=True, allocation="space", bits=16.),
    "v4_space64": dict(MULTI_RATE, cap_only=True, allocation="space", bits=64.),
    "v4_time96": dict(MULTI_RATE, cap_only=True, allocation="time", bits=64.),
}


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


def prepare(raw, out, *, forecast=16, device="cuda", batch_frames=64, extra_train=()):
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
        data.prepare(md, out/"fields"/name, start=start, history=HISTORY, forecast=forecast,
                     device=device, batch_frames=batch_frames)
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


def _manifest(out):
    manifest = json.loads((out/"manifest.json").read_text())
    rows = manifest["rows"]
    core = [r for r in rows if not r.get("extra_train")]
    extra = [r for r in rows if r.get("extra_train")]
    if split_parents(core) != core:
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


def _panel(out, row, label_dir="labels"):
    name = f"{row['parent']}.npz"
    x, meta, steps = data.load(out/"fields"/name, training=row["split"] == "train")
    if (meta["seed"] != row["parent"] or meta["split"] != row["split"]
            or meta["n_atoms"] != row["n_atoms"] or meta["side"] != row["side"]):
        raise ValueError("Mismatched field parent")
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


def _fit_readers(out, rows, updates, device, rng, label_dir="labels"):
    graph = meter.Meter().to(device)
    global_head = readout.GrowthMeter().to(device)
    bank = []
    with torch.no_grad():
        for row in rows:
            x, meta, targets, local = _panel(out, row, label_dir=label_dir)
            # Sample complete five-frame histories, with equal weight per parent.
            idx = rng.integers(4, x.shape[1], size=8)
            signals = _stage(torch.from_numpy(x[0, idx[:, None]+np.arange(-4, 1)]), device)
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
    opt = torch.optim.AdamW(heads.parameters(), lr=.002)
    for _ in range(updates):
        f, local, target, atoms = bank[rng.integers(len(bank))]
        f = _stage(f, device)
        pred = global_head(f[..., :22]) * (atoms/readout.N)
        loss = meter.loss(graph, f, _stage(local, device))
        loss = loss + readout.score(pred, _stage(target, device)).mean()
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


def _exceeds_budget(cfg, rate):
    return cfg.allocation in HARD and rate > cfg.bits + .002


def _peak_rate(cfg, bits):
    """Check time budgets at every prefix, spatial budgets at every step."""
    rates = bits.mean(-1)
    if cfg.allocation == "time":
        lengths = torch.arange(1, rates.size(1) + 1, device=rates.device)
        rates = rates.cumsum(1) / lengths
    return rates.amax().item()


def _save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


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
    paths = [out/"fields"/f"{r['parent']}.npz" for r in train_rows]
    specs, groups = training_panels(paths, "cpu")
    lookup = {row["parent"]: row for row in train_rows}
    sources = defaultdict(list)
    for sp, path in zip(specs, sorted(paths)):
        if (sp["seed"] != int(path.stem) or sp["forecast_steps"] != steps
                or sp["history_fields"] != HISTORY):
            raise ValueError("Incorrect training source or horizon")
        row = lookup[sp["seed"]]
        if (row["side"], row["n_atoms"]) != (sp["side"], sp["n_atoms"]):
            raise ValueError("Training geometry differs from manifest")
        sources[sp["side"]].append(row)
    cfg = config(**ARMS[arm])
    velocities = {}
    if cfg.velocity != "none":
        velocities = {sp["seed"]: torch.from_numpy(data.load_velocity(path, sp))
                      for sp, path in zip(specs, sorted(paths), strict=True)}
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
    if last and last["meta"] != meta:
        if completed != last["meta"]:
            raise ValueError("Changed inputs for unfinished curriculum")
        last = None
    if last and completed == meta and weights.exists():
        return weights
    model = WorldModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr if lr is not None else .001, weight_decay=.0001)
    sides = sorted(groups)
    first = update = 0
    metrics = out/"metrics.jsonl"
    cuda = model.center.is_cuda
    if last:
        model.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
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
    with metrics.open("a" if last else "w") as log:
        for index in range(first, len(stages)):
            n, count, size, kind = stages[index]
            for sampler in samplers.values():
                sampler.begin_stage()

            def backward(packed, warm):
                obs = packed[:, :-2]
                velocity = None
                if velocities:
                    width = obs.size(1) // ((HISTORY+n)*44 + HISTORY*VELOCITY_WIDTH)
                    extra = HISTORY * width * VELOCITY_WIDTH
                    velocity = obs[:, -extra:].view(len(packed), HISTORY, -1, 2, VELOCITY_WIDTH)
                    obs = obs[:, :-extra]
                x = obs.view(len(packed), HISTORY+n, -1, 2, 44)
                stats = objective(model, x, packed[:, -1], HISTORY, beta, warm=warm,
                                  correlation_weight=correlation_weight, atoms=packed[:, -2],
                                  history_velocity=velocity,
                                  checkpoint_steps=16 if n > 80 or x.size(2) >= 12**3 else 0)
                stats[0].backward()
                return stats.detach()

            runners = {side: GraphStep(model, backward, supported=n <= 80)
                       for side in sides}
            for _ in range(count):
                side = sides[update % len(sides)]
                ids = samplers[side].indices(size)
                items = groups[side]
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
                stats = runners[side](packed, warm, n)
                norm = clip_gradients(model.parameters())
                values = stats.tolist()
                if not np.isfinite(values).all() or _exceeds_budget(cfg, values[5]):
                    raise FloatingPointError("Invalid training loss or rate")
                opt.step()
                update += 1
                entry = dict(update=update, stage=index+1, sampling=kind, batch=size,
                             parents=[sources[side][i]["parent"] for i in ids],
                             side=side, grad=float(norm), lr=step_lr, graph=runners[side].active,
                             **timing(HISTORY, n), **dict(zip(METRICS, values)))
                print(json.dumps(entry, allow_nan=False), file=log, flush=True)
                del x, packed
            del runners, items
            if curriculum:
                _save(resume, dict(meta=meta, stage=index+1, updates=update,
                                   model=model.state_dict(), optimizer=opt.state_dict(),
                                   numpy_rng=rng.bit_generator.state, cpu_rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state(device) if cuda else None))
    del groups, opt, velocities
    # Freeze the same reader training stream across architecture comparisons.
    torch.manual_seed(seed + 1)
    graph, structural = _fit_readers(out, train_rows, reader_updates, device, np.random.default_rng(seed + 1))
    _save(weights, dict(**meta, updates=update, model=model.state_dict(), graph=graph,
                        structural=structural, trained_steps=steps, trained_ps=steps*STEP_PS))
    if curriculum:
        tmp = done.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(done)
    return weights


def _onsets(curves, atoms):
    """One-based confirmed onsets. Core already includes five-frame persistence."""
    def hit(x, threshold, core=False):
        if x.size(-1) < 5:
            return x.new_full(x.shape[:-1], -1, dtype=torch.long)
        mask = x >= threshold
        ok = mask[..., 4:] if core else mask.unfold(-1, 5, 1).all(-1)
        return torch.where(ok.any(-1), ok.long().argmax(-1)+1, -1)

    total, largest, core = curves.unbind(-1)
    events = {f"{p}%": hit(total, atoms*p/100) for p in (1, 5, 10, 20, 50)}
    events["largest30"] = hit(largest, 30)
    for k in (8, 15, 30):
        events[f"core{k}"] = hit(core, k, True)
    return events


def _load_or_fit_ptm_readers(out, arm, ck, train_rows, reader_updates, device, ptm_dir):
    path = out / f"{arm}_ptm_readers.pt"
    if path.is_file():
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved.get("train_rows") == train_rows and saved.get("seed") == ck["seed"]:
            return saved["graph"], saved["structural"]
    updates = reader_updates or ck.get("reader_updates", 200)
    torch.manual_seed(ck["seed"] + 1)
    graph, structural = _fit_readers(
        out, train_rows, updates, device, np.random.default_rng(ck["seed"] + 1), label_dir=ptm_dir
    )
    _save(path, dict(seed=ck["seed"], train_rows=train_rows, reader_updates=updates,
                     graph=graph, structural=structural))
    return graph, structural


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


def evaluate(out, *, arm="v4_full96", draws=4, device="cuda", labels="auto", reader_updates=None):
    out = Path(out)
    if labels not in ("auto", "steinhardt", "ptm", "both"):
        raise ValueError(f"Unsupported labels mode: {labels}")
    rows, steps = _manifest(out)
    model, ck = restore(out/f"{arm}.pt", device)
    train_rows = [r for r in rows if r["split"] == "train"]
    if (ck["train_rows"] != train_rows or ck["forecast_steps"] != steps or draws < 1
            or {s["seed"] for s in ck["sources"]} != {r["parent"] for r in train_rows}):
        raise ValueError("Incompatible checkpoint or draw count")

    ptm_dir = _ptm_dir(out)
    if labels == "auto":
        modes = ("steinhardt", "ptm") if ptm_dir is not None else ("steinhardt",)
    else:
        modes = ("steinhardt", "ptm") if labels == "both" else (labels,)
    readers = {}
    for mode in modes:
        g_mod = meter.Meter().to(device).eval()
        s_mod = readout.GrowthMeter().to(device).eval()
        if mode == "steinhardt":
            g_sd, s_sd = ck["graph"], ck["structural"]
            label_dir, dest = "labels", out
        else:
            if ptm_dir is None:
                raise FileNotFoundError(f"Missing PTM labels directory for {out}")
            g_sd, s_sd = _load_or_fit_ptm_readers(out, arm, ck, train_rows, reader_updates, device, ptm_dir)
            label_dir, dest = ptm_dir, out / "ptm"
        g_mod.load_state_dict(g_sd)
        s_mod.load_state_dict(s_sd)
        readers[mode] = (g_mod, s_mod, label_dir, dest, [], [])

    primary_graph = next(iter(readers.values()))[0]
    with torch.inference_mode():
        torch.manual_seed(ck["seed"])
        for row in rows:
            if row["split"] != "test":
                continue
            panels = {mode: _panel(out, row, label_dir=info[2]) for mode, info in readers.items()}
            x, meta, _, _ = next(iter(panels.values()))
            atoms = meta["n_atoms"]
            hist = _stage(torch.from_numpy(x[:, :HISTORY]), device).expand(draws, -1, -1, -1, -1)
            pitch = hist.new_full((draws,), meta["pitch_r0"])
            velocity = None
            if model.cfg.velocity != "none":
                raw = data.load_velocity(out/"fields"/f"{row['parent']}.npz", meta)
                v = velocity_prefix(torch.from_numpy(raw), 0, model.cfg.velocity, row["parent"])
                velocity = _stage(v, device)[None].expand(draws,-1,-1,-1,-1)
            state, initial_cost, env_cost = model.initialize(hist, pitch, atoms=atoms, velocity=velocity)
            extra = {}
            for name, value in (("initial_site_bits", initial_cost.total.mean()),
                                ("environment_bits", env_cost.mean())):
                extra[name] = float(value)
            past = hist[:, -4:]
            rates, compact = [], []
            per_mode = {mode: ([], []) for mode in modes}
            for start in range(0, steps, 16):
                latent = []
                for state, cost in model.rollout(state, min(16, steps-start)):
                    latent.append(state.z)
                    rates.append(cost.total)
                # Decoder randomness is independent of the transition RNG stream.
                with torch.random.fork_rng(devices=[hist.device] if hist.is_cuda else []):
                    torch.manual_seed(ck["seed"]+100000+start+row["parent"])
                    obs = model.decode(state._replace(z=torch.stack(latent, 1)))
                compact.append(obs[..., 0, 28:41].contiguous())
                if start == 0:
                    truth_dx = hist.new_tensor(x[0, HISTORY, :, 0, 41:44])
                    extra["next_dx_mse"] = float((obs[:,0,:,0,41:44].mean(0)-truth_dx).square().mean())
                signal = torch.cat((past, obs), 1)
                past = signal[:, -4:]
                features = primary_graph.inputs(signal, state.geometry)
                for mode in modes:
                    g_mod, s_mod = readers[mode][0], readers[mode][1]
                    per_mode[mode][0].append(s_mod(features[..., :22]) * (atoms/readout.N))
                    per_mode[mode][1].append(g_mod.observe_features(features)[1].half())
            bits = torch.stack(rates, 1)
            rate = _peak_rate(model.cfg, bits)
            compact_cat = torch.cat(compact, 1)
            md = _stage(torch.from_numpy(x[0, HISTORY-1:, :, 0, 28:41]), device)
            extra["mean_site_step_bits"] = float(bits.mean())
            for n in (1, 16, 80):
                if n <= steps:
                    pred_map = compact_cat[:,n-1].norm(dim=-1).mean(0)
                    extra[f"q6_mse_{n}"] = float((pred_map-md[n].norm(dim=-1)).square().mean())
            if not np.isfinite(rate) or _exceeds_budget(model.cfg, rate):
                raise FloatingPointError("Invalid simulation or rate")
            for mode in modes:
                _, _, _, _, records, audit = readers[mode]
                _, _, targets, local = panels[mode]
                pred = torch.cat(per_mode[mode][0], 1)
                connected = meter.components_gpu(torch.cat(per_mode[mode][1], 1), row["side"])
                if not torch.isfinite(pred).all() or not torch.isfinite(connected).all():
                    raise FloatingPointError("Invalid simulation readout")
                truth = hist.new_tensor(targets[HISTORY:, [0, 4, 6]])
                if truth.size(0) != steps:
                    raise ValueError("Incorrect test horizon")
                ref = _onsets(truth, atoms)
                all_hits = {"MD": ref}
                summary = dict(arm=arm, seed=ck["seed"], draws=draws, split="test",
                               label_source=mode, **timing(HISTORY, steps))
                for reader, values in (("structural", pred[..., [0, 4, 6]]), ("graph", connected[..., :3])):
                    hits = _onsets(values, atoms)
                    all_hits[reader] = hits
                    # Retain framewise errors even on smoke horizons shorter than confirmation.
                    error = (values.mean(0)-truth).abs().mean(0).cpu().tolist()
                    for event, times in hits.items():
                        actual = int(ref[event])
                        probs = times.cpu().numpy()
                        probability = float((probs > 0).mean())
                        censor = max(1, steps-4)
                        records.append(dict(**summary, **extra, parent=row["parent"], material=row["material"],
                            strict=row.get("strict"), cooling_ps=row.get("cooling_ps"),
                            temperature=row["T"], n_atoms=atoms, side=row["side"], meter=reader,
                            event=event, truth=int(actual > 0), pred=probability, max_bits=rate,
                            truth_ps=STEP_PS*(actual if actual > 0 else censor),
                            estimate_ps=STEP_PS*np.where(probs > 0, probs, censor).mean(),
                            first=(probs == 1).mean(), fp=probability*(actual < 0),
                            miss=(1-probability)*(actual > 0), total_mae=error[0],
                            largest_mae=error[1], core5_mae=error[2]))
                alive = torch.as_tensor(local[HISTORY:, :, 1], device=device)
                audit.extend(local_audit.measure(row, md, compact_cat, connected,
                                                 all_hits, alive, bits))
    for mode in modes:
        _, _, _, dest, records, audit = readers[mode]
        summary = dict(arm=arm, seed=ck["seed"], draws=draws, split="test",
                       label_source=mode, **timing(HISTORY, steps))
        _write_eval_outputs(dest, records, audit, summary)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("prepare", "label-ptm", "train", "eval", "run"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name in ("prepare", "label-ptm", "run"):
            cmd.add_argument("--raw", type=Path, required=True)
        if name in ("prepare", "run"):
            cmd.add_argument("--extra-train", type=Path, action="append", default=[])
            cmd.add_argument("--forecast", "--steps", type=int, default=16)
            cmd.add_argument("--batch-frames", type=int, default=64)
        if name in ("label-ptm", "prepare", "run"):
            cmd.add_argument("--ptm-packets", type=Path)
            cmd.add_argument("--ptm-workers", type=int, default=8)
        if name not in ("prepare", "label-ptm"):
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
        if name in ("eval", "run"):
            cmd.add_argument("--draws", type=int, default=4)
            cmd.add_argument("--labels", choices=("auto", "steinhardt", "ptm", "both"), default="auto")
            cmd.add_argument("--ptm-reader-updates", type=int)
    args = cli.parse_args(argv)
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
                batch_frames=args.batch_frames, extra_train=args.extra_train)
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
