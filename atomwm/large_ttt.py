"""Long free trajectories and paired FastEAM references on freshly quenched melts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from fibwm.data import check_clock
from tools.liquid.gpu_labels import label_trajectories
from tools.md.fast_eam_gpu import (
    MODE_NPT_ISO,
    POTENTIALS,
    FastEAMBatchedGPU,
    thermal_velocities,
)
from tools.md.generate import KERNEL_SHA256, MATERIALS, init_bulk, melt_and_verify

from . import HISTORY, STEP_PS, timing
from .forks import MD_PS
from .neighbors import MAX_NEIGHBORS, gather, image, radius_graph, spacing
from .simulate import Simulator
from .train import restore, sha

# fmt: off
TEMPS = {
    "Ni": (
        50, 75, 100, 125, 150, 175, 200, 250, 300, 350, 400, 450, 500, 550,
        600, 650, 700, 750, 800, 850, 900, 950, 1000, 1050, 1100, 1150, 1250, 1400,
    ),
    "Al": (
        40, 60, 80, 100, 120, 140, 160, 180, 200, 230, 260, 300, 330, 360,
        400, 440, 480, 520, 560, 600, 650, 700, 750, 800, 900, 1000,
    ),
}
# fmt: on
SCALE_TEMPS = {"Ni": (200, 900, 1400), "Al": (100, 330, 1000)}
PERCENTS = (1, 5, 10, 20)
STRIDE = round(STEP_PS / MD_PS)
CHUNK = 480
EVENTS = ("lrg1", "lrg5", "lrg10", "lrg20", "core15", "core30")
METRICS = ("v2_ratio", "msd_A2", "min_pair_rnn", "u065", "box_ratio")


def _chunk_steps(atoms, reps):
    # Cap one FP64 [replica, time, atom, 6] MD buffer at about 384 MiB.
    blocks = (8 * 1024**2) // (atoms * reps * HISTORY)
    return min(CHUNK, max(1, blocks) * HISTORY)


def first_hits(largest, core, atoms):
    """First passage in ps. Frame 1 is the first prediction. NaN denotes censoring."""
    largest, core = np.asarray(largest), np.asarray(core)
    if largest.ndim != 1 or core.shape != largest.shape or not len(largest) or atoms < 1:
        raise ValueError("Expected paired nonempty cluster curves and a positive atom count")
    result = {}
    for p in PERCENTS:
        threshold = atoms * p / 100
        hit = np.flatnonzero(largest >= threshold)
        time = np.nan
        if hit.size:
            i = int(hit[0])
            if i:
                low, high = float(largest[i - 1]), float(largest[i])
                time = (i + (threshold - low) / (high - low)) * STEP_PS
            else:
                time = STEP_PS
        result[f"lrg{p}"] = time
    for size in (15, 30):
        # Column 6 confirms the preceding five frames. Report the first, like _onsets.
        hit = np.flatnonzero(core[4:] >= size)
        result[f"core{size}"] = (int(hit[0]) + 1) * STEP_PS if hit.size else np.nan
    return result


@torch.no_grad()
def chunked_rollout(sim, history, species, steps, seed, chunk_steps=CHUNK):
    """Keep Simulator's global RNG block boundaries even for nonaligned output chunks."""
    if steps < 1 or chunk_steps < 1:
        raise ValueError("Positive free horizon and chunk size required")
    rng = torch.Generator(device=history.device).manual_seed(seed)
    state = sim._initialize(history, species, rng)
    b, _, n, _ = history.shape
    pending, errors = [], []
    count = 0
    for start in range(0, steps, HISTORY):
        length = min(HISTORY, steps - start)
        eps = torch.randn(
            (length, b, n, sim.model.noise_width), device=history.device, generator=rng
        )
        if sim.graphs and length == HISTORY:
            if sim.graph is None or sim.eps.shape != eps.shape:
                sim._capture(state, eps)
            for target, source in zip(sim.buffers, state, strict=True):
                target.copy_(source)
            sim.eps.copy_(eps)
            sim.graph.replay()
            state, *outputs = sim.result
            xyz, vel, cell, bad = (x.clone() for x in outputs)
        else:
            state, xyz, vel, cell, bad = sim._next(state, eps)
        pos = 0
        while pos < length:
            stop = min(length, pos + chunk_steps - count)
            pending.append(tuple(x[:, pos:stop] for x in (xyz, vel, cell)))
            errors.append(bad)
            count += stop - pos
            pos = stop
            if count == chunk_steps or start + pos == steps:
                batch = tuple(torch.cat(group, 1) for group in zip(*pending, strict=True))
                if torch.stack(errors).any() or any(not x.isfinite().all() for x in batch):
                    raise FloatingPointError(f"Bad prediction or overflow by step {start + pos}")
                pending, errors, count = [], [], 0
                yield batch
                del batch


def _md_frames(md, temperature, count, device, *, initial=False):
    """Read the live integrator without resetting its RNG, box or velocities."""
    frames = np.zeros((md.batches, count, md.atoms + 1, 6), dtype=np.float64)
    ticks = [] if initial else [md.elapsed_steps]
    for i in range(count):
        if i or not initial:
            md.step_block(
                STRIDE,
                mode=MODE_NPT_ISO,
                dt=MD_PS,
                temp_start=temperature,
                tau_t=0.1,
                tau_p=1.0,
                compressibility=MATERIALS[md.material]["beta"],
            )
        st = md.get_state()
        ticks.append(md.elapsed_steps)
        frames[:, i, :-1, :3] = st["q"]
        frames[:, i, :-1, 3:] = st["v"]
        frames[:, i, -1, :3] = st["box"]
    check_clock(ticks, MD_PS)
    box = frames[:, :, -1, :3]
    if not np.isfinite(frames).all() or (box <= 0).any() or not np.allclose(box, box[..., :1]):
        raise FloatingPointError("Invalid isotropic MD trajectory")
    return torch.as_tensor(frames, device=device)


def _md_chunks(md, temperature, steps, device, origin_tick):
    size = _chunk_steps(md.atoms, md.batches)
    for start in range(0, steps, size):
        if md.elapsed_steps != origin_tick + start * STRIDE:
            raise ValueError("MD clock discontinuity at chunk boundary")
        x = _md_frames(md, temperature, min(size, steps - start), device)
        yield x[:, :, :-1, :3], x[:, :, :-1, 3:], x[:, :, -1, :3]
        del x


def _labels(xyz, box, material, past):
    overlap = 0
    if past is not None:
        overlap = past[0].size(1)
        xyz = torch.cat((past[0], xyz), 1)
        box = torch.cat((past[1], box), 1)
    values = label_trajectories(xyz, box, material, 8)
    return values[:, overlap:, [4, 6]], (xyz[:, -4:].clone(), box[:, -4:].clone())


def _diagnostics(q, v, cell, displacement, origin):
    n = q.size(1)
    idx, over = radius_graph(q, fast=q.dtype == torch.float32)
    if over:
        raise FloatingPointError("Incomplete diagnostic graph")
    dist = image(gather(q, idx) - q[:, :, None]).norm(dim=-1) / spacing(n)
    self_mask = idx == torch.arange(n, device=q.device)[None, :, None]
    nearest = dist.masked_fill(self_mask, torch.inf).amin(-1)
    result = {
        "v2_ratio": v.square().mean((1, 2)) / origin[:, :-1, 3:].square().mean((1, 2)),
        "msd_A2": displacement.square().sum(-1).mean(-1),
        "min_pair_rnn": nearest.amin(-1),
        "u065": (nearest < 0.65).float().mean(-1),
        "box_ratio": cell.mean(-1) / origin[:, -1, :3].mean(-1),
    }
    if not torch.stack(list(result.values())).isfinite().all():
        raise FloatingPointError("Invalid physical diagnostics")
    return result


@torch.no_grad()
def measure(chunks, origin, material, steps):
    """Reduce each chunk immediately. Only the two integer curves grow with time."""
    checkpoints = sorted(
        {s for s in (round(96 / STEP_PS), round(240 / STEP_PS), steps) if s <= steps}
    )
    prev = origin[:, :-1, :3] / origin[:, -1:, :3]
    displacement = torch.zeros_like(prev, dtype=torch.float64)
    past, curves, diagnostics = None, [], []
    start = 0
    for xyz, vel, box in chunks:
        labels, past = _labels(xyz, box, material, past)
        curves.append(labels.cpu())
        q = xyz / box[:, :, None]
        delta = image(torch.cat((prev[:, None], q), 1).diff(dim=1)) * box[:, :, None]
        # Sum non-affine increments up to each checkpoint. No dense FP64 path.
        cursor = 0
        for step in checkpoints:
            t = step - start - 1
            if 0 <= t < q.size(1):
                displacement += delta[:, cursor : t + 1].sum(1, dtype=torch.float64)
                cursor = t + 1
                diagnostics.append(
                    _diagnostics(q[:, t], vel[:, t], box[:, t], displacement, origin)
                )
        if cursor < q.size(1):
            displacement += delta[:, cursor:].sum(1, dtype=torch.float64)
        start += q.size(1)
        prev = q[:, -1].clone()
        del xyz, vel, box, q, delta
    if start != steps:
        raise ValueError(f"Expected {steps} steps, got {start}")
    largest, core = torch.cat(curves, 1).numpy().transpose(2, 0, 1)
    hits = [first_hits(a, b, prev.size(1)) for a, b in zip(largest, core, strict=True)]
    return dict(
        largest=largest,
        core=core,
        checkpoint_steps=np.array(checkpoints),
        **{
            key: torch.stack([d[key] for d in diagnostics], 1).cpu().numpy()
            for key in diagnostics[0]
        },
        **{key: np.array([h[key] for h in hits]) for key in hits[0]},
    )


def _load_md_cache(cache_file, config, origin_tick, melt_msd):
    keys = (
        "material", "temperature", "atoms", "reps", "seed", "forecast_steps",
        "cooling_ps", "md_step_ps", "tau_t", "tau_p", "kernel_sha256",
        "potential_sha256", "label_source", "md_reference",
    )
    with np.load(cache_file, allow_pickle=False) as ref:
        meta = json.loads(str(ref["metadata"]))
        if (
            any(meta.get(k) != config.get(k) for k in keys)
            or int(ref["origin_tick"]) != origin_tick
            or not np.array_equal(ref["melt_msd_A2"], melt_msd)
        ):
            raise ValueError(f"Incompatible MD reference cache at {cache_file}")
        return {k: ref[k] for k in ref.files if k.startswith("md_")}


def _run_temperature(sim, config, device, md_cache=None):
    mat, temp = config["material"], config["temperature"]
    atoms, reps, seed = config["atoms"], config["reps"], config["seed"]
    steps = config["forecast_steps"]
    spec = MATERIALS[mat]
    q, box, _, types = init_bulk(mat, atoms)
    v = thermal_velocities(mat, atoms, spec["t_hot"], batches=reps, seed=seed, types=types)
    with FastEAMBatchedGPU(mat, atoms, batches=reps, seed=seed, device=device.index or 0) as md:
        md.set_state(q, v, box, types)
        melt_msd = melt_and_verify(md, mat, seed)
        md.step_block(
            round(config["cooling_ps"] / MD_PS),
            mode=MODE_NPT_ISO,
            dt=MD_PS,
            temp_start=spec["t_hot"],
            temp_end=temp,
            tau_t=0.1,
            tau_p=1.0,
            compressibility=spec["beta"],
        )
        history = _md_frames(md, temp, HISTORY + 1, device, initial=True)
        origin_tick = md.elapsed_steps
        species = history.new_full((reps,), int(mat == "Ni"), dtype=torch.float32)
        prediction = chunked_rollout(
            sim, history.float(), species, steps, seed, _chunk_steps(atoms, reps)
        )
        data = measure(prediction, history[:, -1].float(), mat, steps)
        if config["md_reference"]:
            if md_cache is not None and md_cache.is_file():
                data.update(_load_md_cache(md_cache, config, origin_tick, melt_msd))
            else:
                reference = _md_chunks(md, temp, steps, device, origin_tick)
                md_data = measure(reference, history[:, -1], mat, steps)
                data.update({f"md_{key}": value for key, value in md_data.items()})
    return dict(
        **data,
        melt_msd_A2=melt_msd,
        origin_tick=origin_tick,
        history_ps=STEP_PS * np.arange(-HISTORY, 1),
        time_ps=STEP_PS * np.arange(1, steps + 1),
    )


def summary_rows(config, data):
    """Report censored rates separately from conditional time statistics."""
    events, drift = [], []
    for prefix in ("", "md_") if config["md_reference"] else ("",):
        meta = {
            "material": config["material"],
            "temperature": config["temperature"],
            "source": "md" if prefix else "atom",
            "atoms": config["atoms"],
            "reps": config["reps"],
            "horizon_ps": config["forecast_ps"],
            "seed": config["seed"],
        }
        for name in EVENTS:
            times = data[prefix + name]
            hits = times[np.isfinite(times)]
            events.append(
                dict(
                    **meta,
                    event=name,
                    hits=len(hits),
                    hit_rate=len(hits) / len(times),
                    mean_hit_ps=hits.mean() if len(hits) else "",
                    median_hit_ps=np.median(hits) if len(hits) else "",
                    censor_ps=config["forecast_ps"]
                    - (4 * STEP_PS if name.startswith("core") else 0),
                )
            )
        largest, core = data[prefix + "largest"], data[prefix + "core"]
        metrics = {k: data[prefix + k] for k in METRICS}
        for j, step in enumerate(data[prefix + "checkpoint_steps"]):
            for rep in range(len(largest)):
                size = largest[rep, step - 1]
                drift.append(
                    dict(
                        **meta,
                        rep=rep,
                        step=step,
                        time_ps=step * STEP_PS,
                        **{k: values[rep, j] for k, values in metrics.items()},
                        lrg=size,
                        lrg_fraction=size / meta["atoms"],
                        lrg_peak=largest[rep, :step].max(),
                        core=core[rep, step - 1],
                    )
                )
    return events, drift


def _write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _temperature(path, config, sim, device, md_cache=None):
    if not path.exists():
        args = (sim, config, device) if md_cache is None else (sim, config, device, md_cache)
        data = _run_temperature(*args)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, metadata=json.dumps(config), **data)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as archive:
        if json.loads(str(archive["metadata"])) != config:
            raise ValueError(f"Incompatible cached experiment at {path}, use a separate --out")
        check_clock(np.concatenate((archive["history_ps"], archive["time_ps"])), 1.0)
        return summary_rows(config, archive)


def _final_drift(rows, steps):
    """Per-temperature stability and growth across replicas at the final checkpoint."""
    groups = {}
    for row in rows:
        if row["step"] == steps:
            groups.setdefault((row["temperature"], row["source"]), []).append(row)
    return [
        {
            "temperature": temperature,
            "source": source,
            "v2_ratio_mean": float(np.mean([r["v2_ratio"] for r in group])),
            "box_ratio_mean": float(np.mean([r["box_ratio"] for r in group])),
            "msd_A2_mean": float(np.mean([r["msd_A2"] for r in group])),
            "min_pair_rnn": float(min(r["min_pair_rnn"] for r in group)),
            "u065_max": float(max(r["u065"] for r in group)),
            "lrg_fraction_mean": float(np.mean([r["lrg_fraction"] for r in group])),
            "lrg_peak": int(max(r["lrg_peak"] for r in group)),
        }
        for (temperature, source), group in groups.items()
    ]


def run(
    weights,
    out,
    *,
    material=None,
    horizon_ps=480,
    reps=10,
    atoms=2048,
    cooling_ps=2,
    temps=None,
    md_reference=False,
    md_cache=None,
    scale_atoms=8192,
    device="cuda",
):
    device = torch.device(device)
    if min(horizon_ps, reps, atoms, cooling_ps) < 1 or scale_atoms < 0:
        raise ValueError("Invalid horizon, replica count, atom count or cooling duration")
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    model, ck = restore(weights, device)
    material = material or ck.get("material")
    if material not in TEMPS:
        raise ValueError("Specify --material Ni or Al for a joint checkpoint")
    temps = list(dict.fromkeys(temps or TEMPS[material]))
    if min(temps) < 1:
        raise ValueError("Positive temperatures required")
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": ck["version"],
        "weights_sha256": sha(weights),
        "trained_steps": ck["forecast_steps"],
        "material": material,
        "cooling_ps": cooling_ps,
        "md_step_ps": MD_PS,
        "tau_t": 0.1,
        "tau_p": 1.0,
        "kernel_sha256": KERNEL_SHA256,
        "potential_sha256": POTENTIALS[material][1],
        "graph_capacity": MAX_NEIGHBORS,
        "label_source": "steinhardt",
        "md_reference": md_reference,
    }
    experiments = [(out, atoms, reps, horizon_ps, temps)]
    if scale_atoms:
        experiments.append(
            (out / "scale", scale_atoms, 4, min(240, horizon_ps), SCALE_TEMPS[material])
        )
    report = dict(**metadata, experiments=[])
    for folder, n, count, ps, grid in experiments:
        folder.mkdir(exist_ok=True)
        sim = Simulator(model)
        base = dict(**metadata, atoms=n, reps=count, **timing(HISTORY, round(ps / STEP_PS)))
        scale = folder != out
        events, drift = [], []
        for temperature in grid:
            # Stable across resume, subsets and reordered temperature grids.
            seed = int(
                np.random.SeedSequence(
                    [MATERIALS[material]["seed_base"], n, temperature, int(scale)]
                ).generate_state(1)[0]
            )
            config = dict(**base, seed=seed, temperature=temperature)
            path = folder / f"T{temperature:04d}.npz"
            cache_file = (
                None
                if md_cache is None
                else (md_cache / "scale" if scale else md_cache) / f"T{temperature:04d}.npz"
            )
            print(
                "Resume" if path.exists() else "Run", path, count, "replicas", ps, "ps", flush=True
            )
            rows, diagnostics = _temperature(path, config, sim, device, cache_file)
            events.extend(rows)
            drift.extend(diagnostics)
            _write_csv(folder / "large_ttt_summary.csv", events)
            _write_csv(out / "scale_test.csv" if scale else out / "horizon_drift.csv", drift)
        report["experiments"].append(
            dict(
                **base,
                scale=scale,
                temperatures=list(grid),
                seeds={r["temperature"]: r["seed"] for r in events},
                final_drift=_final_drift(drift, base["forecast_steps"]),
            )
        )
        del sim
    tmp = out / "summary.tmp"
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(out / "summary.json")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--material", choices=tuple(TEMPS))
    cli.add_argument("--horizon-ps", type=int, default=480)
    cli.add_argument("--reps", type=int, default=10)
    cli.add_argument("--atoms", type=int, default=2048)
    cli.add_argument("--cooling-ps", type=int, default=2)
    cli.add_argument("--temps", type=int, nargs="+")
    cli.add_argument("--md-reference", action="store_true")
    cli.add_argument("--md-cache", type=Path, help="Reuse verified paired MD reference archives")
    cli.add_argument("--scale-atoms", type=int, default=8192)
    cli.add_argument("--device", default="cuda")
    run(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
