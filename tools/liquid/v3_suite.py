"""Isolated liquid_v3 queue. Run from the experiment root on the H200 host."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from fibwm import STEP_PS, timing
from fibwm import data
from fibwm.graph import GraphStep
from fibwm.model import WorldModel
from fibwm.train import Beta, METRICS, clip_gradients, objective, restore, training_panels
from tools.liquid import curriculum, evaluate as evaluation, meter
from tools.liquid.full import COMBINED
from tools.liquid.pilot import config

P = Path("liquid")
PACKETS = Path("liquid_v3/packets")
PREVIOUS = (Path("../liquid_v2/liquid"), Path("../liquid_v1/liquid"))
A = "A_r20_train2048"
B = "B_r2_quench2048"
BASE_COUNT = 406
HISTORY, STEPS = 16, 960
CLOCK = timing(HISTORY, STEPS)
SEEDS = (777, 137)
FULL = dict(COMBINED, coherence_loss=True, kinetic_gate=True, cage_env=True, bistable=True)
ARMS = {
    "v3_full96": FULL,
    "v3_coh_kin96": dict(COMBINED, coherence_loss=True, kinetic_gate=True, cage_env=True),
    "v3_coherence96": dict(COMBINED, coherence_loss=True),
    "v3_kinetic96": dict(COMBINED, kinetic_gate=True, cage_env=True),
    "v3_quench96": FULL,
}


def read(path):
    return json.loads(path.read_text())


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def reuse(path, sources):
    """Only create missing links. Never open a previous experiment for writing."""
    if not path.exists():
        for source in sources:
            if source.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(source.resolve(), target_is_directory=source.is_dir())
                break
    return path


def previous(name):
    return reuse(P / name, (root / name for root in PREVIOUS))


def packet(row):
    folder = PACKETS if row.get("pool") in (A, B) else P / "packets"
    return folder / f"{row['parent']}.npz"


def field(row):
    folder = "quench_fields" if row["pool"] == B else "fields"
    return P / folder / f"{row['parent']}.npz"


def campaign_rows():
    for path in sorted(PACKETS.glob("*.npz")):
        if path.name.endswith(".part.npz"):
            continue
        with np.load(path) as a:
            block = str(a["block"])
            if block not in (A, B):
                continue
            seed = int(a["seed"])
            hold = 200 if block == A else 20
            split = str(a["split"])
            if (path.stem != str(seed) or int(a["n_atoms"]) != 2048
                    or a["cooling_ps"] != hold * STEP_PS or a["hold_index"] != hold
                    or a["forecast_origin"] != hold + HISTORY or str(a["pool"]) != block
                    or split not in ("train", "test") or (block == A and split != "train")):
                raise ValueError(f"Invalid v3 protocol in {path}")
            yield dict(parent=seed, block=block, pool=block, material=str(a["material"]),
                       T=int(a["T"]), split=split, n_atoms=2048, cooling_ps=hold // 10,
                       hold_index=hold, forecast_origin=hold + HISTORY, initial=str(a["initial"]))


def check_parents(rows):
    for key in ("parent", "initial"):
        values = [r[key] for r in rows]
        if len(set(values)) != len(values) or not all(values):
            raise ValueError(f"Missing or duplicate {key} across training and test melts")


def expand(row):
    path, target = packet(row), field(row)
    hold = row.get("hold_index", 200)
    sidecar = target.with_suffix(".json")
    if not path.exists() and row["split"] == "train" and target.exists() and sidecar.exists():
        # A cached training field can still be used without its label packet.
        report = read(sidecar)
        if any(report[k] != row[k] for k in ("parent", "split", "pool", "material", "T")):
            raise ValueError(f"Inconsistent field report in {sidecar}")
        with np.load(target) as f:
            data.check_clock(f["md_steps"], f["md_step_ps"])
            if f["seed"] != row["parent"] or f["split"] != "train":
                raise ValueError(f"Incorrect cached training field in {target}")
        return report
    with np.load(path) as a:
        if any(a[k] != v for k, v in dict(seed=row["parent"], split=row["split"],
                material=row["material"], T=row["T"], pool=row["pool"], **CLOCK).items()):
            raise ValueError(f"Inconsistent packet metadata in {path}")
        ticks, micro = a["timesteps"], float(a["md_step_ps"])
        data.check_clock(ticks, micro)
        labels, clock = a["targets"], a["target_ticks"]
        data.check_clock(clock, micro)
        np.testing.assert_array_equal(clock[hold:hold + 977], ticks)
        if ticks.shape != (977,) or not np.isclose(ticks[0] * micro, hold * STEP_PS):
            raise ValueError(f"Wrong hold interval in {path}")
        local = a["local"]
        if local.shape != (976, 512, 3) or labels.shape != (len(clock), 7):
            raise ValueError(f"Invalid target layout in {path}")
        np.testing.assert_array_equal(local[..., 0].sum(1), labels[hold+1:hold+977, 0])
        report = dict(row, strict=bool(a["strict"]), pre8=bool(a["pre8"]),
                      initial=str(a["initial"]), **CLOCK)
        if report["initial"] != row.get("initial", row.get("hash", report["initial"])):
            raise ValueError(f"Changed initial state in {path}")
        if not target.is_file():
            # Campaign packets already start at the hold, even for the 2 ps ramp.
            md = dict(positions=a["positions"], box=a["box"], timesteps=ticks,
                      seed=row["parent"], source=str(a["source"]), md_step_ps=micro,
                      split=row["split"])
            if md["positions"].shape != (977, 2048, 3):
                raise ValueError(f"Invalid trajectory in {path}")
            tmp = target.with_suffix(f".{time.time_ns()}.tmp")
            data.prepare(md, tmp, history=HISTORY, forecast=STEPS)
            _, meta, saved = data.load(tmp, training=row["split"] == "train")
            if meta["side"] != 8:
                raise ValueError(f"Expected an 8-cube in {path}")
            np.testing.assert_array_equal(saved[0], ticks)
            tmp.replace(target)
        else:
            with np.load(target) as f:
                if any(f[k] != v for k, v in dict(seed=row["parent"], split=row["split"],
                        side=8, n_atoms=2048, format=data.FORMAT, **CLOCK).items()):
                    raise ValueError(f"Mismatched field in {target}")
                np.testing.assert_array_equal(f["md_steps"], ticks[None])
    if sidecar.exists():
        if read(sidecar)["initial"] != report["initial"]:
            raise ValueError(f"Initial state mismatch in {sidecar}")
    else:
        publish(sidecar, report)
    return report


def prepare(workers=5):
    cases = read(previous("cases.json"))
    if len(cases) != BASE_COUNT or len({r["parent"] for r in cases}) != BASE_COUNT:
        raise ValueError("Expected 406 different liquid parents")
    for row in cases:
        for folder, ext in (("fields", "npz"), ("fields", "json"), ("packets", "npz")):
            previous(f"{folder}/{row['parent']}.{ext}")
    new = list(campaign_rows())
    # Reject seed reuse before any new field can alias a validation file.
    if len({r["parent"] for r in cases + new}) != len(cases) + len(new):
        raise ValueError("Duplicate parent seed across campaigns")

    def build(fn):
        base = list(fn(expand, cases))
        check_parents(base + new)
        extra = list(fn(expand, new))
        return base, extra

    if workers == 1:
        base, extra = build(map)
    else:
        with ProcessPoolExecutor(workers) as pool:
            base, extra = build(pool.map)
    rows = base + [r for r in extra if r["pool"] == A]
    quench = [r for r in extra if r["pool"] == B]
    publish(P / "v3_data.json", rows)
    if quench or (P / "v3_quench_data.json").exists():
        publish(P / "v3_quench_data.json", quench)
    # The unchanged v2 validation reader expects this filename and filters pool=valid.
    valid = P / "data.json"
    if not valid.exists():
        valid.symlink_to("v3_data.json")
    if {r["parent"] for r in read(valid) if r["pool"] == "valid"} != {
            r["parent"] for r in rows if r["pool"] == "valid"}:
        raise ValueError("Existing validation panel disagrees with cases.json")
    print("READY", len(rows), "regular,", len(quench), "quench", flush=True)


class Sampler(curriculum.Sampler):
    """Balance initial states within a stage without consulting a continuation."""

    def __init__(self, items, specs, seed, *, rows=None):
        self.items = items
        self.rng = np.random.default_rng(seed)
        lookup = {r["parent"]: r for r in rows} if rows is not None else {}
        self.groups = defaultdict(list)
        for i, spec in enumerate(specs):
            parent = spec["seed"]
            row = lookup[parent] if rows is not None else read(P / "fields" / f"{parent}.json")
            if row["split"] != "train" or row["parent"] != parent:
                raise ValueError("Only training melts may be sampled")
            path = packet(row)
            if path.exists():
                with np.load(path) as a:
                    origin = row.get("forecast_origin", row.get("hold_index", 200) + HISTORY)
                    if "forecast_origin" in a:
                        origin = int(a["forecast_origin"])
                    prefix_mass = a["targets"][:origin + 1, 0]
                    if len(prefix_mass) != origin + 1:
                        raise ValueError(f"Incomplete prefix in {path}")
                    mass = prefix_mass.max()
                prefix = 0 if mass == 0 else 1 if mass < 16 else 2
            else:
                # Without a packet the non-strict group has unknown precursor size.
                prefix = 0 if row["strict"] else None
            self.groups[row["material"], row["T"], prefix].append(i)
        self.begin_stage("local", 0)

    def begin_stage(self, kind, draws):
        self.pending = []
        self.remaining = defaultdict(list)

    def indices(self, batch, steps, kind, balanced):
        pairs = []
        for j in range(batch):
            if balanced:
                if not self.pending:
                    self.pending = list(self.groups)
                    self.rng.shuffle(self.pending)
                key = self.pending.pop()
                if not self.remaining[key]:
                    self.remaining[key] = self.rng.permutation(self.groups[key]).tolist()
                i = self.remaining[key].pop()
            else:
                i = int(self.rng.integers(len(self.items)))
            fixed = kind == "origin" or (balanced and j % 2 == 0)
            t = 0 if fixed else int(self.rng.integers(STEPS - steps + 1))
            pairs.append((i, t))
        return pairs


def fit(tag, flags, seed, rows, *, device="cuda", stages=None):
    """Match v2's optimizer, stage budgets, checkpoint schema and full BPTT."""
    dest = P / "long" / tag
    dest.mkdir(parents=True, exist_ok=True)
    weights = dest / "weights.pt"
    cfg = config(**flags)
    if (dest / "done.json").is_file():
        saved = read(dest / "run.json")
        if saved["config"] != vars(cfg) or {s["seed"] for s in saved["sources"]} != {
                r["parent"] for r in rows}:
            raise ValueError(f"Training pool or config changed for {tag}")
        return weights
    torch.manual_seed(seed)
    specs, groups = training_panels([field(r) for r in rows], "cpu")
    if set(groups) != {8} or any(s["history_fields"] != HISTORY or s["forecast_steps"] != STEPS
                                 or s["n_atoms"] != 2048 for s in specs):
        raise ValueError("Incompatible training panels")
    sampler = Sampler(groups[8], specs, seed, rows=rows)
    model = WorldModel(cfg).to(device)
    model.calibrate(x.to(device) for x, _ in groups[8])
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    stages = stages or curriculum.schedule(STEPS)
    beta = Beta(operator=0)
    meta = dict(format=data.FORMAT, time_unit="ps", config=vars(cfg), seed=seed, sources=specs,
                beta=vars(beta), correlation_weight=.3, coherence_weight=.35 if cfg.coherence_loss else 0.,
                balanced=True, block_steps=16, loss_all_steps=True,
                origin_parents=[s["seed"] for s in specs], strict_origin=False, precursor=False,
                plan=[dict(updates=u, batch=b, sampling=k, **timing(HISTORY, n)) for n,u,b,k in stages],
                total_trajectory_steps=sum(n*u*b for n,u,b,_ in stages), **CLOCK)
    update, first, peak = 0, 0, 0.
    resume = dest / "resume.pt"
    if resume.exists():
        last = torch.load(resume, map_location="cpu", weights_only=True)
        if meta != last["meta"]:
            raise ValueError(f"Changed training inputs for {tag}")
        model.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
        sampler.rng.bit_generator.state = last["numpy_rng"]
        torch.set_rng_state(last["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(last["cuda_rng"])
        update, first, peak = last["updates"], last["stage"], last["peak"]
    publish(dest / "run.json", meta)
    start = time.monotonic()
    with (dest / "metrics.jsonl").open("a") as log:
        for index, (n, updates, batch, kind) in enumerate(stages):
            if index < first:
                continue
            sampler.begin_stage(kind, updates * batch)

            def backward(packed, warm):
                x = packed[:, :-1].view(len(packed), HISTORY + n, 512, 2, 44)
                stats = objective(model, x, packed[:, -1], HISTORY, beta, warm=warm,
                                  correlation_weight=.3, checkpoint_steps=16 if n > 80 else 0)
                stats[0].backward()
                return stats.detach()

            runner = GraphStep(model, backward, supported=n <= 80 and updates >= 30)
            for j in range(updates):
                pairs = sampler.indices(batch, n, kind, True)
                packed = sampler.batch(pairs, n, device)
                warm = min(1., (update + 1) / 50)
                lr = (.0015 if index == 0 else .0004 if index == 1 else .00014) * warm
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                stats = runner(packed, warm, n)
                norm = float(clip_gradients(model.parameters()))
                if not torch.isfinite(stats).all() or stats[5] > cfg.bits + .002:
                    raise FloatingPointError(f"Bad objective or rate at {update+1}")
                peak = max(peak, norm)
                opt.step()
                update += 1
                entry = dict(**timing(HISTORY, n), stage=index+1, sampling=kind, update=update,
                             batch=batch, elapsed=time.monotonic()-start, grad=norm, lr=lr,
                             origins=pairs, **dict(zip(METRICS, stats.tolist())))
                print(json.dumps(entry, allow_nan=False), file=log, flush=True)
                if j == 0 or (j+1) % 25 == 0 or j+1 == updates:
                    print(tag, update, n, entry["loss"], norm, flush=True)
            del runner
            trained = max(s[0] for s in stages[:index+1])
            tmp = dest / "stage.tmp"
            state = dict(model=model.state_dict(), updates=update, stage=index+1, peak=peak)
            torch.save(dict(**meta, **state, trained_steps=trained, trained_ps=STEP_PS*trained), tmp)
            tmp.replace(weights)
            stage_path = dest / f"stage-{index+1}.pt"
            if not stage_path.exists():
                stage_path.hardlink_to(weights)
            torch.save(dict(**state, meta=meta, optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                            numpy_rng=sampler.rng.bit_generator.state), tmp)
            tmp.replace(resume)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError(tag)
    publish(dest / "done.json", dict(tag=tag, updates=update, seed=seed, peak=peak, **CLOCK))
    return weights


def quench_record(row):
    x, meta, ticks = data.load(field(row))
    if meta["split"] != "test" or meta["seed"] != row["parent"]:
        raise ValueError("Incorrect quench test split")
    with np.load(packet(row)) as a:
        np.testing.assert_array_equal(ticks[0], a["timesteps"])
        start = int(a["forecast_origin"]) + 1
        truth = a["targets"][start:start + STEPS]
        if start != 37 or truth.shape != (STEPS, 7):
            raise ValueError("Incomplete 2 ps quench forecast")
    return (row["parent"], row["material"], row["T"], x[0, :HISTORY].copy(),
            meta["pitch_r0"], truth, None, row["strict"])


def evaluate_quench(tag, path, test, draws=16, device="cuda"):
    """Use the original frozen readers on a separate, variable-size test panel."""
    out = P / "eval" / tag / "quench"
    out.mkdir(exist_ok=True, parents=True)
    if (out / "done.json").exists():
        if read(out / "done.json")["test_parents"] != [r["parent"] for r in test]:
            raise ValueError(f"Quench test panel changed for {tag}")
        return
    model, ck = restore(path, device)
    # Quench training deliberately excludes the original structural reader cohort.
    seeds = torch.load("growth/structural.pt", weights_only=True, map_location="cpu")["sources"]
    old = [dict(seed=s) for s in seeds]
    if {r["parent"] for r in test} & ({s["seed"] for s in ck["sources"]} | set(seeds)):
        raise ValueError("Quench test parent used for training")
    spatial = evaluation.restore_meter("rate/spatial.pt", old, device).eval().requires_grad_(False)
    structural = evaluation.readout.restore(device, old)
    local = meter.restore(device)
    rows, prices = [], []
    size = max(1, 32 // draws)
    for offset in range(0, len(test), size):
        group = [quench_record(r) for r in test[offset:offset+size]]
        counts, bits, graph = evaluation.simulate(
            model, group, spatial, structural, local, draws, 71942+offset, device)
        for j, (parent, material, temp, _, _, truth, _, strict) in enumerate(group):
            meta = dict(parent=parent, material=material, temperature=temp, arm=tag, seed=ck["seed"],
                        panel="quench", strict=strict, draws=draws, **CLOCK)
            prices.append(dict(**meta, **dict(zip(("state_bits_per_site", "env_bits", "step_bits",
                                "sample_fixed_bits", "sample_step_bits"), bits[j]))))
            ref = evaluation.labels(truth, evaluation.COLUMNS)
            pred = evaluation.labels(counts[j], evaluation.OBS)
            gr = graph[j]
            if not np.isfinite(gr).all():
                raise FloatingPointError(parent)
            for cut in (1, 5, 10, 20, 50):
                pred["graph", f"{cut}%"] = evaluation.onset(gr[..., 0], 2048*cut/100)
            pred["graph", "largest30"] = evaluation.onset(gr[..., 1], 30)
            for k in (8, 15, 30):
                pred["graph", f"core{k}"] = evaluation.onset(gr[..., 2], k)
                pred["graph_single", f"core{k}"] = evaluation.onset(gr[..., 2], k, False)
            for (name, event), v in pred.items():
                rows.append(evaluation.point(meta, name, event, v, ref["structural", event]))
            np.savez_compressed(out / f"{parent}.npz", counts=counts[j], columns=evaluation.OBS,
                                graph=gr, **meta)
    frame = pd.DataFrame(rows)
    points, scores = evaluation.temperature_table(frame)
    for name, table in (("parents", frame), ("points", points), ("scores", scores),
                        ("prices", pd.DataFrame(prices))):
        table.to_csv(out / f"{name}.csv", index=False)
    publish(out / "done.json", dict(**CLOCK, draws=draws, parents=len(test), tag=tag,
            test_parents=[r["parent"] for r in test], checkpoint=str(path), connected=True,
            trained_steps=ck["trained_steps"], trained_ps=ck["trained_ps"]))


@contextmanager
def locked(name):
    import fcntl  # H200 workers run on Linux.
    Path("logs").mkdir(exist_ok=True)
    with (Path("logs") / f"{name}.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def ensure_readers():
    with locked("v3-meter"):
        for name in ("growth/structural.pt", "growth/reference/test", "rate/spatial.pt",
                     "information/prefix"):
            reuse(Path(name), (root.parent / name for root in PREVIOUS))
        if not reuse(P / "connectivity.pt", (p / "connectivity.pt" for p in PREVIOUS[:1])).exists():
            archive = [r for r in read(P / "cases.json") if r["split"] == "train"
                       and r["pool"] in ("legacy", "within")]
            for r in archive:
                previous(f"edges/{r['parent']}.npz")
            meter.fit(archive)
            torch.cuda.empty_cache()


def jobs():
    names = list(ARMS)
    panel = P / "v3_quench_data.json"
    if not panel.is_file() or {r["split"] for r in read(panel)} != {"train", "test"}:
        names.remove("v3_quench96")
    return [(name, STEPS, ARMS[name]) for name in names]


def arm(name, seed):
    quench = name == "v3_quench96"
    rows = read(P / ("v3_quench_data.json" if quench else "v3_data.json"))
    check_parents(rows)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    if not train or not test or any((r["pool"] == B) != quench for r in rows):
        raise ValueError("Incorrect or incomplete train/test panel")
    ensure_readers()
    tag = f"{name}-{seed}"
    with locked(tag):
        print("START", tag, len(train), ARMS[name], flush=True)
        path = fit(tag, ARMS[name], seed, train)
        torch.cuda.empty_cache()
        if quench:
            evaluate_quench(tag, path, test, draws=16)
        else:
            for panel, draws in (("valid", 16), ("legacy", 4)):
                evaluation.evaluate(tag, path, panel=panel, draws=draws, connected=True)
                torch.cuda.empty_cache()


def run(slot):
    seed = SEEDS[slot]
    for name, _, _ in jobs():
        arm(name, seed)


def prepare_quench(workers=12):
    quench_rows = [r for r in campaign_rows() if r["pool"] == B]
    if not quench_rows:
        raise ValueError(f"No {B} packets found in {PACKETS}")
    check_parents(quench_rows)
    if workers == 1:
        quench = list(map(expand, quench_rows))
    else:
        with ProcessPoolExecutor(workers) as pool:
            quench = list(pool.map(expand, quench_rows))
    publish(P / "v3_quench_data.json", quench)
    print("READY quench-only", len(quench), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--quench-only", action="store_true")
    prep.add_argument("--workers", type=int, default=5)
    commands.add_parser("run").add_argument("slot", type=int, choices=(0, 1))
    single = commands.add_parser("arm")
    single.add_argument("name", choices=ARMS)
    single.add_argument("seed", type=int)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.quench_only:
            prepare_quench(workers=args.workers)
        else:
            prepare(workers=args.workers)
        return
    frac = os.environ.get("FIBWM_MEM_FRAC")
    if frac is not None:
        torch.cuda.set_per_process_memory_fraction(float(frac))
    elif torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 80_000_000_000:
        torch.cuda.set_per_process_memory_fraction(.35)
    if args.command == "run":
        run(args.slot)
    else:
        arm(args.name, args.seed)


if __name__ == "__main__":
    main()
