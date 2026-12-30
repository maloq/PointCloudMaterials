"""HypoWM v8.0 skewed EAM bank and discovery experiment."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from hypowm import (CoherentPhaseOperator, HypoConfig, OracleItem, PhaseState,
                    calibrate_operator, coherence_diagnostics, u_from_dt)
from hypowm.discover import (Library, evaluate_library_2d_6d, run_hybrid_ab, run_variant_a,
                             run_variant_b, train_baseline_erm, training_lags, transplant_matrix)
from hypowm.mdl import core_bits
from tools.md.fast_eam_gpu import bulk_bcc as _bulk_bcc, bulk_fcc


LIQUID = (("Al_liquid", "Al", "liquid", 980), ("Ni_liquid", "Ni", "liquid", 1850),
          ("Fe_liquid", "Fe", "liquid", 1950))
RARE = (("R1_Al_small_seed", "Al", "small_seed", 830),
        ("R2_Al_large_seed", "Al", "large_seed", 720),
        ("R3_Al_slab_grow", "Al", "slab", 760),
        ("R4_Al_slab_melt", "Al", "slab", 1080),
        ("R5_Ni_FCC_slab", "Ni", "slab", 1250),
        ("R6_Fe_BCC_slab", "Fe", "slab", 1200))


def _constant_n_seed_or_slab(material, n, kind, seed):
    """Select complete B2 pairs so reordering the core preserves alternating types."""
    from tools.md.generate import MATERIALS

    bcc = material in ("Fe", "AlNi")
    cells = math.ceil((n/(2 if bcc else 4))**(1/3)-1e-10)
    a = MATERIALS[material]["a0"]
    q, box = _bulk_bcc(cells, a) if bcc else bulk_fcc(cells, a*1.02)
    width = 2 if material == "AlNi" else 1
    sites = q.reshape(-1, width, 3)
    d = sites.mean(1)-box/2
    mask = np.zeros(len(sites), bool)
    if kind == "slab":
        mask = np.abs(d[:, 2]) < box[2]/7
    elif kind in ("seed", "small_seed", "large_seed"):
        divisor = {"seed": 4, "small_seed": 5.2, "large_seed": 3.3}[kind]
        mask = np.linalg.norm(d, axis=1) < box[0]/divisor
    elif kind != "liquid":
        raise ValueError(f"Unknown origin geometry {kind}")
    fixed = int(mask.sum())*width
    if fixed >= n:
        raise ValueError("Invalid fixed-size core")
    outer = np.random.default_rng(seed).permutation(sites[~mask])
    x = np.concatenate((sites[mask], outer)).reshape(-1, 3)[:n]
    return x, box, fixed


def _frame(raw):
    return tuple(torch.from_numpy(raw[k]).float() for k in ("q", "v", "box"))


def _types(material, n):
    return np.arange(n, dtype=np.int32) % 2 if material == "AlNi" else None


def _prepare(material, kind, temp, seed, args):
    from tools.md.fast_eam_gpu import FastEAMBatchedGPU, MODE_NPT_ISO, MODE_NVT, thermal_velocities
    from tools.md.generate import MATERIALS

    n = args.atoms
    q, box, fixed = _constant_n_seed_or_slab(material, n, kind, seed)
    types = _types(material, n)
    spec = MATERIALS[material]
    hot = spec["t_hot"]
    with FastEAMBatchedGPU(material, n, seed=seed, device=args.gpu) as md:
        v = thermal_velocities(material, n, hot, seed=seed+1, types=types)
        v[:, :fixed] = 0
        md.set_state(q, v, box, types)
        for k in range(args.melt_blocks):
            md.step_block(20, mode=MODE_NVT, temp_start=hot*(n-fixed)/n)
            if fixed:
                snapshot = md.get_state()
                snapshot["q"][:, :fixed] = q[:fixed]
                snapshot["v"][:, :fixed] = 0
                md.set_state(snapshot["q"], snapshot["v"], box, types, seed=seed+10+k)
        v = thermal_velocities(material, n, temp, seed=seed+2, types=types)
        md.set_state(md.get_state()["q"], v, box, types, seed=seed+3)
        md.step_block(400, mode=MODE_NPT_ISO, temp_start=temp, compressibility=spec["beta"])
        return _frame(md.get_state())


def _simulate(material, kind, temp, seed, args, p_target=0., *, origin=None):
    """Fork from the recorded frame. Pressure jumps begin at the branch point."""
    from tools.md.fast_eam_gpu import FastEAMBatchedGPU, MODE_NPT_ISO
    from tools.md.generate import MATERIALS

    if origin is None:
        origin = _prepare(material, kind, temp, seed, args)
    n = args.atoms
    types = _types(material, n)
    record = dict(material=material, kind=kind, temperature=temp, seed=seed,
                  p_target=p_target, origin=origin,
                  types=None if types is None else torch.from_numpy(types))
    hold = dict(mode=MODE_NPT_ISO, temp_start=temp, p_target=p_target,
                compressibility=MATERIALS[material]["beta"])
    with FastEAMBatchedGPU(material, n, batches=args.branches, seed=seed+4, device=args.gpu) as md:
        q, v, box = (x.double().numpy() for x in origin)
        md.set_state(q, v, box, types)
        prev = q/box[:, None]
        total = np.zeros((args.branches, n, 3))
        ticks = [md.elapsed_steps]
        for j in range(1, args.frames+1):
            md.step_block(100, dt=.001, **hold)
            raw = md.get_state()
            ticks.append(md.elapsed_steps)
            length = raw["box"][:, None]
            frac = raw["q"]/length
            diff = frac-prev
            total += (diff-np.rint(diff))*length
            prev = frac
            if j in (1, 2, 4, 8, args.frames):
                record[j] = (_frame(raw), torch.from_numpy(total).float())
        if not np.all(np.diff(ticks) == 100):
            raise RuntimeError("Misaligned oracle clock")
        record["times"] = torch.tensor(ticks, dtype=torch.float64)*.001
    return record


def _panels(size, single_metal=None):
    rare_count = round(size*.05)
    liquid_count = size-rare_count
    if single_metal:
        liq_spec = next(x for x in LIQUID if x[1] == single_metal)
        rare_specs = tuple(x for x in RARE if x[1] == single_metal)
        train = []
        for i in range(liquid_count):
            temp = (980, 1020, 1060, 1100, 1150)[i % 5] if single_metal == "Al" else liq_spec[3]
            train.append((*liq_spec[:3], temp))
        train.extend(rare_specs[i % len(rare_specs)] for i in range(rare_count))
        same = [(f"{single_metal}_heldout", single_metal, "seed", t)
                for t in ((740, 790, 990) if single_metal == "Al" else (liq_spec[3]-400, liq_spec[3]-200))]
        new = [("Ni_OOD", "Ni", "slab", 1250), ("Fe_OOD", "Fe", "slab", 1200),
               ("Al_8GPa", "Al", "liquid", 800, 80000.)]
        return dict(train=train, in_domain=list((liq_spec, *rare_specs))*2,
                    unseen_same_laws=same*2, unseen_new_laws=new*2)
    ni = round(liquid_count*14/114)
    fe = round(liquid_count*28/114)-ni
    train = []
    for spec, count in zip(LIQUID, (liquid_count-ni-fe, ni, fe)):
        for i in range(count):
            temp = (980, 1020, 1060, 1100, 1150)[i % 5] if spec[1] == "Al" else spec[3]
            train.append((*spec[:3], temp))
    train.extend(RARE[i % 6] for i in range(rare_count))
    same = [(f"{m}_heldout", m, "seed", t) for m, temps in
            (("Al", (790, 990)), ("Ni", (1350, 1600)), ("Fe", (1400, 1650))) for t in temps]
    new = [("Mg_600", "Mg", "liquid", 600), ("AlNi_B2", "AlNi", "slab", 1150),
           ("Al_8GPa", "Al", "liquid", 800, 80000.)]
    return dict(train=train, in_domain=list(LIQUID+RARE)*2,
                unseen_same_laws=same, unseen_new_laws=new*2)


def build_bank(args):
    if min(args.size, args.frames, args.branches) < 1:
        raise ValueError("Use positive size, frames and branches")
    data = dict(atoms=args.atoms, frames=args.frames, branches=args.branches,
                single_metal=getattr(args, "single_metal", None))
    index = 0
    for name, specs in _panels(args.size, getattr(args, "single_metal", None)).items():
        data[name] = []
        parents = {}
        for regime, material, kind, temp, *pressure in specs:
            seed = args.seed+10000*index
            index += 1
            origin = None
            if name == "train" and kind == "liquid":
                key = material, temp
                if key not in parents:
                    parents[key] = _prepare(material, kind, temp, seed, args)
                q, v, box = parents[key]
                rng = torch.Generator().manual_seed(seed+5)
                noise = torch.randn(v.shape, generator=rng)
                noise -= noise.mean(1, keepdim=True)
                origin = q, v+1e-3*noise*(v.norm()/noise.norm()), box
            elif regime == "R4_Al_slab_melt":
                q, v, box = data[name][-1]["origin"]  # immediately preceding paired R3
                origin = q, v*math.sqrt(1080/760), box
            record = _simulate(material, kind, temp, seed, args, *pressure, origin=origin)
            data[name].append(dict(record, regime=regime))
    args.bank.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(args.bank, Path):
        tmp = args.bank.with_suffix(args.bank.suffix + ".tmp")
        torch.save(data, tmp)
        tmp.replace(args.bank)
    else:
        torch.save(data, args.bank)


def _item(model, record, j, s=None):
    types = record.get("types")
    if s is None:
        s = model.initialize(*record["origin"], types=types)
    frame, displacements = record[j]
    end = model.initialize(*frame, types=types)
    states = [PhaseState(*(None if x is None else x[i:i+1] for x in end))
              for i in range(len(end.q))]
    return OracleItem(s, record["times"][j], states, list(displacements.split(1)))


def _training_items(model, record, rollout_steps=3):
    s = model.initialize(*record["origin"], types=record.get("types"))
    return training_lags(model, [_item(model, record, j, s) for j in record if isinstance(j, int)],
                         rollout_steps=rollout_steps)


def _live_oracle(data, args):
    boundary = [r for r in data["train"] if r["kind"] != "liquid"] or data["train"]
    settings = argparse.Namespace(atoms=data["atoms"], branches=data["branches"],
                                  frames=data["frames"], gpu=args.gpu)

    def query(lib, round_idx):
        seed = args.seed+10000000+round_idx*10000
        parent = boundary[round_idx % len(boundary)]
        q, v, box = (x.cpu() for x in parent["origin"])
        ratio = float(np.random.default_rng(seed).uniform(.9, 1.1))
        temp = parent["temperature"]*ratio
        record = _simulate(parent["material"], parent["kind"], temp, seed, settings,
                           origin=(q, v*math.sqrt(ratio), box))
        lib.events.append(dict(phase="live", seed=seed, parent=parent["seed"], temperature=temp))
        return _training_items(lib.model, torch.utils._pytree.tree_map_only(
            torch.Tensor, lambda x: x.to(args.device), record), getattr(args, "rollout_steps", 3))
    return query


def _csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    torch.manual_seed(args.seed)
    data = torch.load(args.bank, map_location=args.device, weights_only=True)
    frames = data["frames"]
    model = CoherentPhaseOperator(HypoConfig(hidden=args.hidden)).to(args.device)
    train = [_training_items(model, x, args.rollout_steps) for x in data["train"]]
    calibrate_operator(model, [lags[0].state0 for lags in train])
    reference = core_bits(model)
    names = ("in_domain", "unseen_same_laws", "unseen_new_laws")
    panels = {name: [_item(model, x, frames) for x in data[name]] for name in names}
    step = [_item(model, x, 1) for x in data["in_domain"]]
    opts = dict(updates=args.updates, lr=args.lr, epsilon=args.epsilon, draws=args.draws,
                rollout_steps=args.rollout_steps)
    args.out.mkdir(parents=True, exist_ok=True)
    trajectory = args.out/"pareto_trajectory.jsonl"

    def report(lib, stage):
        metrics = evaluate_library_2d_6d(lib, panels["in_domain"],
                                         panels["unseen_same_laws"]+panels["unseen_new_laws"],
                                         step_bank=step, core_bits_ref=reference,
                                         num_simulations=len(train)+sum(e["phase"] == "live" for e in lib.events))
        with trajectory.open("w" if stage == "initial" else "a", encoding="utf-8") as f:
            print(json.dumps(dict(stage=stage, arm=args.arm, **metrics)), file=f)
        return metrics

    report(Library(model, model.ell_ref.new_zeros(1, model.cfg.code_dim),
                   args.epsilon, args.draws), "initial")
    if args.arm in ("B0", "B1"):
        lib = train_baseline_erm(model, train, balanced_cells=args.arm == "B1", **opts)
    elif args.arm == "A":
        lib = run_variant_a(model, train, report=report, **opts)
    else:
        fn = run_variant_b if args.arm == "B" else run_hybrid_ab
        live = _live_oracle(data, args) if args.live_oracle else None
        lib = fn(model, train, live_oracle_fn=live, rounds=args.rounds, report=report, **opts)
    metrics = report(lib, "final")
    errors, profiles, coverage = [], [], {}
    for name, bank in panels.items():
        panel = metrics if name == "in_domain" else evaluate_library_2d_6d(lib, bank)
        coverage[name] = panel["G"]
        for result in panel["regimes"]:
            j = result["j"]
            record = data[name][j]
            errors.append(dict(panel=name, regime=record.get("regime", ""), p_target=record.get("p_target", 0.),
                               material=record["material"], kind=record["kind"],
                               temperature=record["temperature"], **result))
            s = bank[j].state0
            z = lib.codes[result["hypothesis"]]
            with torch.no_grad():
                horizon = model.predict_coherence(s, z)
                for u in (u_from_dt(s, record["times"][1]), horizon):
                    d = coherence_diagnostics(model, s, u, z)
                    profiles.append(dict(panel=name, j=j, u=float(u), u_coh=float(horizon),
                                         **{k: float(v) for k, v in d.items()}))
    _csv(args.out/"regime_errors.csv", errors, list(errors[0]))
    _csv(args.out/"coherence_profile.csv", profiles, list(profiles[0]))
    errors_by_source = lib.transplant_matrix or transplant_matrix(lib, train)[0]
    matrix = [dict(source=i, target=j, E_rel=e) for i, row in enumerate(errors_by_source)
              for j, e in enumerate(row)]
    _csv(args.out/"transplant_matrix.csv", matrix, ["source", "target", "E_rel"])
    num_sims = len(train)+sum(e["phase"] == "live" for e in lib.events)
    ckpt_tmp = args.out/"checkpoint.pt.tmp"
    torch.save(dict(state_dict=model.state_dict(), codes=lib.codes.detach().cpu(),
                    hidden=args.hidden, epsilon=args.epsilon, arm=args.arm,
                    seed=args.seed, core_bits_ref=reference, num_simulations=num_sims), ckpt_tmp)
    ckpt_tmp.replace(args.out/"checkpoint.pt")
    summary = dict(arm=args.arm, seed=args.seed, coverage=coverage, events=lib.events,
                   core_bits_ref=reference, u_max=model.cfg.u_max, num_simulations=num_sims,
                   codes=lib.codes.tolist(), history_frames=1, history_ps=0.,
                   forecast_frames=frames, forecast_ps=float(data["train"][0]["times"][-1]),
                   **metrics)
    sum_tmp = args.out/"summary.json.tmp"
    sum_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sum_tmp.replace(args.out/"summary.json")


def eval_transfer(args):
    """Evaluate a trained checkpoint zero-shot on a different atom-count or longer-horizon bank."""
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    data = torch.load(args.bank, map_location=args.device, weights_only=True)
    frames = data["frames"]
    model = CoherentPhaseOperator(HypoConfig(hidden=ckpt["hidden"])).to(args.device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    lib = Library(model, ckpt["codes"].to(args.device), args.epsilon or ckpt["epsilon"], args.draws)
    names = ("in_domain", "unseen_same_laws", "unseen_new_laws")
    panels = {name: [_item(model, x, frames) for x in data[name]] for name in names}
    step = [_item(model, x, 1) for x in data["in_domain"]]
    metrics = evaluate_library_2d_6d(lib, panels["in_domain"],
                                     panels["unseen_same_laws"]+panels["unseen_new_laws"],
                                     step_bank=step, core_bits_ref=ckpt.get("core_bits_ref"),
                                     num_simulations=ckpt.get("num_simulations"))
    rows, cov = [], {}
    for name, bank in panels.items():
        p = metrics if name == "in_domain" else evaluate_library_2d_6d(lib, bank)
        cov[name] = p["G"]
        for r in p["regimes"]:
            rec = data[name][r["j"]]
            rows.append(dict(panel=name, regime=rec.get("regime", ""), material=rec["material"],
                             kind=rec["kind"], temperature=rec["temperature"], **r))
    args.out.mkdir(parents=True, exist_ok=True)
    _csv(args.out/"transfer_errors.csv", rows, list(rows[0]))
    out = dict(checkpoint=str(args.checkpoint), bank=str(args.bank), atoms=data["atoms"],
               forecast_ps=float(data["train"][0]["times"][-1]), coverage=cov, **metrics)
    (args.out/"transfer_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-bank", help="Generate the 95/5 FastEAM torture bank on CUDA")
    experiment = commands.add_parser("run", help="Fit and score one discovery arm")
    xfer = commands.add_parser("eval-transfer", help="Zero-shot N-scaling / horizon transfer audit")
    for p in (build, experiment, xfer):
        p.add_argument("--bank", type=Path, required=True)
    for p in (build, experiment):
        p.add_argument("--seed", type=int, default=8000)
        p.add_argument("--gpu", type=int, default=0, help="FastEAM device index")
    build.add_argument("--atoms", type=int, default=2048)
    build.add_argument("--size", type=int, default=120)
    build.add_argument("--branches", type=int, default=4)
    build.add_argument("--frames", type=int, default=24)
    build.add_argument("--melt-blocks", type=int, default=300)
    build.add_argument("--single-metal", choices=("Al", "Ni", "Fe"), default=None)
    experiment.add_argument("--live-oracle", action="store_true",
                            help="Fork a fresh FastEAM boundary probe each B or AB round")
    experiment.add_argument("--arm", choices=("B0", "B1", "A", "B", "AB"), required=True)
    experiment.add_argument("--out", type=Path, required=True)
    experiment.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    experiment.add_argument("--hidden", type=int, default=96)
    experiment.add_argument("--updates", type=int, default=64)
    experiment.add_argument("--rounds", type=int, default=4)
    experiment.add_argument("--draws", type=int, default=8)
    experiment.add_argument("--epsilon", type=float, default=.5)
    experiment.add_argument("--lr", type=float, default=.002)
    experiment.add_argument("--rollout-steps", type=int, default=3)
    xfer.add_argument("--checkpoint", type=Path, required=True)
    xfer.add_argument("--out", type=Path, required=True)
    xfer.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    xfer.add_argument("--draws", type=int, default=8)
    xfer.add_argument("--epsilon", type=float, default=None)
    args = parser.parse_args()
    if args.command == "run" and args.live_oracle and args.arm not in ("B", "AB"):
        parser.error("--live-oracle requires --arm B or AB")
    {"build-bank": build_bank, "run": run, "eval-transfer": eval_transfer}[args.command](args)


if __name__ == "__main__":
    main()
