"""Evaluate LagWM v7.0 or PhaseWM v8.3 on raw particle histories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

from lagwm import STEP_PS, HISTORY, HORIZON, timing, LagrangianSimulator
from lagwm.data import check_clock, read_archive
from lagwm.neighbors import cell_list_radius_graph, spacing, CUTOFF, checked_graph, image
from lagwm.geometry import geometry_and_weights
from lagwm.train import load_model as load_lagrangian
from phasewm import PhaseOperator, PhaseSimulator
from phasewm.simulate import load_model as load_phase
from . import _gpu_fields as gpu_fields, _v70_law as pe
from ._v70_meter import geometry

DATA = Path("/data/liquid_v4_al_v2/ttt40_bench")
LAW = "law_eval_raw_hists_51.npz"


def _simulator(model, graphs=True):
    if isinstance(model, PhaseOperator):
        return PhaseSimulator(model)
    return LagrangianSimulator(model, graphs)


def load_any_simulator(weights_path, device):
    """Return the checkpoint's model and its streaming simulator."""
    version = torch.load(weights_path, map_location="cpu", weights_only=True).get("version")
    if version == "7.0":
        model = load_lagrangian(weights_path, device)
    elif str(version).startswith(("8.3", "v8.3")):
        model = load_phase(weights_path, device)
    else:
        raise ValueError(f"Unsupported checkpoint version {version!r}")
    return model, _simulator(model)


def _hold_options(sim, material, temperature):
    # Multi-temperature checkpoints have no fixed protocol. Use the MD hold
    # for the current case, just as when constructing the training bank.
    if isinstance(sim, PhaseSimulator) and getattr(sim.model, "checkpoint_protocol", None) is None:
        from .v83_experiment import protocol_for
        return dict(protocol=protocol_for(material, temperature))
    return {}


def _identity(p):
    return p["material"], p["kind"], p["param"], p["T_hold"]


def _record(md, steps, hold, skip=0):
    frames, ticks = [], []
    for i in range(skip+HISTORY+1):
        if i:
            md.step_block(100, **hold)
        if i >= skip:
            st = md.get_state()
            frames.append((st["q"] % st["box"][:, None], st["v"], st["box"]))
            ticks.append(md.elapsed_steps)
    if ticks[0] != steps+100*skip:
        raise ValueError("Unexpected MD origin")
    check_clock(np.asarray(ticks)*.001, HISTORY+1)
    return tuple(np.stack(a, 1) for a in zip(*frames))


def _law_prefix(test, mat, kind, r, temp, n, seed):
    """Same template, constraints and RNG restarts as the MD reference, stopping at t0."""
    from tools.md import fast_eam_gpu as md
    from tools.md.generate import MATERIALS
    spec = MATERIALS[mat]
    q, box, m = pe._template(md, spec, mat, kind, r, seed)
    hot, blocks = (2950., 320) if spec["lattice"] == "bcc" else (spec["tm_est"]*1.25, 240)
    end = min(temp, pe.BENCHMARK_SPECS[mat]["Tm"]*.9)
    def velocities(t, offset):
        return md.thermal_velocities(mat, pe.ATOMS, t, batches=n, seed=seed+offset)
    with md.FastEAMBatchedGPU(mat, pe.ATOMS, batches=n, seed=seed+11, device=0) as sim:
        v = velocities(hot, 1)
        v[:, :m] = 0
        sim.set_state(q, v, box)
        for k in range(-blocks, 100):
            t = (hot if k < 0 else hot+(end-hot)*((k+.5)/100))*max(.25, (pe.ATOMS-m)/pe.ATOMS)
            sim.step_block(20, mode=md.MODE_NVT, temp_start=t, tau_t=.06)
            if m:
                st = sim.get_state()
                st["q"][:, :m], st["v"][:, :m] = q[:m], 0
                sim.set_state(st["q"], st["v"], st["box"], seed=seed+k+(100+blocks if k < 0 else 600))
        st = sim.get_state()
        sim.set_state(st["q"], velocities(temp, 999), st["box"], seed=seed+1234)
        hold = dict(mode=md.MODE_NPT_ISO, temp_start=temp, tau_p=.5, compressibility=spec["beta"])
        sim.step_block(400, tau_t=.08, **hold)
        return _record(sim, 400, hold)


def _ttt_prefix(mat, T, seeds, n):
    from tools.md.fast_eam_gpu import FastEAMBatchedGPU, MODE_NPT_ISO, thermal_velocities
    from tools.md.generate import MATERIALS, init_bulk, melt_and_verify
    spec = MATERIALS[mat]
    q, box, _, types = init_bulk(mat, n)
    seed = int(seeds[0])
    v = thermal_velocities(mat, n, spec["t_hot"], batches=len(seeds), seed=seed, types=types)
    with FastEAMBatchedGPU(mat, n, batches=len(seeds), seed=seed+17, device=0) as sim:
        sim.set_state(q, v, box, types)
        melt_and_verify(sim, mat, seed)
        hold = dict(mode=MODE_NPT_ISO, dt=.001, tau_t=.1, tau_p=.5, compressibility=spec["beta"])
        sim.step_block(20000, temp_start=spec["t_hot"], temp_end=T, **hold)
        if mat == "Fe":
            sim.step_block(110000, temp_start=T, temp_end=T, **hold)
        return tuple(x.astype(np.float32) for x in _record(sim, sim.elapsed_steps,
                                                           dict(hold, temp_start=T, temp_end=T), 4))


def _save_cache(path, rows):
    arrays = dict(time_ps=np.arange(HISTORY+1)*STEP_PS, **timing())
    keys = []
    for i, (key, data) in enumerate(rows):
        keys.append(key)
        arrays.update({f"{name}_{i}": value for name, value in zip(("q", "v", "box"), data)})
    if not keys:
        raise FileNotFoundError(f"No inputs for {path.name}")
    np.savez(path, keys=json.dumps(keys), **arrays)


def cache_raw(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.suite in ("law", "all"):
        _save_cache(args.out/LAW, ((case[:5], _law_prefix(*case)) for case in pe._schedule(args.materials)))
    if args.suite in ("ttt40", "all"):
        def rows(mat):
            for file in sorted((args.data/mat).glob("T*.npz")):
                with np.load(file) as packet:
                    T = float(packet["T"])
                    yield T, _ttt_prefix(mat, T, packet["seeds"], int(packet["n_atoms"]))
        for mat in args.materials:
            _save_cache(args.out/f"ttt40_raw_hists_{mat}.npz", rows(mat))


def _read(cache, i, device):
    check_clock(cache["time_ps"], HISTORY+1)
    values = tuple(torch.as_tensor(cache[f"{name}_{i}"], device=device) for name in ("q", "v", "box"))
    key = f"types_{i}"
    tags = torch.as_tensor(cache[key], device=device).expand(len(values[0]), -1) if key in cache else None
    return *values, tags


def _project(x, side, r0, types):
    q, v, box = x
    return gpu_fields.project_trajectory(q, box, velocities=v, r0=r0, side=side, device=q.device,
        vel_fields=True, types=types, chem_fields=types is not None)


def _diagnostics(q, v, box, initial_v, initial_box):
    n = q.size(1)
    frac = q/box[:, None]
    if n > 16384:
        idx, over = cell_list_radius_graph(frac, (CUTOFF+1e-4)*spacing(n), 64)
        if over:
            raise FloatingPointError("Incomplete diagnostic graph")
    else:
        idx = checked_graph(frac)
    _, r, w, _ = geometry_and_weights(frac, idx)
    nearest = r.masked_fill(w == 0, CUTOFF).amin(2)
    return dict(v2_ratio=float((v.square().mean((1, 2))/initial_v.square().mean((1, 2))).mean()),
                box_ratio=float((box/initial_box).mean()), min_pair_rnn=float(nearest.min()),
                u065=float((nearest < .65).float().mean()))


class LagrangianRolloutRunner:
    """Retain six-frame windows once and project the same draws on every grid."""
    @classmethod
    def from_checkpoint(cls, weights_path, device, **kwargs):
        model, sim = load_any_simulator(weights_path, device)
        return cls(model, simulator=sim, **kwargs)

    def __init__(self, model, side=13, tile=8, ref_meter=None, graphs=True, *, simulator=None):
        self.model, self.side, self.tile = model.eval(), side, tile
        self.sim = simulator if simulator is not None else _simulator(model, graphs)
        self.device = next(model.parameters()).device
        self.observe = None
        self.cfg = SimpleNamespace(vel_fields=True, chem_fields=False)
        if ref_meter:
            ck = torch.load(ref_meter, map_location="cpu", weights_only=True)
            self.cfg = pe.checkpoint_config(ck.get("meta", ck)["config"])
            reader = pe.meter.Meter().to(self.device).eval()
            reader.load_state_dict(ck["graph"])
            self.observe = pe.ObserveGraph(None, reader)

    def adapter(self, side):
        return SimpleNamespace(side=side, model=SimpleNamespace(cfg=self.cfg), observe=self.observe)

    @torch.inference_mode()
    def windows(self, q, v, box, times, draws=1, types=None, seed=0, **options):
        indices = [round(t/STEP_PS) for t in times]
        if min(indices) < 1 or any(abs(i*STEP_PS-t) > 1e-6 for i, t in zip(indices, times)):
            raise ValueError("Snapshot off the 0.1 ps grid")
        parts = defaultdict(list)
        for start in range(0, draws*len(q), self.tile):
            ids = torch.arange(start, min(start+self.tile, draws*len(q)), device=q.device)//draws
            batch = tuple(x[ids].float() for x in (q, v, box))
            tail = [a[:, -6:] for a in batch]
            parts[0].append(tail)
            elapsed = 0
            for block in self.sim.stream(*batch, max(indices), types=None if types is None else types[ids],
                                         seed=seed+start*10007, **options):
                size = block[0].size(1)
                joined = [torch.cat(a, 1) for a in zip(tail, block)]
                for t, i in zip(times, indices):
                    if elapsed < i <= elapsed+size:
                        parts[t].append([x[:, i-elapsed:i-elapsed+6].clone() for x in joined])
                tail = [x[:, -6:] for x in joined]
                elapsed += size
        return {t: tuple(torch.cat(a) for a in zip(*xs)) for t, xs in parts.items()}

    def initial(self, q, v, box, side, types=None, expected=None, *, full=False):
        scales, fields = [], []
        for i in range(len(q)):
            r0 = float(gpu_fields.estimate_r0(q[i, -1], box[i, -1], device=q.device))
            scales.append(r0)
            fields.append(_project([x[i] if full else x[i, -2:] for x in (q, v, box)], side, r0,
                                   None if types is None else types[i]))
        fields = torch.stack(fields)
        if expected is not None:
            got = pe.universal_invariants(fields[:, -1])
            exp = torch.as_tensor(expected, device=q.device).float()
            if not torch.isfinite(got).all():
                raise ValueError("Nonfinite projected initial invariants")
            # Pre-v6.1 cached packets used subsampled estimate_r0(:512), shifting boundary cells slightly.
            torch.testing.assert_close(got, exp, atol=1.0, rtol=1.0)
        return scales, fields if full else fields[:, -1]

    @torch.inference_mode()
    def measure(self, windows, mat, times, scales, side, draws, types=None):
        from . import gpu_labels

        outputs, atoms = [], []
        for t in (0, *times):
            q, v, box = windows[t]
            labels = gpu_labels.label_trajectories(q, box, mat, side)
            counts = labels[:, -1, 0].float()
            atoms.append(counts)
            fields = torch.stack([_project((q[i], v[i], box[i]), side, scales[i//draws],
                        None if types is None else types[i//draws]) for i in range(len(q))])
            if self.observe is not None:
                pitch = windows[0][2][:, -1, 0]/(side*q.new_tensor(scales).repeat_interleave(draws))
                cfg = self.cfg
                geo = geometry(side, pitch, cfg.interaction_r0, cfg.noise_r0, cfg.noise_mix)
                counts, z = self.observe.measure(fields, geo)
            else:
                ids = gpu_labels.crystal_components(q[:, -1].double(), box[:, -1].double(), mat)[0]
                bins = ((q[:, -1, :, 2]/box[:, -1, 2:])*side).floor().long()%side
                z = q.new_zeros(len(q), side).scatter_add_(1, bins, (ids > 0).float())
            start = 6 if types is not None else 4
            outputs.append((counts, z, pe.universal_invariants(fields[:, -1]),
                            fields[:, -1, ..., start:start+6].flatten(-2)))
        result = (*outputs[0][:2], *(torch.stack(a, 1) for a in zip(*outputs[1:])))
        delta = atoms[times.index(12)+1 if times == pe.FRONT else -1] - atoms[0]
        diag = _diagnostics(q[:, -1], v[:, -1], box[:, -1], windows[0][1][:, -1], windows[0][2][:, -1])
        if times == pe.FRONT:
            diag["steinhardt_v_front"] = float((delta*windows[0][2][:, -1, 0]).mean()/(24*q.size(2)))
        else:
            diag.update(steinhardt_dN_40ps=float(delta.mean()), steinhardt_p_grow=float((delta>350).float().mean()))
        return result, diag


def _universal(row, result, p, times, side, axis, pool, profiles, info):
    """Symmetric metrics for an atomic-only run without a reference neural meter."""
    sp = p["proj"][side]
    front = times == pe.FRONT
    t = 12 if front else 40
    i, j = times.index(t), list(sp["key_ps"]).index(t)
    inv, vel = result[4:]
    md = torch.as_tensor(sp["key_inv"], device=inv.device)
    inv = inv.to(md.dtype)
    row.update(pe.gpu_w1_errors(inv[:, i], md[:, j], axis["contrast"]))
    init = pe.universal_phi(torch.as_tensor(sp["t0_inv"], device=inv.device), axis)
    phases = []
    for key, x, k in (("md", md, j), ("wm", inv, i)):
        phi = pe.universal_phi(x, axis)
        phases.append(phi[:, k])
        row[key+("_v_univ" if front else "_dPhi_40ps")] = (phi[:, k].mean()-init.mean())*(
            p["box_L"]/24 if front else 1)
        if front:
            index = f"{info['model']}:{info['seed']}:{side}:{p['material']}:{p['T_hold']}"
            curves = [a.reshape(len(a), -1, side).mean((0, 1)) for a in (init, *phi.unbind(1))]
            profiles[index][key+"_phi_univ_z"] = torch.stack(curves).tolist()
    ref = torch.as_tensor(sp["key_vel"][:, j], device=inv.device)
    row.update(pe.velocity_coord_coupling((md[:, j], inv[:, i]), (ref, vel[:, i].to(ref.dtype)),
                                          phases, pool=pool))
    return {k: float(x) if torch.is_tensor(x) else x for k, x in row.items()}


@torch.inference_mode()
def law_eval(args):
    sym = pd.read_pickle(args.sym_cache)
    runner = LagrangianRolloutRunner.from_checkpoint(args.weights, args.device, tile=args.tile,
                                                      ref_meter=args.ref_meter)
    label = args.model or ("v83" if isinstance(runner.sim, PhaseSimulator) else "v70")
    tables, law, histories, diagnostics, profiles = [[], [], []], [], [], [], {}
    coupling = defaultdict(list)
    axes = {s: pe.fit_universal_axes(sym["C"], s, args.device) for s in args.sides}
    scales = {s: pe.fit_law_scales(sym, s, args.device) for s in args.sides}
    lookup = {_identity(p): p for t in "ABC" for p in sym[t]}
    with np.load(args.raw/LAW) as cache:
        for i, (test, *identity) in enumerate(json.loads(str(cache["keys"]))):
            packet = lookup[tuple(identity)]
            mat = packet["material"]
            q, v, box, tags = _read(cache, i, args.device)
            initial = {s: runner.initial(q, v, box, s, tags, packet["proj"][s]["t0_inv"], full=True)
                       for s in args.sides}
            times = pe.FRONT if test == "C" else (20, 40)
            windows = runner.windows(q, v, box, times, args.draws, tags, args.seed+i*1000003,
                                     **_hold_options(runner.sim, mat, packet["T_hold"]))
            for s in args.sides:
                adapter = runner.adapter(s)
                r0, fields = initial[s]
                info = dict(model=label, seed=args.seed, side=s, operator_step_ps=STEP_PS)
                pr = dict(packet["proj"][s], hists=fields)
                p = dict(packet, proj={s: pr})
                result, diag = runner.measure(windows, mat, times, r0, s, args.draws, tags)
                diagnostics.append(dict(info, **diag, material=mat, kind=p["kind"], param=p["param"],
                                        T_K=p["T_hold"], **{k:x for k,x in timing(times[-1]*10).items()
                                                           if k != "operator_step_ps"}))
                axis = axes[s][mat]
                row = pe._summary(adapter, p, result, times, packet if runner.observe else None,
                                  axis, {}, info, profiles, coupling)
                if runner.observe is None:
                    row = _universal(row, result, packet, times, s, axis, coupling[label, mat],
                                     profiles, info)
                tables["ABC".index(test)].append(row)
                rows, per = pe.law_packet(adapter, p, packet, result, times, info, axis, scales[s])
                law.extend(rows)
                histories.extend(per)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dfs = list(map(pd.DataFrame, tables))
    for name, df in zip(pe.FILES, dfs):
        df.to_csv(out/(name+".csv"), index=False)
    pe.relative_error_scorecard(*dfs).to_csv(out/"relative_error_scorecard.csv")
    pd.DataFrame(diagnostics).to_csv(out/"v70_atomic_diagnostics.csv", index=False)
    pd.DataFrame(histories).to_csv(out/"law_by_history.csv", index=False)
    packets = pd.DataFrame(law)
    packets.to_csv(out/"law_packets.csv", index=False)
    if args.baseline_csv:
        packets = pd.concat((packets, pd.read_csv(args.baseline_csv)))
    retention = [pe.pareto_retention_table(packets[packets.side == s], args.baseline).assign(side=s)
                 for s in args.sides]
    pd.concat(retention).to_csv(out/"law_retention.csv", index=False)
    (out/"testC_spatial_z_profiles.json").write_text(json.dumps(profiles))
    plots = {}
    for (model, mat), parts in coupling.items():
        rec = plots[f"{model}:{mat}"] = dict(model=model, material=mat, velocities=pe.COLLECTIVE_NAMES,
            phases=["Liquid", "Interface", "Crystal"],
            coordinates=["coord", "rho", "log_msd", "var_coord", "q1", "q2", "q3", "q4", "q6"])
        for name, gram in zip(("md", "wm"), torch.stack(parts).sum(0)):
            for key, x in zip(("R", "phase", "counts"), pe._coupling_tables(gram)):
                rec[f"{key}_{name}"] = x.tolist()
    (out/"vel_coord_coupling.json").write_text(json.dumps(plots, allow_nan=False))


def ttt_rows(md, wm, material, temp, side, seed, chunk, n, model="v70"):
    """MD [replica,T] at native cadence, WM [replica,draw,T/chunk] at readout cadence."""
    mae = float(np.abs(wm.mean(1)-md[:, chunk-1::chunk]).mean())
    for pct in (1, 5, 10, 20, 50):
        row = dict(material=material, model=model, seed=seed, T_K=temp, event=f"{pct}%", side=side)
        for key, curves, step in (("md", md, 1), ("wm", wm.reshape(-1, wm.shape[-1]), chunk)):
            hit = curves >= round(n*pct/100)
            mask = hit.any(1)
            times = np.where(mask, (hit.argmax(1)+1)*step*STEP_PS, md.shape[1]*STEP_PS)
            k = int(mask.sum())
            stats = dict(n=len(mask), k=k, rate=k/len(mask),
                t_hit_ps=times[mask].mean() if k else np.nan,
                t_hit_med_ps=np.median(times[mask]) if k else np.nan,
                tau_mle_ps=times.sum()/k if k else np.nan, censored=not k,
                lb_ps=np.nan if k else times.sum()/np.log(20.))
            row.update({key+"_"+a: b for a, b in stats.items()})
        yield dict(row, total_mae=mae, total_mae_pct=100*mae/n)


@torch.inference_mode()
def ttt40(args):
    from . import gpu_labels

    _, sim = load_any_simulator(args.weights, args.device)
    label = args.model or ("v83" if isinstance(sim, PhaseSimulator) else "v70")
    mat, rows = args.material, []
    with np.load(args.raw/f"ttt40_raw_hists_{mat}.npz") as cache:
        for i, temp in enumerate(json.loads(str(cache["keys"]))):
            q, v, box, tags = _read(cache, i, args.device)
            with np.load(args.data/mat/f"T{int(temp):04d}.npz") as p:
                target = p["targets"][:, HISTORY:, 0]
                side = int(p["side"])
            parts = []
            for start in range(0, len(q)*args.draws, args.tile):
                ids = torch.arange(start, min(start+args.tile, len(q)*args.draws), device=q.device)//args.draws
                stream = sim.stream(q[ids], v[ids], box[ids], HORIZON,
                    types=None if tags is None else tags[ids], seed=args.seed+i*1000003+start*10007,
                    **_hold_options(sim, mat, temp))
                counts = []
                past, cells = q[ids, -4:], box[ids, -4:]
                for x, _, L in stream:
                    x, L = torch.cat((past, x), 1), torch.cat((cells, L), 1)
                    counts.append(gpu_labels.label_trajectories(x, L, mat, side)[:, 4:, 0])
                    past, cells = x[:, -4:], L[:, -4:]
                parts.append(torch.cat(counts, 1)[:, args.chunk-1::args.chunk].cpu().numpy())
            wm = np.concatenate(parts).reshape(len(q), args.draws, -1)
            rows.extend(ttt_rows(target, wm, mat, temp, side, args.seed, args.chunk, q.size(2), label))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(**timing()).to_csv(args.out, index=False)


@torch.inference_mode()
def scale_stress(args):
    model, sim = load_any_simulator(args.weights, args.device)
    archive = read_archive(args.archive).window(0, 0, args.device)
    q, v, box = (x[None] for x in archive[:3])
    k = round((args.n/q.size(2))**(1/3))
    if k**3*q.size(2) != args.n:
        raise ValueError("Supply the requested N or a cubic periodic subcell")
    axis = torch.arange(k, device=args.device)
    shifts = torch.cartesian_prod(axis, axis, axis)
    frac = q / box[:, :, None]
    track = torch.cat((frac[:, :1], image(frac.diff(dim=1))), 1).double().cumsum(1)
    tiled = (track[:, :, None]+shifts[:, None]).remainder(k)
    q = (tiled*box[:, :, None, None]).float().flatten(2, 3)
    v, box = v.repeat(1, 1, k**3, 1), box*k
    tags = None if archive.types is None else archive.types.repeat(k**3)
    if args.n > 16384 and not (q.is_cuda and getattr(model, "fast", True)):
        raise ValueError("Large stress runs require CUDA with fast_kernels")
    rows = []
    steps = 0
    for x, vel, L in sim.stream(q, v, box, args.steps, types=tags, seed=args.seed):
        steps += x.size(1)
        diag = _diagnostics(x[:, -1], vel[:, -1], L[:, -1], v[:, -1], box[:, -1])
        rows.append(dict(n=args.n, **timing(steps), **diag))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="cmd", required=True)
    cache, law, ttt, stress = [subs.add_parser(x) for x in ("cache-raw", "law-eval", "ttt40", "scale-stress")]
    for p in (cache, law, ttt, stress):
        p.add_argument("--out", type=Path, required=True)
        if p is not cache:
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
            p.add_argument("--seed", type=int, default=7)
        if p in (law, ttt):
            p.add_argument("--raw", type=Path, required=True)
            p.add_argument("--model", help="Result label (defaults to v70 or v83 from the checkpoint)")
            p.add_argument("--draws", type=int, default=4)
            p.add_argument("--tile", type=int, default=8 if p is law else 16)
        if p in (cache, ttt):
            p.add_argument("--data", type=Path, default=DATA)
    cache.add_argument("--materials", nargs="+", default=["Al", "Ni", "Fe"])
    cache.add_argument("--suite", choices=["law", "ttt40", "all"], default="all")
    law.add_argument("--sym-cache", type=Path, default=Path("symmetric_md_fields_51.pkl"))
    law.add_argument("--ref-meter", type=Path)
    law.add_argument("--sides", nargs="+", type=int, default=[13, 18])
    law.add_argument("--baseline", default="v44_mr_dist")
    law.add_argument("--baseline-csv", type=Path)
    ttt.add_argument("--material", choices=pe.BENCHMARK_SPECS, required=True)
    ttt.add_argument("--chunk", type=int, default=8)
    stress.add_argument("--n", type=int, default=65536)
    stress.add_argument("--steps", type=int, default=1000)
    stress.add_argument("--archive", required=True, type=Path)
    args = cli.parse_args(argv)
    if args.cmd == "law-eval" and args.draws < 2:
        cli.error("Law-Eval requires at least two draws per history")
    if args.cmd == "ttt40" and (args.chunk < 1 or HORIZON % args.chunk):
        cli.error("TTT readout stride must divide the 960-step forecast")
    if args.cmd in ("ttt40", "law-eval") and min(args.tile, args.draws) < 1:
        cli.error("Expected positive tile and draw counts")
    {"cache-raw": cache_raw, "law-eval": law_eval, "ttt40": ttt40, "scale-stress": scale_stress}[args.cmd](args)


if __name__ == "__main__":
    main()
