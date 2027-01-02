"""EmergentWM v1.0. Run with python -m tools.liquid.emergent_experiment run --help."""
import argparse
import atexit
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault("OVITO_THREAD_COUNT", "2")

import numpy as np
import torch

import emergentwm as ew

HISTORY, HORIZON = 17, 960
LEADS = (.2, .4, .8, 1.6, 3.2, 6.4, 12.8)


def _clock(timestamps, parents, frames):
    t = torch.as_tensor(timestamps)
    if t.shape not in ((frames,), (parents, frames)) or not t.is_floating_point():
        raise ValueError("Missing or misaligned time_ps")
    tolerance = 2e-8 if t.dtype == torch.float64 else 4e-5
    if not ((t.double().diff(dim=-1)-.1).abs() <= tolerance).all():
        raise ValueError("Expected uninterrupted 0.1 ps frames including all segment seams")
    return t.expand(parents, frames)


def _archive(file):
    with np.load(file, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        material = meta.get("material") or re.match("[a-zA-Z]+", file.name)[0].title()
        start = meta.get("hold_index", round(10*meta.get("cooling_ps", 0)))
        t = torch.from_numpy(data["md_step"]).double()*meta.get("md_step_ps", .001)
        _clock(t, 1, len(t))
        hold = slice(start, start+HISTORY+HORIZON)
        q, v, box, thermo = (torch.from_numpy(data[k][hold].copy()) for k in
                             ("positions_A", "velocities_A_ps", "box_A", "thermo_T_P_PE"))
        types = torch.from_numpy(data["types"]).long()-1 if "types" in data else torch.zeros(q.size(1), dtype=torch.long)
        temp = float(meta["temperature_K"])
        protocol = dict(mode=2, temp_start=temp, temp_end=temp, tau_t=meta.get("thermostat_ps", .1),
                        tau_p=meta.get("tau_p_ps", meta.get("barostat_ps", 1.)),
                        p_target=meta.get("pressure_bar", 0.), compressibility=meta.get("compressibility_bar_inv", 1e-6))
        return dict(q=q, v=v, box=box, temps=thermo[:, 0], pressures=thermo[:, 1], potentials=thermo[:, 2],
                    species=types, time_ps=t[hold], material=material, temp_K=temp, protocols=protocol,
                    parent=meta.get("parent", meta.get("source", file.stem)))


def load_split(path, split="train"):
    """Read tensor banks or a directory of native per-parent NPZ trajectories."""
    path = Path(path)
    if path.is_dir() or path.suffix == ".npz":
        files = sorted(path.glob("*-melt*.npz")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No native trajectories in {path}")
        rows = [_archive(file) for file in files]
        data = {}
        for key in rows[0]:
            values = [row[key] for row in rows]
            data[key] = torch.stack(values) if torch.is_tensor(values[0]) else values
        data["single_split"] = True
    else:
        bank = torch.load(path, weights_only=True, map_location="cpu")
        if split not in bank and "q" not in bank:
            raise ValueError(f"Missing split {split} in {path}")
        data = dict(bank.get(split, bank))
        data["single_split"] = "q" in bank
        if "protocol" in bank:
            data.setdefault("protocols", [bank["protocol"]]*len(data["q"]))
    q = torch.as_tensor(data["q"])
    if q.ndim == 3:
        for key in ("q", "v", "box"):
            data[key] = torch.as_tensor(data[key]).unsqueeze(0)
        q = data["q"]
    b, t, n, dim = q.shape
    if not b or dim != 3 or t < HISTORY+ew.STRIDE or torch.as_tensor(data["v"]).shape != q.shape:
        raise ValueError("Expected matching [parent, frame, atom, 3] positions and velocities")
    clock = _clock(data["time_ps"], b, t)
    stop = HISTORY + min(HORIZON, (t-HISTORY)//ew.STRIDE*ew.STRIDE)
    box = torch.as_tensor(data["box"])
    if box.shape == (b, t):
        box = box[..., None]
    elif box.shape == (b, 3):
        box = box[:, None]
    elif box.shape == (t,):
        box = box[:, None]
    box = box.expand(b, t, 3)
    if not (torch.isfinite(box) & (box > 0)).all():
        raise ValueError("Invalid box lengths")
    data.update(q=q[:, :stop], v=torch.as_tensor(data["v"])[:, :stop],
                box=box[:, :stop], time_ps=clock[:, :stop])
    for key in ("temps", "pressures", "potentials"):
        if key in data:
            value = torch.as_tensor(data[key])
            if value.ndim and value.shape[0] == t and b == 1:
                value = value[None]
            if value.ndim >= 2 and value.shape[:2] == (b, t):
                data[key] = value[:, :stop]
    ids = data.get("species", data.get("types"))
    if ids is not None:
        ids = torch.as_tensor(ids)
        if ids.ndim == 3:
            if not (ids == ids[:, :1]).all():
                raise ValueError("Atom types must be fixed within each trajectory")
            ids = ids[:, 0]
        data["species"] = ids.long().expand(b, n)
    else:
        data["species"] = [None]*b
    raw_parents = data.get("parent", data.get("parent_ids", data.get("seeds")))
    if raw_parents is None:
        # Group sibling branches that share an identical initial configuration.
        q0 = data["q"][:, 0].float()
        raw_parents = []
        anchors = []
        for row in q0:
            match = next((idx for idx, ref in enumerate(anchors)
                          if (row - ref).abs().max() < 1e-4), None)
            if match is None:
                match = len(anchors)
                anchors.append(row)
            raw_parents.append(match)
    for key, default in (("material", "Al"), ("parent", raw_parents)):
        value = data.get(key, default)
        if torch.is_tensor(value) or isinstance(value, np.ndarray):
            value = value.tolist()
        data[key] = list(value) if isinstance(value, (tuple, list)) else [value]*b
    if "protocols" not in data:
        temp = torch.as_tensor(data.get("temp_K", data.get("temps", 476.)))
        if temp.ndim >= 2:
            temp = temp[:, :HISTORY].float().mean(1)
        data["protocols"] = [dict(mode=2, temp_start=float(x), tau_t=.1) for x in temp.expand(b)]
    if any(len(data[key]) != b for key in ("material", "protocols", "parent")):
        raise ValueError("Incomplete trajectory metadata")
    return data


class _EnginePool:
    """Reuse one NVRTC/CUDA-graph EAM instance per (material, atom_count)."""
    def __init__(self, device):
        self.device = torch.device(device).index or 0
        self._cache = {}

    def get(self, material, n_atoms, seed=0):
        from tools.md.fast_eam_gpu import FastEAMBatchedGPU
        key = (material, int(n_atoms))
        if key not in self._cache:
            self._cache[key] = FastEAMBatchedGPU(material, n_atoms, batches=1,
                                                 seed=seed, device=self.device)
        return self._cache[key]

    def close(self):
        for md in self._cache.values():
            md.close()
        self._cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _prefix(data, i):
    return tuple(data[k][i, :HISTORY].float() for k in ("q", "v", "box"))


def _controls(data, args, calibration=None, train_ids=None, pool=None):
    """Probe training parents to learn the two-parameter map, never probe zero-shot parents."""
    cages, active = [], []
    y = torch.empty(len(data["q"]))
    fitting = set(train_ids or [])
    own_pool = pool is None
    if own_pool:
        pool = _EnginePool(args.device)
    try:
        for i, protocol in enumerate(data["protocols"]):
            q, v, box = _prefix(data, i)
            cages.append(ew.cage_diffusivity(q, box))
            active.append(float(protocol["mode"] == 2))
            if i in fitting or args.control == "probe":
                if "probe_log_ratio" in data:
                    y[i] = torch.as_tensor(data["probe_log_ratio"][i]).float().reshape(())
                else:
                    md = pool.get(data["material"][i], data["q"].size(2), args.seed+i)
                    y[i] = ew.probe_softness(md, q, v, box, protocol["temp_start"], data["species"][i])
    finally:
        if own_pool:
            pool.close()
    x = torch.stack(cages)
    if train_ids is not None:
        calibration = ew.ControlCalibration.fit(y[train_ids], x[train_ids])
    z = calibration.probe(y) if args.control == "probe" else calibration.prefix(x)
    if fitting:
        z[train_ids] = calibration.probe(y[train_ids])
    return torch.stack((z, torch.tensor(active)), 1), calibration


@torch.no_grad()
def project_bank(data, control, device):
    tensors = [data[k][:, ::ew.STRIDE].flatten(0, 1).to(device, dtype=torch.float32)
               for k in ("q", "v", "box")]
    obs = ew.observe_frame(*tensors)
    b = len(control)
    return ew.FieldPath(*(a.unflatten(0, (b, -1)) for a in obs), control.to(device), tensors[0].size(1))


def _save(file, value):
    tmp = file.with_suffix(file.suffix+".tmp")
    if file.suffix == ".json":
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    else:
        torch.save(value, tmp)
    tmp.replace(file)


def _timing(steps):
    return dict(raw_dt_ps=.1, history_frames=17, history_ps=1.6, stride=ew.STRIDE, operator_dt_ps=ew.DT_PS,
                horizon_steps=steps, horizon_frames=ew.STRIDE*steps, horizon_ps=round(steps*ew.DT_PS, 1))


def _split_ids(parents, seed):
    groups = list(dict.fromkeys(parents))
    if len(groups) < 2:
        raise ValueError("Fitting and MDL validation need at least two distinct parents")
    order = np.random.default_rng(seed).permutation(len(groups))
    held = {groups[i] for i in order[:max(1, len(groups)//5)]}
    return tuple([i for i, p in enumerate(parents) if (p in held) == test] for test in (False, True))


def train(args):
    data = load_split(args.bank)
    if args.split == "fe_test" and "Fe" in data["material"]:
        raise ValueError("Leave-out-Fe training bank contains Fe")
    train_ids, valid_ids = _split_ids(data["parent"], args.seed)
    timing = _timing((data["q"].size(1)-HISTORY)//ew.STRIDE)
    scores, projectors = {}, {}
    config = dict(bank=str(args.bank.resolve()), seed=args.seed, updates=args.updates, batch=args.batch,
                  bank_mtime_ns=args.bank.stat().st_mtime_ns, control=args.control, version=ew.__version__, timing=timing)
    fit = None
    for name, (rank, memory) in ew.HYPOTHESIS_LADDER.items():
        dest = args.out/(name+".pt")
        if dest.exists():
            saved = torch.load(dest, map_location="cpu", weights_only=True)
            if saved["config"] != config:
                raise ValueError(f"Incompatible checkpoint {dest}. Choose another output directory")
            scores[name] = saved["report"]
            continue
        if fit is None:
            control, calibration = _controls(data, args, train_ids=train_ids)
            path = project_bank(data, control, args.device)
            fit, valid = path.select(train_ids), path.select(valid_ids)
            del path
        torch.manual_seed(args.seed)
        if rank not in projectors:
            projectors[rank] = ew.CollectiveProjector(rank).fit(*fit[:3])
        projector = projectors[rank]
        model = ew.ExplicitSPDE(rank, memory).to(args.device)
        score = ew.fit_spde(model, projector, fit, valid, args.updates, args.batch)
        scores[name] = dict(score, rank=rank, use_memory=memory, tau_ps=projector.tau_ps.tolist(),
                            equations=model.format_equations())
        print(name, score, model.format_equations(), sep="\n", flush=True)
        _save(dest, dict(config=config, report=scores[name], model=model.state_dict(),
                         projector=projector.state_dict(), calibration=calibration._asdict()))
    result = dict(config=config, train_rows=train_ids, validation_rows=valid_ids, ladder=scores,
                  selected=min(scores, key=lambda k: scores[k]["B_total"]))
    _save(args.out/"train_summary.json", result)
    return result


def load_rung(out, name, device):
    saved = torch.load(out/(name+".pt"), map_location="cpu", weights_only=True)
    if saved["config"]["timing"]["operator_dt_ps"] != ew.DT_PS:
        raise ValueError("Incompatible operator cadence")
    model = ew.ExplicitSPDE(*ew.HYPOTHESIS_LADDER[name])
    projector = ew.CollectiveProjector(model.rank)
    model.load_state_dict(saved["model"])
    projector.load_state_dict(saved["projector"])
    return model.to(device).eval(), projector.to(device).eval(), ew.ControlCalibration(**saved["calibration"])


_PTM_POOL = None


def _ovito_chunk_worker(args):
    os.environ.setdefault("OVITO_THREAD_COUNT", "1")
    from ovito.data import DataCollection
    from ovito.modifiers import PolyhedralTemplateMatchingModifier

    q_chunk, b_chunk = args
    mod = PolyhedralTemplateMatchingModifier(rmsd_cutoff=0.12)
    out = np.empty(q_chunk.shape[:2], dtype=np.int32)
    for k, (x, sides) in enumerate(zip(q_chunk, b_chunk)):
        data = DataCollection()
        data.create_cell(np.column_stack((np.diag(sides), np.zeros(3))), pbc=(True,)*3)
        data.create_particles(count=len(x)).create_property("Position", data=x % sides)
        data.apply(mod)
        out[k] = data.particles["Structure Type"]
    return out


def _close_ptm_pool():
    global _PTM_POOL
    if _PTM_POOL is not None:
        _PTM_POOL.terminate()
        _PTM_POOL.join()
        _PTM_POOL = None


def _ptm_workers():
    global _PTM_POOL
    if _PTM_POOL is None:
        workers = min(8, max(2, (os.cpu_count() or 4) // 4))
        _PTM_POOL = mp.get_context("spawn").Pool(processes=workers)
        atexit.register(_close_ptm_pool)
    return _PTM_POOL


@torch.no_grad()
def sealed_ptm(q, box, material):
    """Only these held-out measurements have access to atomic classifiers."""
    q = torch.as_tensor(q)
    box = torch.as_tensor(box, device=q.device).expand(len(q), 3)
    try:
        from ovito.data import DataCollection
        from ovito.modifiers import PolyhedralTemplateMatchingModifier
    except (ImportError, OSError):
        from tools.liquid import gpu_labels
        backend = "gpu_labels_proxy"
        batch = max(1, 32768//q.size(1))
        phase = torch.cat([gpu_labels.crystal_components(x.double() % side[:, None],
                           side.double(), material)[2] for x, side in zip(q.split(batch), box.split(batch))])
    else:
        backend = "ovito_ptm"
        q_np, b_np = np.ascontiguousarray(q.cpu().numpy()), np.ascontiguousarray(box.cpu().numpy())
        n_frames = len(q_np)
        main_file = getattr(sys.modules.get("__main__"), "__file__", None)
        can_spawn = isinstance(main_file, str) and os.path.isfile(main_file)
        if n_frames < 32 or not can_spawn:
            labels = _ovito_chunk_worker((q_np, b_np))
        else:
            chunks = [(q_np[s], b_np[s]) for s in np.array_split(np.arange(n_frames), min(8, n_frames // 8))]
            labels = np.concatenate(_ptm_workers().map(_ovito_chunk_worker, chunks), axis=0)
        phase = torch.as_tensor(labels, device=q.device)
        phase = torch.where((phase >= 1) & (phase <= 3), phase, 0)
    pct = {k: (phase == j).float().mean(-1)*100 for j, k in enumerate(("fcc_pct", "hcp_pct", "bcc_pct"), 1)}
    return dict(phase=phase, backend=backend, crystal_pct=sum(pct.values()), **pct)


def _sparse_trajectory_ptm(q, box, material):
    """Evaluate macro target frames plus coarse-to-fine 0.1 ps frames up to first nucleus."""
    total = len(q)
    coarse = sorted(set(range(0, total, 4)) | set(range(16 + ew.STRIDE, total, ew.STRIDE)) | {total - 1})
    idx_t = torch.tensor(coarse, device=q.device)
    base = sealed_ptm(q[idx_t], box[idx_t], material)
    cache = {f: base["phase"][k] for k, f in enumerate(coarse)}
    solid_counts = {f: int((cache[f] > 0).sum()) for f in coarse}
    # Refine 0.1 ps intermediate frames in early brackets that approach 20 solid atoms until onset is found.
    onset, nucleus = None, None
    ordered_coarse = sorted(range(0, total, 4))
    if ordered_coarse[-1] != total - 1:
        ordered_coarse.append(total - 1)
    for lo, hi in zip(ordered_coarse[:-1], ordered_coarse[1:]):
        if max(solid_counts[lo], solid_counts[hi]) >= 10:
            missing = [f for f in range(lo, hi + 1) if f not in cache]
            if missing:
                m_t = torch.tensor(missing, device=q.device)
                sub = sealed_ptm(q[m_t], box[m_t], material)["phase"]
                for k, f in enumerate(missing):
                    cache[f] = sub[k]
            window = list(range(lo, hi + 1))
            ph_win = torch.stack([cache[f] for f in window])
            rel_hit, nuc = _first_nucleus(q[window], box[window], ph_win)
            if rel_hit is not None:
                onset, nucleus = window[rel_hit], nuc
                break
    target_ids = list(range(16 + ew.STRIDE, total, ew.STRIDE))
    target_phase = torch.stack([cache[f] for f in target_ids])
    end_phase = cache[total - 1][None]
    end_pct = {k: float((end_phase == j).float().mean() * 100)
               for j, k in enumerate(("fcc_pct", "hcp_pct", "bcc_pct"), 1)}
    end_pct["crystal_pct"] = sum(end_pct.values())
    target_crystal = ((target_phase >= 1) & (target_phase <= 3)).float().mean(-1) * 100
    return dict(backend=base["backend"], target_crystal_pct=target_crystal,
                end_pct=end_pct, onset=onset, nucleus=nucleus)


def _events(pct, ratio):
    hit = pct >= 10.
    seen = hit.any(-1)
    first = (hit.long().argmax(-1)+1).double()*ew.DT_PS
    restricted = torch.where(seen, first, pct.size(-1)*ew.DT_PS)
    return dict(P10=float(seen.float().mean()), t10=float(first[seen].quantile(.5)) if seen.any() else None,
                RMST10=float(restricted.mean()), final_crystal_pct=float(pct[..., -1].mean()),
                box_ratio=float(ratio.mean()))


def _design(obs):
    # Cell statistics keep each parent's regression weight independent of grid size.
    return torch.cat((obs.mean((-4, -3, -2)), obs.std((-4, -3, -2))), -1)


def leave_one_parent_out(measured, forecast, pct, parents, ridge=.01):
    """Fit standardized ridge on other parents' decoded MD paths, never their forecasts."""
    measured, forecast, pct = measured.double(), forecast.double(), pct.double()
    result = forecast.new_empty(forecast.shape[:-1])
    if len(set(parents)) < 2:
        raise ValueError("Leave-one-parent-out evaluation requires at least two parents")
    for group in dict.fromkeys(parents):
        held = torch.tensor([p == group for p in parents], device=measured.device)
        x, y = measured[~held].flatten(0, 1), pct[~held].flatten()
        mu, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
        x = (x-mu)/scale
        gram = x.T @ x
        gram.diagonal().add_(ridge*len(x))
        beta = torch.linalg.solve(gram, x.T @ (y-y.mean()))
        result[:, held] = (forecast[:, held]-mu)/scale @ beta + y.mean()
    return result.clamp(0, 100)


def _forecast(model, projector, path, draws):
    steps = path.s.size(1)-3
    # Draw-major. No state construction or forward pass uses observed futures.
    base = path.initial(model, projector)
    state = ew.EmergentState(*(a if isinstance(a, int) else a.repeat((draws,)+(1,)*(a.ndim-1)) for a in base))
    if path.s.is_cuda:
        model(state, stochastic=False)
        torch.cuda.synchronize(path.s.device)
    t0 = time.perf_counter()
    features = []
    for state in model.rollout(state, steps):
        features.append(_design(projector.observables(state.c, state.rho, state.thermal)))
    predicted = torch.stack(features, 1).unflatten(0, (draws, -1))
    if path.s.is_cuda:
        torch.cuda.synchronize(path.s.device)
    elapsed = (time.perf_counter()-t0)*1e3/len(state.c)
    ratio = (state.log_length-base.log_length.repeat(draws, 1)).exp().view(draws, -1)
    return predicted, ratio, state, elapsed


def _atomic_check(data, index, projector, predicted, truth, args, pool):
    results = {}
    prefix = _prefix(data, index)
    md = pool.get(data["material"][index], data["q"].size(2), args.seed+index)
    for arm in ew.GUIDANCE_ARMS:
        goal = truth if arm == "true_future_field" else predicted
        try:
            state = ew.guided_md_descent(md, *prefix, data["protocols"][index]["temp_start"],
                                         projector, goal, arm, data["species"][index],
                                         seed=args.seed+index)
        except (ValueError, RuntimeError) as error:
            if "distance" not in str(error) and "overlap" not in str(error):
                raise
            results[arm] = {"rejected": str(error)}
            continue
        q, box = (torch.as_tensor(state[k], device=args.device) for k in ("q", "box"))
        labels = sealed_ptm(q, box, data["material"][index])
        results[arm] = {k: float(v[0]) for k, v in labels.items() if k.endswith("_pct")}
    return results


def _auc_summary(records):
    out = []
    for dt in LEADS:
        row = dict(lag_ps=dt)
        for key in ("c1", "c2", "abs_rho"):
            values = [a[key] for r in records for a in r["lead_auc"]
                      if a["lag_ps"] == dt and a.get(key) is not None]
            row[key] = float(np.mean(values)) if values else None
            row[key+"_parents"] = len(values)
        out.append(row)
    return out


def _intervention_summary(parents):
    surgery = [p["precursor"]["surgery"] for p in parents if p["precursor"]["surgery"]]
    paired = {"parents": len(surgery)}
    for key in ("hot_minus_control", "cold_minus_control", "Delta_causal",
                "causal_suppression", "causal_delay_ps"):
        vals = [s[key] for s in surgery if s.get(key) is not None]
        paired[key] = float(np.mean(vals)) if vals else None
    arms = {}
    for arm in ew.GUIDANCE_ARMS:
        rows = [p["guided"][arm] for p in parents if "rejected" not in p["guided"][arm]]
        arms[arm] = dict(accepted=len(rows), rejected=len(parents)-len(rows))
        for key in ("crystal_pct", "fcc_pct", "hcp_pct", "bcc_pct"):
            arms[arm][key] = float(np.mean([r[key] for r in rows])) if rows else None
    return dict(surgery=paired, guided=arms)


@torch.no_grad()
def sealed_evaluation(args, training):
    torch.manual_seed(args.seed)
    data = load_split(args.eval_bank or args.bank, args.split)
    if (args.eval_bank or args.bank).resolve() == Path(training["config"]["bank"]) and (
            data["single_split"] or args.split == "train"):
        raise ValueError("Supply held-out parents in a separate --eval-bank or test split")
    scores = training["ladder"]
    best = training["selected"]
    # A two-coordinate comparison requires r >= 2. Select by validation bits before labeling.
    precursor = min((k for k in scores if scores[k]["rank"] >= 2), key=lambda k: scores[k]["B_total"])
    _, _, calibration = load_rung(args.out, best, args.device)
    with _EnginePool(args.device) as pool:
        control, _ = _controls(data, args, calibration, pool=pool)
        path = project_bank(data, control, args.device)
        steps = path.s.size(1)-3
        result = dict(timing=_timing(steps), selected=best, precursor_rung=precursor, control=args.control,
                      split=args.split, draws=args.draws, field={}, parents=[], atomic=args.atomic,
                      seed=args.seed, bank=str(args.eval_bank or args.bank), version=ew.__version__)
        _, probe, _ = load_rung(args.out, precursor, args.device)
        targets = []
        for i, material in enumerate(data["material"]):
            q, v, box = (data[key][i].to(args.device, dtype=torch.float32) for key in ("q", "v", "box"))
            ptm_info = _sparse_trajectory_ptm(q, box, material)
            result["backend"] = ptm_info["backend"]
            targets.append(ptm_info["target_crystal_pct"])
            protocol = data["protocols"][i]
            md_inst = pool.get(material, q.size(1), args.seed+1000*i) if args.atomic else None
            diagnostics = precursor_analysis(
                q, v, box, None, probe, material, md_engine=md_inst,
                precomputed_onset=(ptm_info["onset"], ptm_info["nucleus"]),
                temperature=protocol["temp_start"], types=data["species"][i],
                protocol=protocol, seed=args.seed+1000*i, replicas=args.replicas,
            )
            result["parents"].append(dict(parent=data["parent"][i], material=material, precursor=diagnostics,
                                         temperature=protocol["temp_start"], truth=ptm_info["end_pct"]))
        pct = torch.stack(targets)
        result["lead_auc"] = _auc_summary([p["precursor"] for p in result["parents"]])
        result["truth"] = _events(pct, path.length[:, -1]/path.length[:, 2])
        for name in scores:
            model, projector, _ = load_rung(args.out, name, args.device)
            forecast, ratio, final, elapsed = _forecast(model, projector, path, args.draws)
            c = projector(path.s[:, 3:])
            measured = _design(projector.observables(c, path.rho[:, 3:], path.thermal[:, 3:]))
            values = leave_one_parent_out(measured, forecast, pct, data["parent"])
            metrics = _events(values, ratio)
            metrics.update(MAE=float((values.mean(0)-pct).abs().mean()), ms_per_path=elapsed,
                           ms_per_96ps=elapsed if steps == 120 else None)
            result["field"][name] = metrics
            for i, row in enumerate(result["parents"]):
                local = _events(values[:, i], ratio[:, i])
                local["MAE"] = float((values[:, i].mean(0)-pct[i]).abs().mean())
                row.setdefault("field", {})[name] = local
                if name == best and args.atomic:
                    sl = slice(i, i+1)
                    pred = ew.EmergentState(*(a if isinstance(a, int) else a[sl] for a in final))
                    truth = pred._replace(c=c[sl, -1], rho=path.rho[sl, -1], thermal=path.thermal[sl, -1],
                                          log_length=(path.length[sl, -1]/pred.l_ref).log())
                    row["guided"] = _atomic_check(data, i, projector, pred, truth, args, pool)
    if args.atomic:
        result.update(_intervention_summary(result["parents"]))
    return result


def _first_nucleus(q, box, phase):
    """First 20-atom connected component at 0.1 ps resolution, with periodic boundaries."""
    solid = phase > 0
    for frame in torch.where(solid.sum(1) >= 20)[0].tolist():
        ids = torch.where(solid[frame])[0]
        xyz = q[frame, ids] / box[frame]
        # The graph sees only solid sites. Retain the spacing of the full system.
        radius = 1.4 * (len(ids) / q.size(1))**(1/3)
        neighbors, valid = ew.radius_graph(xyz[None], cutoff=radius)
        i, k = valid[0].nonzero(as_tuple=True)
        j, i = neighbors[0, i, k].cpu().numpy(), i.cpu().numpy()
        root = np.arange(len(ids))
        while np.any(root[i] != root[j]):
            np.minimum.at(root, i, root[j])
            np.minimum.at(root, j, root[i])
            root = root[root]
        counts = np.bincount(root)
        if counts.max() >= 20:
            return frame, xyz[torch.as_tensor(root == counts.argmax(), device=q.device)]
    return None, None


def _lead_auc(fields, nucleus):
    """Score the *future* nucleus footprint on the fixed fractional mesh, splitting ties."""
    g = fields.size(0)
    positive = torch.zeros((g, g, g), dtype=torch.bool, device=fields.device)
    positive[tuple(((nucleus * g).floor().long() % g).T)] = True
    if positive.all():
        return [None] * fields.size(-1)
    a = fields[positive].T.contiguous()
    b = fields[~positive].T.contiguous().sort(1).values
    ranks = torch.searchsorted(b, a) + torch.searchsorted(b, a, right=True)
    return (ranks.double().mean(1) / (2*b.size(1))).tolist()


def _temporal_lead(c):
    """Positive lag means c1 leads c2. Center each voxel over time and normalize overlap."""
    x = c.flatten(1, -2).double()
    x = x - x.mean(0, keepdim=True)
    span = min(128, len(c)//2)
    lags = torch.arange(-span, span+1, device=c.device)
    n = 1 << (2*len(c)-1).bit_length()
    a, b = torch.fft.rfft(x, n=n, dim=0).unbind(-1)
    dot = torch.fft.irfft((a.conj()*b).sum(1), n=n)[lags]
    energy = torch.cat((x.new_zeros(1, 2), x.square().sum(1).cumsum(0)))
    i, j = (-lags).relu(), lags.relu()
    norm = (energy[len(c)-j, 0] - energy[i, 0]) * (energy[len(c)-i, 1] - energy[j, 1])
    if not (norm > 0).any():
        return {}
    corr = (dot / norm.clamp_min(1e-30).sqrt()).masked_fill(norm <= 0, 0).clamp(-1, 1)
    peak = corr.abs().argmax()
    return dict(peak_lag_ps=int(lags[peak])/10, peak_corr=float(corr[peak]),
                zero_lag_corr=float(corr[span]), correlation_frames=len(c),
                lag_ps=[k/10 for k in lags.tolist()], corr_c1_c2=corr.tolist())


def _causal_trigger(q, v, box, projector):
    """Strictly causal stopping rule on strided unsupervised fields (zero PTM access)."""
    frames = list(range(16, len(q), ew.STRIDE))
    if not frames:
        return 16
    s, _, _, _ = ew.observe_frame(q[frames], v[frames], box[frames])
    c = projector(s)
    c1 = c[..., 0]
    z1 = ((c1 - c1.mean((1, 2, 3), True))
          / c1.std((1, 2, 3), unbiased=False, keepdim=True).clamp_min(1e-6))
    c_last = c[..., -1]
    for idx, f in enumerate(frames):
        if float(c_last[idx].mean()) < .25 and float(z1[idx].amax()) >= 2.1:
            return f
    return 16


@torch.no_grad()
def precursor_analysis(q, v, box, phase, projector, material, *, engine=None, md_engine=None,
                       precomputed_onset=None, temperature=None, types=None, protocol=None,
                       seed=0, replicas=2):
    """Evaluate one parent. No measured future label enters the fields or the intervention."""
    onset, nucleus = (_first_nucleus(q, box, phase) if precomputed_onset is None
                      else precomputed_onset)
    stop = len(q) if onset is None else onset
    lags = (2, 4, 8, 16, 32, 64, 128)
    names = (["c1", "c2"] if projector.rank >= 2 else ["c1"]) + ["abs_rho"]
    lead = [dict(lag_frames=k, lag_ps=k/10, **dict.fromkeys(names)) for k in lags]
    report = dict(onset_frame=onset, onset_ps=None if onset is None else onset/10,
                  nucleus_atoms=0 if onset is None else len(nucleus), lead_auc=lead,
                  peak_lag_ps=None, peak_corr=None, surgery=None)
    pre_times = [onset - k for k in lags if onset is not None and onset >= k]
    if pre_times:
        s_pre, rho_pre, _, _ = ew.observe_frame(q[pre_times], v[pre_times], box[pre_times])
        c_pre = projector(s_pre)[..., :2]
        # Orient unsigned AUC direction consistently across trajectory using earliest available lag.
        for k_idx, row in enumerate(lead):
            if onset is not None and onset >= row["lag_frames"]:
                i = pre_times.index(onset - row["lag_frames"])
                values = _lead_auc(torch.cat((c_pre[i], rho_pre[i].abs()), -1), nucleus)
                row.update(zip(names, values))
    if projector.rank >= 2:
        win_start = 0 if onset is None else max(0, onset - 128)
        win_stop = len(q) if onset is None else min(len(q), onset + 64)
        if win_stop - win_start >= 8:
            s_win, _, _, _ = ew.observe_frame(q[win_start:win_stop], v[win_start:win_stop], box[win_start:win_stop])
            c_win = projector(s_win)[..., :2]
            report.update(_temporal_lead(c_win))

    has_md = md_engine is not None or engine is not None
    trig = _causal_trigger(q, v, box, projector) if has_md else 16
    if has_md and onset is not None and onset <= trig:
        report["surgery_skipped"] = "Nucleus already present by causal trigger frame"
    elif has_md and q.size(1) < 64:
        report["surgery_skipped"] = "Fewer than 64 atoms for disjoint patches"
    elif has_md and replicas > 0:
        horizon = 160
        stride_s = 4
        eval_idx = list(range(stride_s - 1, horizon, stride_s))
        hits = {name: [] for name in ("control", "hot", "cold")}
        wait_ps = {name: [] for name in ("control", "hot", "cold")}
        for r in range(replicas):
            if md_engine is not None:
                paths = ew.precursor_surgery(md_engine, q[trig], v[trig], box[trig], temperature,
                                             projector, types, seed=seed+r, protocol=protocol,
                                             forecast_frames=horizon)
            else:
                with engine(seed+r) as md:
                    paths = ew.precursor_surgery(md, q[trig], v[trig], box[trig], temperature,
                                                 projector, types, seed=seed+r, protocol=protocol,
                                                 forecast_frames=horizon)
            arm_names = ("control", "hot", "cold")
            all_q = torch.cat([paths[name][0][eval_idx] for name in arm_names], 0)
            all_b = torch.cat([paths[name][1][eval_idx] for name in arm_names], 0)
            all_codes = sealed_ptm(all_q, all_b, material)["phase"].chunk(3)
            for name, codes in zip(arm_names, all_codes):
                xyz, lengths = (a[eval_idx] for a in paths[name])
                hit, _ = _first_nucleus(xyz, lengths, codes)
                hits[name].append(hit is not None)
                wait_ps[name].append(horizon * .1 if hit is None else (eval_idx[hit] + 1) * .1)
        p = {name: sum(values)/replicas for name, values in hits.items()}
        rmst = {name: float(np.mean(values)) for name, values in wait_ps.items()}
        report["surgery"] = dict(start_frame=trig, start_ps=trig/10, forecast_frames=horizon,
                                 forecast_ps=horizon*.1, replicas=replicas, seed=seed,
                                 paired_hits=hits, event_rate=p, rmst_ps=rmst,
                                 hot_minus_control=p["hot"]-p["control"],
                                 cold_minus_control=p["cold"]-p["control"],
                                 Delta_causal=p["hot"]-p["cold"],
                                 causal_suppression=p["cold"]-p["hot"],
                                 causal_delay_ps=rmst["hot"]-rmst["cold"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "train", "eval"))
    parser.add_argument("--bank", type=Path, required=True, help="Tensor bank or directory of training NPZs")
    parser.add_argument("--eval-bank", type=Path, help="Optional separate held-out bank or NPZ directory")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--control", choices=("probe", "prefix"), default="probe",
                        help="Held-out calibration. Training uses live probes or stored probe_log_ratio")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--atomic", action="store_true", help="Run four EAM guidance arms and paired surgery")
    parser.add_argument("--replicas", type=int, default=2)
    args = parser.parse_args(argv)
    if args.updates < 0 or min(args.draws, args.batch, args.replicas) < 1:
        parser.error("Expected nonnegative updates and positive batch, draws and replicas")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "eval":
        training = json.loads((args.out/"train_summary.json").read_text(encoding="utf-8"))
    else:
        training = train(args)
    if args.command == "train":
        return training
    result = sealed_evaluation(args, training)
    _save(args.out/"summary.json", result)
    print(f"Selected {result['selected']} by validation MDL. Wrote {args.out/'summary.json'}")
    return result


if __name__ == "__main__":
    main()
