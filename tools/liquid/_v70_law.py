"""Shared field-based Law-Eval metrics and symmetric MD reference generation."""
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
import torch

from . import _v70_meter as meter
from ._v70_meter import amp_context, geometry
from . import _velocity

ObserveGraph = meter.ObserveGraph
checkpoint_config = meter.checkpoint_config
COLLECTIVE_NAMES = _velocity.COLLECTIVE_NAMES

# One displacement field requires two consecutive raw frames.
STEP_PS = 0.1
HISTORY = 16
ATOMS = 8192
BENCHMARK_SPECS = {
    "Fe": dict(Tm=1811., T_rc=1180., radii=[0., 4.6, 5.6, 6.4, 7.2, 8., 9.2, 10.8],
               topo_params=[("1_sphere", 7.8), ("4_droplets", 6.6), ("8_droplets", 5.7)],
               front_temps=[900., 1100., 1300., 1500., 1760., 1960.], slab_cells=3.2),
    "Ni": dict(Tm=1728., T_rc=1230., radii=[0., 4.6, 5.5, 6.3, 7., 7.8, 9., 10.6],
               topo_params=[("1_sphere", 7.6), ("4_droplets", 6.6), ("8_droplets", 5.7)],
               front_temps=[850., 1080., 1280., 1480., 1710., 1900.], slab_cells=2.6),
    "Al": dict(Tm=933., T_rc=640., radii=[0., 4.8, 5.8, 6.6, 7.3, 8.1, 9.3, 11.],
               topo_params=[("1_sphere", 8.), ("4_droplets", 6.8), ("8_droplets", 5.9)],
               front_temps=[480., 600., 720., 830., 930., 1040.], slab_cells=2.6),
}
FRONT = (8, 12, 16, 24, 32)
FILES = ("testA_critical_radius", "testB_topology_gibbs_thomson", "testC_planar_front_velocity")


def timing(history, forecast, *, unit="ps"):
    if unit not in ("ps", "tau"):
        raise ValueError("Choose physical ps or reduced LJ tau")
    if history < 1 or forecast < 0:
        raise ValueError("Expected positive history and nonnegative forecast")
    # Same numeric integration step, separate clocks. No conversion between units.
    return {
        f"step_{unit}": 0.1,
        "history_fields": history,
        "history_raw_frames": history + 1,
        f"history_{unit}": history * 0.1,
        "forecast_steps": forecast,
        f"forecast_{unit}": forecast * 0.1,
    }


def universal_invariants(x):
    xf = x.float()
    norms = [(q.square().mean(-1, keepdim=True) + 1e-8).sqrt()
             for q in xf[..., -40:-3].split((3, 5, 7, 9, 13), -1)]
    return torch.cat([xf[..., :4], *norms], -1).flatten(-2)


def _coupling_gram(coord, vel, phi):
    """Additive compact-site statistics for pooling cases and draws without retaining fields."""
    masks = torch.stack((phi < .25, (phi >= .25) & (phi <= .75), phi > .75), -1)
    x = torch.cat((coord[..., :9], vel[..., :6], masks), -1).reshape(-1, 18).double()
    return x.T @ x


def _coupling_tables(gram):
    count = gram.diagonal()[15:]
    mean = gram[:15, 15:].sum(1) / count.sum().clamp_min(1)
    cov = gram[:15, :15] - count.sum() * mean[:, None] * mean
    norm = cov.diagonal().clamp_min(1e-24).sqrt()
    corr = cov[:9, 9:] / (norm[:9, None] * norm[9:])
    return corr.clamp(-1, 1), gram[15:, 9:15] / count[:, None].clamp_min(1), count


def _w1_delta(wm, md, independent):
    wm = wm.float().sort(-2).values
    wm = wm[None] if independent else wm.reshape(len(md), -1, *md.shape[-2:])
    return (wm - md.sort(-2).values[:, None]).abs().mean((0, 1, 2))


def velocity_coord_coupling(coord_inv, vel_inv, phi_coord, *, pool=None, independent=False):
    """Compare (MD, WM) pairs grouped by replica. W1 uses both scales.
    Phase MAE uses shared bins and compact MD spatial standard deviations.
    """
    grams = [_coupling_gram(*args) for args in zip(coord_inv, vel_inv, phi_coord, strict=True)]
    if pool is not None:
        pool.append(torch.stack(grams))
    (a, p, n), (b, q, m) = map(_coupling_tables, grams)
    md, wm = (v.float() for v in vel_inv)
    md = md.reshape(-1, *md.shape[-2:])
    scale = md.std(1, unbiased=False).mean(0).clamp_min(1e-6)
    err = (100 * _w1_delta(wm, md, independent) / scale).view(-1, 6)
    u, v = a-a.mean(), b-b.mean()
    r = (u*v).sum() / (u.norm()*v.norm()).clamp_min(1e-24)
    valid = (n > 0) & (m > 0)
    phase = ((p-q).abs() / scale[:6]).mean(1)
    return dict(W1_vel_err=err.mean(), W1_vdir_err=err[:, :3].mean(), W1_vdist_err=err[:, 3:].mean(),
                VC_corr_err=100*(a-b).norm()/a.norm().clamp_min(1e-6),
                VC_corr_r=torch.where((a == b).all(), 1., r.clamp(-1, 1)),
                VC_phase_err=100*(phase*valid).sum()/valid.sum().clamp_min(1))


def _phases(x, side):
    grid = x.reshape(-1, side, side, side, x.shape[-1])
    return (torch.cat([grid[..., 0, :], grid[..., -1, :]], 1).flatten(0, 2),
            grid[..., side//2, :].flatten(0, 2))


def fit_universal_axes(sym_C, side, device="cpu"):
    axes = {}
    for p in sorted(sym_C, key=lambda p: p["T_hold"]):
        if side not in p["proj"] or p["material"] in axes:
            continue
        liq, cry = _phases(torch.as_tensor(p["proj"][side]["t0_inv"], device=device).float(), side)
        a, b = liq.mean(0), cry.mean(0)
        std = (.5 * (liq.var(0, unbiased=False) + cry.var(0, unbiased=False)) + 1e-6).sqrt()
        delta = (b-a) / std
        axes[p["material"]] = dict(mu_l=a, mu_c=b, std=std, w=delta/delta.dot(delta).clamp_min(1e-8),
                                   contrast=torch.maximum((b-a).abs(), std))
    return axes


def universal_phi(inv, axis):
    x = torch.as_tensor(inv).float()
    a, std, w = (torch.as_tensor(axis[k], device=x.device) for k in ("mu_l", "std", "w"))
    phi = (((x-a) / std) * w).sum(-1)
    return phi.numpy() if isinstance(inv, np.ndarray) else phi


def gpu_w1_errors(wm_inv, md_inv, contrast, *, independent=False):
    md = torch.as_tensor(md_inv, device=wm_inv.device).float()
    err = _w1_delta(wm_inv, md, independent) / torch.as_tensor(contrast, device=md.device) * 100
    e = err.view(2, 9)
    return dict(W1_all9_err=e.mean(), W1_kin_err=e[:, :4].mean(),
                W1_q123_err=e[:, 4:7].mean(), W1_q46_err=e[:, 7:].mean())


def _law_dist(x, y):
    x, y = (a.reshape(len(a), -1).double() for a in (x, y))
    if x.size(1) != y.size(1):
        raise ValueError("Incompatible observation spaces")
    return torch.cdist(x, y, p=2, compute_mode="donot_use_mm_for_euclid_dist") / x.size(1)**.5


def _offdiag(d):
    n = d.size(-1)
    if n < 2 or d.size(-2) != n:
        raise ValueError("Need a square matrix with at least two observations")
    return (d.sum((-2, -1)) - d.diagonal(dim1=-2, dim2=-1).sum(-1)) / (n * (n - 1))


def clustered_energy(x, y, paired=True):
    """Compare [history, draw, ...] to [MD replica, ...] using distinct histories."""
    b, m = x.shape[:2]
    b2 = len(y)
    if min(b, b2, m) < 2 or (paired and b != b2):
        raise ValueError("Invalid replica or draw count")
    z = x.flatten(0, 1)
    xy = _law_dist(z, y).reshape(b, m, b2).mean(1)
    xx = _law_dist(z, z).reshape(b, m, b, m)
    yy = _law_dist(y, y)
    cross = xx.mean((1, 3))
    if not paired:
        return 2 * xy.mean() - _offdiag(cross) - _offdiag(yy), None
    ids = torch.arange(b, device=x.device)
    within = _offdiag(xx[ids, :, ids, :])
    return _offdiag(xy + xy.T - cross - yy), xy.diagonal() - .5 * within


def fit_law_scales(symmetric, side, device="cpu"):
    fields = [torch.as_tensor(p["proj"][side]["t0_inv"], device=device).reshape(-1, 18)
              for t in "ABC" for p in symmetric.get(t, []) if side in p["proj"]]
    return torch.cat(fields).float().std(0, unbiased=False).clamp_min(1e-4) if fields else None


def _law_summary(x, side):
    grid = x.reshape(len(x), side, side, side, -1)
    rough = torch.stack([(grid - grid.roll(1, ax)).abs().mean((1, 2, 3)) for ax in (1, 2, 3)], 1)
    return torch.cat([x.mean(1), x.std(1, unbiased=False), x.amax(1), x.amin(1), rough.flatten(1)], -1)


def classify_regime(p):
    if p["kind"] == "sphere" and float(p["param"]) == 0:
        return "G0_quiescent"
    if float(p.get("T_hold", p.get("T_K"))) > BENCHMARK_SPECS[p["material"]]["Tm"]:
        return "G3_melting"
    return "G2_front" if p["kind"] == "slab_z" else "G1_saddle"


@torch.inference_mode()
def law_packet(runner, p, sym, result, times, info, axis, scale):
    """Score template laws and, for aligned MD replicas, conditional forecasts."""
    if sym is None or axis is None or scale is None:
        return [], []
    side = runner.side
    pr, sp = p["proj"][side], sym["proj"][side]
    n0, _, counts, _, inv, *_ = result
    b, b2, dev = len(pr["hists"]), len(sp["pitches"]), inv.device
    if min(b, b2) < 2 or len(inv) // b < 2:
        return [], []
    m, remainder = divmod(len(inv), b)
    if remainder:
        raise ValueError("Inconsistent draw counts across histories")
    scale = torch.as_tensor(scale, device=dev).float()
    if scale.shape != (18,) or not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Expected 18 fixed positive calibration scales")
    last = _history(pr, runner.model.cfg)[:, -1]
    observed = universal_invariants(torch.as_tensor(last, device=dev))
    initial = torch.as_tensor(sp["t0_inv"], device=dev).float()
    paired = (b == b2 and np.allclose(pr["pitches"], sp["pitches"], rtol=1e-4, atol=1e-4)
              and torch.allclose(observed, initial, rtol=5e-3, atol=5e-3))
    base_phi = universal_phi(initial, axis).mean(-1)
    wm_base_phi = universal_phi(observed, axis).mean(-1)
    rows, histories = [], []
    keys = list(sp["key_ps"])
    for k, t in enumerate(times):
        if t not in keys:
            continue
        y = torch.as_tensor(sp["key_inv"][:, keys.index(t)], device=dev)
        x, y = inv[:, k].to(y.dtype).float(), y.float()
        if not (torch.isfinite(x).all() & torch.isfinite(y).all()):
            raise FloatingPointError("Nonfinite evaluation field")
        u, v = x / scale, y / scale
        phi_x = universal_phi(x, axis).mean(-1).view(b, m) - wm_base_phi[:, None]
        phi_y = universal_phi(y, axis).mean(-1) - base_phi
        row = dict(info, material=p["material"], kind=p["kind"], param=p["param"], T_K=p["T_hold"],
                   regime=classify_regime(p), paired_replicas=paired, B=b, B_md=b2, M=m,
                   horizon_ps=t, horizon_steps=round(t / STEP_PS), history_fields=HISTORY,
                   history_ps=HISTORY * STEP_PS, step_ps=STEP_PS)
        scores, per_history = {}, {}
        views = dict(field=(u.unflatten(0, (b, m)), v),
                     summary=(_law_summary(u, side).unflatten(0, (b, m)), _law_summary(v, side)),
                     phi=(phi_x, phi_y))
        if t == 40 and "md_fut_tot" in p and len(p["md_fut_tot"]) == b:
            # Count labels come from the history packet even for independent symmetric fields.
            delta = (counts[:, k] - n0).view(b, m)
            target = torch.as_tensor(p["md_fut_tot"][:, t//2-1] - p["md_t0_tot"], device=dev).float()
            views["count"] = ((delta / ATOMS).unsqueeze(-1), (target / ATOMS).unsqueeze(-1))
            prob, truth = (delta > 350).float().mean(1), (target > 350).float()
            bs = (prob - truth).square() - prob * (1 - prob) / (m - 1)
            scores.update(p_grow=prob.mean(), md_p_grow=truth.mean(), fair_brier=bs.mean())
            per_history.update(p_grow=prob, md_grow=truth, fair_brier=bs)
        for name, (a, target) in views.items():
            ed, fair = clustered_energy(a, target, paired=paired or name == "count")
            scores[f"ED_{name}_template"] = ed
            if fair is not None:
                scores[f"ES_{name}"] = fair.mean()
                per_history[f"ES_{name}"] = fair
        if paired:
            values = torch.stack(list(per_history.values()), 1).tolist()
            histories.extend(dict(row, replica_id=r, **dict(zip(per_history, v))) for r, v in enumerate(values))
        row.update(zip(scores, torch.stack(list(scores.values())).tolist()))
        rows.append(row)
    return rows, histories


def pareto_retention_table(law_packets_df, baseline, metric="ED_summary_template", n_boot=2000,
                           abs_tol=.015, rel_tol=.10, seed=0):
    """Bootstrap matched packet differences after averaging checkpoint seeds."""
    keys = ["regime", "material", "kind", "param", "T_K", "horizon_ps"]
    cols = ["regime", "model", "n_clusters", "baseline_mean", "candidate_mean", "delta_mean",
            "ci95_upper", "tol", "status"]
    if law_packets_df.empty:
        return pd.DataFrame(columns=cols)
    means = law_packets_df.groupby([*keys, "model"])[metric].mean().reset_index()
    ref = means.loc[means.model == baseline, [*keys, metric]].rename(columns={metric: "ref"})
    pairs = means[means.model != baseline].merge(ref, on=keys).dropna(subset=[metric, "ref"])
    rng, rows = np.random.default_rng(seed), []
    for (regime, model), group in pairs.groupby(["regime", "model"]):
        delta = (group[metric] - group.ref).to_numpy()
        upper = np.quantile(rng.choice(delta, (n_boot, len(delta))).mean(1), .95)
        base = group.ref.mean()
        tol = max(abs_tol, rel_tol * abs(base))
        rows.append((regime, model, len(delta), base, group[metric].mean(), delta.mean(),
                     upper, tol, "PASS" if upper <= tol else "FAIL"))
    return pd.DataFrame(rows, columns=cols)


def _schedule(materials):
    for i, (mat, spec) in enumerate(BENCHMARK_SPECS.items()):
        if mat not in materials:
            continue
        for test, n, base, stride, cases in (
            ("A", 6, 10000, 50, [("sphere", r, spec["T_rc"]) for r in spec["radii"]]),
            ("B", 8, 50000, 70, [(k, r, spec["T_rc"]) for k, r in spec["topo_params"]]),
            ("C", 4, 90000, 90, [("slab_z", spec["slab_cells"], t) for t in spec["front_temps"]])):
            for j, (kind, r, temp) in enumerate(cases):
                yield test, mat, kind, r, temp, n, base + i*1000 + j*stride


def _template(md, spec, mat, kind, r, seed):
    rng = np.random.default_rng(seed)
    bcc = spec["lattice"] == "bcc"
    q, box = (md.bulk_bcc(16, spec["a0"]*1.028) if bcc else
              md.bulk_fcc(13, 3.63 if mat == "Ni" else spec["a0"]*1.020))
    def distance(d):
        return np.linalg.norm(d - box*np.rint(d/box), axis=-1)
    mask = np.zeros(len(q), bool)
    if kind == "slab_z":
        mask = abs(q[:, 2] - .5*box[0]) <= .5*r*(box[0]/(16 if bcc else 13))
    elif kind.endswith("droplets"):
        for c in product((.25, .75), repeat=3):
            if kind == "8_droplets" or c.count(.75) % 2 == 0:
                mask |= distance(q-box*c) <= r
    elif r > .5:
        mask = distance(q-box*.5) <= r
    core, outer = q[mask], q[~mask]
    if len(q) > ATOMS:
        outer = outer[np.sort(rng.permutation(len(outer))[:ATOMS-len(core)])]
    if bcc:
        far = (distance(outer[:, None]-core) > 3).all(1)
        outer[far] = (outer[far]+rng.uniform(-.24, .24, (far.sum(), 3))) % box
    return np.concatenate([core, outer]), box, len(core)


def _simulate(test, mat, kind, r, temp, n, seed, sides, with_vel_hists=False):
    from tools.md import fast_eam_gpu as md
    from tools.md.generate import MATERIALS
    from . import _gpu_fields as gpu_fields

    meter.configure_precision("cuda")
    spec = MATERIALS[mat]
    q, box, m = _template(md, spec, mat, kind, r, seed)
    hot, blocks = (2950., 320) if spec["lattice"] == "bcc" else (spec["tm_est"]*1.25, 240)
    end = min(temp, BENCHMARK_SPECS[mat]["Tm"]*.9)
    keys, score = (FRONT, 12) if test == "C" else ((20, 40), 40)
    def velocities(t, offset):
        return md.thermal_velocities(mat, ATOMS, t, batches=n, seed=seed+offset)
    with md.FastEAMBatchedGPU(mat, ATOMS, batches=n, seed=seed+11, device=0) as sim:
        v = velocities(hot, 1)
        v[:, :m] = 0
        sim.set_state(q, v, box)
        for k in range(-blocks, 100):
            t = (hot if k < 0 else hot+(end-hot)*((k+.5)/100)) * max(.25, (ATOMS-m)/ATOMS)
            sim.step_block(20, mode=md.MODE_NVT, temp_start=t, tau_t=.06)
            if m:
                st = sim.get_state()
                st["q"][:, :m], st["v"][:, :m] = q[:m], 0
                sim.set_state(st["q"], st["v"], st["box"], seed=seed+k+(100+blocks if k < 0 else 600))
        st = sim.get_state()
        sim.set_state(st["q"], velocities(temp, 999), st["box"], seed=seed+1234)
        hold = dict(mode=md.MODE_NPT_ISO, temp_start=temp, tau_p=.5, compressibility=spec["beta"])
        sim.step_block(400, tau_t=.08, **hold)
        bursts = {}
        for t in (0, *keys):
            frames = []
            for j in range(-HISTORY if not t else -5, 1):
                target = 400 + (HISTORY+t*10+j)*100
                if target > sim.elapsed_steps:
                    sim.step_block(target-sim.elapsed_steps, **hold)
                if sim.elapsed_steps != target:
                    raise ValueError("MD clock mismatch")
                st = sim.get_state()
                frames.append((st["q"] % st["box"][:, None], st["box"], st.get("v")))
            bursts[t] = [np.stack(a, 1) for a in zip(*frames) if a[0] is not None]
    q0, b0, *v0 = bursts[0]
    if with_vel_hists and not v0:
        raise ValueError("Missing MD velocities")
    proj = {}
    for side in sides:
        rows = []
        for i in range(n):
            r0 = float(gpu_fields.estimate_r0(q0[i, -1], b0[i, -1], device="cuda"))
            def project(t):
                size = HISTORY+1 if with_vel_hists and not t else 6 if t == score else 2
                q, b, *v = (a[i, -size:] for a in bursts[t])
                kwargs = dict(velocities=v[0], vel_fields=True) if v else {}
                return gpu_fields.project_trajectory(q, b, r0=r0, side=side, **kwargs)
            fields = {t: project(t) for t in bursts}
            last = torch.stack([x[-1] for x in fields.values()])
            inv = universal_invariants(last).half().cpu().numpy()
            row = dict(pitches=np.float32(np.cbrt(b0[i, -1].prod())/(side*r0)), t0_inv=inv[0],
                       key_inv=inv[1:], meter_ang5=fields[score][..., -25:-3].half().cpu().numpy())
            if last.size(-1) == 50:
                vel = last[..., 4:10].flatten(-2).half().cpu().numpy()
                row.update(t0_vel=vel[0], key_vel=vel[1:])
            if with_vel_hists:
                h = fields[0].half().cpu().numpy()
                row.update(hists=np.concatenate((h[..., :4], h[..., -40:]), -1), hists_vel=h[..., 4:10])
            rows.append(row)
        proj[side] = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        proj[side].update(key_ps=keys, meter_ps=score)
    return dict(material=mat, kind=kind, param=r, T_hold=temp, box_L=float(b0[:, -1, 0].mean()),
                proj=proj, **timing(HISTORY, keys[-1]*10))


def _history(pr, cfg):
    h = pr["hists"]
    if cfg.vel_fields and h.shape[-1] < 50:
        if "hists_vel" not in pr:
            raise ValueError("Collective velocities require cache --with-vel-hists")
        h = np.concatenate((h[..., :-40], pr["hists_vel"], h[..., -40:]), -1)
    return h


def _summary(runner, p, result, times, sym, axis, md_cache, info, profiles, coupling):
    n0, z0, counts, z, inv, *vel = result
    side, mat, temp = runner.side, p["material"], p["T_hold"]
    front = times == FRONT
    t = 12 if front else 40
    k = times.index(t)
    phase_scale = .5*p["box_L"]/12 if front else 1.
    count_scale = phase_scale/ATOMS if front else 1.
    delta = (counts[:, k]-n0).view(len(p["proj"][side]["pitches"]), -1)
    change = delta.mean(1)*count_scale
    sem = change.std()/len(change)**.5 if len(change) > 1 else 0.
    row = dict(info, material=mat, T_K=temp, **timing(p["proj"][side]["hists"].shape[1], times[-1]*10))
    if "md_fut_tot" in p:
        md_delta = p["md_fut_tot"][:, t//2-1]-p["md_t0_tot"]
        row["md_v" if front else "md_dN_40ps"] = np.mean(md_delta)*count_scale
        if not front:
            row.update(n0_tot=p["md_t0_tot"].mean(), md_p_grow=np.mean(md_delta > 350))
    if front:
        row.update(T_over_Tm=temp/BENCHMARK_SPECS[mat]["Tm"], n0_tot=n0.mean(), n12_tot=counts[:, k].mean(),
                   n32_tot=counts[:, -1].mean(), v_front_A_ps=change.mean(), v_front_sem=sem)
        entry = dict(info, T_K=temp, t_ps=[0, *times], profiles=torch.cat([z0[:, None], z], 1).mean(0).tolist())
        profiles[f"{info['model']}:{info['seed']}:{side}:{mat}:{temp}"] = entry
    else:
        row.update(dict(R_A=p["param"]) if p["kind"] == "sphere" else dict(topology=p["kind"], param=p["param"]))
        row.update(wm_n0_tot=n0.mean(), n40_tot=counts[:, k].mean(), dN_40ps=change.mean(),
                   dN_sem=sem, p_grow=(delta > 350).float().mean())
    if sym:
        sp, dev = sym["proj"][side], inv.device
        if sp.get("meter_ps", t) != t:
            raise ValueError("Mismatched MD Meter horizon")
        if id(sym) not in md_cache:
            pitch = torch.as_tensor(sp["pitches"], device=dev).float()
            cfg = runner.model.cfg
            geo = geometry(side, pitch, cfg.interaction_r0, cfg.noise_r0, cfg.noise_mix)
            with amp_context(dev):
                md_cache[id(sym)] = runner.observe.measure(torch.as_tensor(sp["meter_ang5"], device=dev).float(), geo)[0]
        row["md_meter_v" if front else "md_meter_dN_40ps"] = (md_cache[id(sym)].mean()-n0.mean())*count_scale
        truth = torch.as_tensor(sp["key_inv"], device=dev)
        inv = inv.to(truth.dtype)  # same precision on both sides of the comparison
        j = list(sp["key_ps"]).index(t)
        independent = len(truth) != len(change)
        row.update(gpu_w1_errors(inv[:, k], truth[:, j], axis["contrast"], independent=independent))
        initial = universal_phi(torch.as_tensor(sp["t0_inv"], device=dev), axis)
        phases = []
        for key, x, idx in (("md", truth, j), ("wm", inv, k)):
            phi = universal_phi(x, axis)
            phases.append(phi[:, idx])
            row[key+("_v_univ" if front else "_dPhi_40ps")] = (phi[:, idx].mean()-initial.mean())*phase_scale
            if front:
                curves = [a.reshape(len(a), -1, side).mean((0, 1)) for a in [initial, *phi.unbind(1)]]
                entry[key+"_phi_univ_z"] = torch.stack(curves).tolist()
        if vel:
            ref = torch.as_tensor(sp["key_vel"][:, j], device=dev)
            row.update(velocity_coord_coupling((truth[:, j], inv[:, k]), (ref, vel[0][:, k].to(ref.dtype)),
                                               phases, pool=coupling[info["model"], mat], independent=independent))
    metrics = [k for k in row if torch.is_tensor(row[k])]
    row.update(zip(metrics, torch.stack([row[k] for k in metrics]).tolist()))
    return row


def relative_error_scorecard(dfA, dfB, dfC, baseline=None):
    """Mean absolute curve error as a percentage of peak absolute MD signal."""
    scores = defaultdict(dict)
    for test, df, key in zip("ABC", (dfA, dfB, dfC), ("R_A", "topology", "T_K")):
        for index, group in df.groupby(["material", "model"]):
            s = scores[index]
            d = group.groupby(key).mean(numeric_only=True)
            s.update({test+"."+col: d[col].mean() for col in d.filter(regex="^(W1_|VC_)")})
            for wm, md in (("p_grow", "md_p_grow"), ("dN_40ps", "md_dN_40ps"), ("v_front_A_ps", "md_v"),
                           ("dN_40ps", "md_meter_dN_40ps"), ("v_front_A_ps", "md_meter_v"),
                           ("wm_dPhi_40ps", "md_dPhi_40ps"), ("wm_v_univ", "md_v_univ")):
                if md in d:
                    diff = (d[wm]-d[md]).abs()
                    scale = d[md].abs().max() or (1 if wm == "p_grow" else 1e-4)
                    s[test+"."+md] = 100*diff.mean()/max(scale, 1e-4)
                    if test == "A" and 0 in d.index and wm != "p_grow":
                        s["R0."+md] = 100*diff.loc[0]/(1 if "Phi" in md else ATOMS)
                        s["Rmax."+md] = 100*diff.iloc[-1]/max(abs(d[md].iloc[-1]), 1e-4)
    errors = pd.DataFrame(scores).T
    print("Relative Error vs MD (%)\n", errors.round(3).to_string(line_width=140))
    if baseline:
        ref = errors.xs(baseline, level=1)
        factors = errors.rdiv(ref, level=0).drop(columns=errors.filter(like="VC_corr_r").columns)
        print(f"Error Reduction Factor ({baseline} error / model error)\n",
              factors.round(3).to_string(line_width=140, na_rep="n/a"))
    return errors
