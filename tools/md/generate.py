"""Portable GPU MD dataset generator for Al, Ni, Mg, Fe and equiatomic AlNi.

Examples:
    python -m tools.md.generate --out raw_8192 --materials Al Ni Mg --atoms 8192 --reps 5
    python -m tools.md.generate --out raw_fe --materials Fe --atoms 8192 --hold-ps 400 --reps 6
    python -m tools.md.generate --probe-fe --atoms 8192 --hold-ps 500 --reps 4
    python -m tools.md.generate --probe-alni --atoms 2048 --hold-ps 400 --reps 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .fast_eam_gpu import (
    FastEAMBatchedGPU,
    MODE_NPT_ISO,
    bulk_bcc,
    bulk_fcc,
    thermal_velocities,
)

KERNEL_SHA256 = hashlib.sha256((Path(__file__).resolve().parent / "fast_eam_gpu.cu").read_bytes()).hexdigest()

MATERIALS = {
    "Al": dict(lattice="fcc", a0=4.05, t_hot=1600.0, melt_ps=30, beta=3.0e-6, tm_est=926.0,
               temps=[160, 220, 280, 320, 360, 400, 450, 500, 575, 700], seed_base=881_000_000),
    "Ni": dict(lattice="fcc", a0=3.68, t_hot=2300.0, melt_ps=40, beta=1.0e-6, tm_est=1700.0,
               temps=[200, 350, 500, 650, 750, 850, 925, 1000, 1100, 1300], seed_base=882_000_000),
    "Mg": dict(lattice="hcp", a0=4.53, t_hot=1500.0, melt_ps=30, beta=3.0e-6, tm_est=923.0,
               temps=[150, 240, 320, 400, 480, 560, 650, 800], seed_base=883_000_000),
    "Fe": dict(lattice="bcc", a0=2.866, t_hot=2800.0, melt_ps=30, beta=1.2e-6, tm_est=1772.0,
               temps=[600, 750, 850, 900, 950, 1000, 1050, 1100, 1200, 1350], seed_base=884_000_000),
    "AlNi": dict(lattice="b2", a0=2.88, t_hot=2500.0, melt_ps=40, beta=1.5e-6, tau_p=0.5,
                 temps=[500, 650, 800, 900, 1000, 1100, 1200, 1300, 1400, 1550], seed_base=885_000_000),
}


def init_bulk(mat: str, n: int) -> tuple[np.ndarray, np.ndarray, str, np.ndarray]:
    """Return coordinates, lengths, starting lattice and zero-based table types."""
    spec = MATERIALS[mat]
    if mat == "AlNi":
        for count, build, a, name in ((2, bulk_bcc, spec["a0"], "b2"), (4, bulk_fcc, 3.64, "fcc")):
            cells = round((max(n, 0) / count) ** (1/3))
            if cells > 0 and count*cells**3 == n:
                q, box = build(cells, a)
                return q, box, name, np.tile(np.array([0, 1], dtype=np.uint8), n//2)
        raise ValueError("AlNi requires 2*n^3 or 4*n^3 atoms")
    if n not in (2048, 8192, 16384):
        raise ValueError(f"Unsupported atom count {n} (expected 2048, 8192, or 16384)")
    types = np.zeros(n, dtype=np.uint8)
    if n == 8192:
        if spec["lattice"] == "bcc":
            q, box = bulk_bcc(16, spec["a0"])
            return q, box, "bcc", types
        a_bcc = spec["a0"] / (2.0 ** (1.0 / 3.0))
        q, box = bulk_bcc(16, a_bcc)
        return q, box, "bcc_matched_density", types
    a_fcc = spec["a0"] * (2.0 ** (1.0 / 3.0)) if spec["lattice"] == "bcc" else spec["a0"]
    q, box = bulk_fcc(8 if n == 2048 else 16, a_fcc)
    return q, box, "fcc" if spec["lattice"] == "fcc" else "fcc_matched_density", types


def melt_and_verify(md: FastEAMBatchedGPU, mat: str, seed: int) -> np.ndarray:
    spec = MATERIALS[mat]
    t_hot, beta = spec["t_hot"], spec["beta"]
    tau_p = spec.get("tau_p", 0.5)
    half_steps = spec["melt_ps"] * 500
    md.step_block(half_steps, mode=MODE_NPT_ISO, dt=0.001, temp_start=t_hot, temp_end=t_hot,
                  tau_t=0.1, tau_p=tau_p, compressibility=beta)
    s_prev = md.get_state()
    disp = np.zeros_like(s_prev["q"])
    for _ in range(max(1, half_steps // 1000)):
        md.step_block(1000, mode=MODE_NPT_ISO, dt=0.001, temp_start=t_hot, temp_end=t_hot,
                      tau_t=0.1, tau_p=tau_p, compressibility=beta)
        s_curr = md.get_state()
        dq = s_curr["q"] - s_prev["q"]
        dq -= s_curr["box"][:, None, :] * np.rint(dq / s_curr["box"][:, None, :])
        disp += dq
        s_prev = s_curr
    msd = np.mean(np.sum(disp * disp, axis=-1), axis=-1)
    if not (np.isfinite(msd).all() and (msd > 15.0).all()):
        raise RuntimeError(f"Insufficient melt MSD for {mat} (seed={seed}): {msd.tolist()}")
    return msd


def record_quantized(md: FastEAMBatchedGPU, *, n_frames: int, temp_start: float, temp_end: float,
                     beta: float, ramp_steps: int, tau_p: float = 0.5) -> dict:
    b, n = md.batches, md.atoms
    total_f = n_frames + 1
    q_f16 = np.empty((b, total_f, n, 3), dtype=np.float16)
    v_f16 = np.empty((b, total_f, n, 3), dtype=np.float16)
    box_f32 = np.empty((b, total_f, 3), dtype=np.float32)
    th_f64 = np.empty((b, total_f, 3), dtype=np.float64)
    pxyz_f64 = np.empty((b, total_f, 3), dtype=np.float64)
    max_err = np.zeros(b, dtype=np.float64)
    steps_arr = np.arange(total_f, dtype=np.int64) * 100

    def capture(idx: int, st: dict):
        bx = st["box"]
        qw = np.mod(st["q"], bx[:, None, :])
        qf = qw.astype(np.float16)
        err = qf.astype(np.float64) - qw
        err -= bx[:, None, :] * np.rint(err / bx[:, None, :])
        np.maximum(max_err, np.max(np.abs(err), axis=(1, 2)), out=max_err)
        q_f16[:, idx] = qf
        v_f16[:, idx] = st["v"].astype(np.float16)
        box_f32[:, idx] = bx.astype(np.float32)
        pxyz_f64[:, idx] = st["press_xyz"]
        th_f64[:, idx, 0] = st["temp"]
        th_f64[:, idx, 1] = st["press_xyz"].mean(axis=1)
        th_f64[:, idx, 2] = st["pe"]

    capture(0, md.get_state())
    for i in range(1, total_f):
        offset = (i - 1) * 100
        if ramp_steps > 0 and offset < ramp_steps:
            md.step_block(100, mode=MODE_NPT_ISO, dt=0.001, temp_start=temp_start, temp_end=temp_end,
                          tau_t=0.1, tau_p=tau_p, compressibility=beta,
                          ramp_offset=offset, total_ramp_steps=ramp_steps)
        else:
            md.step_block(100, mode=MODE_NPT_ISO, dt=0.001, temp_start=temp_end, temp_end=temp_end,
                          tau_t=0.1, tau_p=tau_p, compressibility=beta)
        capture(i, md.get_state())
    return dict(q_f16=q_f16, v_f16=v_f16, box_f32=box_f32, th_f64=th_f64,
                pxyz_f64=pxyz_f64, steps=steps_arr, max_err=max_err)


def save_npz(target: Path, *, q_f16, v_f16, box_f32, th_f64, pxyz_f64, md_step, max_err, meta,
             types=None):
    if not math.isfinite(max_err) or max_err > 0.05:
        raise ValueError(f"Position quantization error too large ({max_err:.4f} A) for {target}")
    if not (np.isfinite(q_f16).all() and np.isfinite(v_f16).all() and np.isfinite(box_f32).all()
            and np.isfinite(th_f64).all() and (box_f32 > 0).all()):
        raise FloatingPointError(f"Non-finite values in {target}")
    n = q_f16.shape[1]
    if md_step.shape != (len(q_f16),) or not np.all(np.diff(md_step) == 100):
        raise ValueError("Expected consecutive 0.1 ps frames")
    if types is None and meta.get("material") != "AlNi":
        types = np.zeros(n, dtype=np.uint8)
    types = np.asarray(types)
    if types.shape != (n,) or types.dtype.kind not in "iu" or types.min() < 0 or types.max() >= 255:
        raise ValueError("Expected one zero-based species index per atom")
    digest = hashlib.sha256(q_f16[0].tobytes() + v_f16[0].tobytes() + box_f32[0].tobytes()).hexdigest()
    full_meta = dict(
        meta,
        n=int(n), n_atoms=int(n), frames=int(len(md_step)),
        dt=0.001, md_step_ps=0.001, step_ps=0.1, dt_ps=0.1, stride=100,
        positions_dtype="float16", velocities_dtype="float16",
        max_position_quant_err_A=float(max_err), initial_sha256=digest,
        engine="fast_eam_gpu_batched_fp64_state_fp32_force",
        thermostat="bussi_csvr", barostat="c_rescale", kernel_sha256=KERNEL_SHA256,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.npz")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            positions_A=q_f16, velocities_A_ps=v_f16, box_A=box_f32,
            thermo_T_P_PE=th_f64, press_xyz_bar=pxyz_f64,
            md_step=md_step.astype(np.int64), types=types.astype(np.uint8) + 1,
            atom_id=np.arange(1, n + 1, dtype=np.int64), metadata=json.dumps(full_meta),
        )
    tmp.replace(target)


def generate(out_dir: Path, materials: list[str], *, atoms: int = 8192, cool_ps: int = 20,
             hold_ps: int = 120, age_ps: int = 0, reps: int = 5, temps_override: list[int] | None = None,
             seed_offset: int = 0, device: int = 0, writers: int = 6):
    out_dir.mkdir(parents=True, exist_ok=True)
    record_cool = 0 if age_ps > 0 else cool_ps
    total_frames = (record_cool + hold_ps) * 10
    with ThreadPoolExecutor(max_workers=writers) as pool:
        pending = []
        for mat in materials:
            spec = MATERIALS[mat]
            tau_p = spec.get("tau_p", 0.5)
            temps = temps_override or spec["temps"]
            q0, box0, init_lat, types = init_bulk(mat, atoms)
            for ti, T in enumerate(temps):
                tag = f"q{cool_ps}ps-a{age_ps}ps" if age_ps > 0 else f"q{cool_ps}ps"
                targets = [out_dir / mat / f"{mat}{atoms}-{tag}-T{T:04d}-melt{r:03d}.npz"
                           for r in range(reps)]
                if all(t.exists() for t in targets):
                    print(f"[SKIP] {mat} T={T}K ({reps} reps exist)", flush=True)
                    continue
                t0 = time.perf_counter()
                seed_batch = spec["seed_base"] + seed_offset + ti * 1000
                v0 = thermal_velocities(mat, atoms, spec["t_hot"], batches=reps, seed=seed_batch, types=types)
                with FastEAMBatchedGPU(mat, atoms, batches=reps, seed=seed_batch + 17, device=device) as md:
                    md.set_state(q0, v0, box0, types)
                    msd = melt_and_verify(md, mat, seed_batch)
                    if age_ps > 0:
                        md.step_block(cool_ps * 1000, mode=MODE_NPT_ISO, dt=0.001,
                                      temp_start=spec["t_hot"], temp_end=float(T),
                                      tau_t=0.1, tau_p=tau_p, compressibility=spec["beta"])
                        md.step_block(age_ps * 1000, mode=MODE_NPT_ISO, dt=0.001,
                                      temp_start=float(T), temp_end=float(T),
                                      tau_t=0.1, tau_p=tau_p, compressibility=spec["beta"])
                    rec = record_quantized(
                        md, n_frames=total_frames,
                        temp_start=float(T) if age_ps > 0 else spec["t_hot"],
                        temp_end=float(T), beta=spec["beta"], ramp_steps=record_cool * 1000, tau_p=tau_p,
                    )
                hold_idx = record_cool * 10
                for r in range(reps):
                    if targets[r].exists():
                        continue
                    meta = dict(
                        source=targets[r].stem, material=mat, T=int(T), temperature_K=float(T),
                        rep=int(r), seed=int(seed_batch + r), parent=int(seed_batch + r),
                        cooling_ps=int(cool_ps), age_ps=int(age_ps), hold_ps=int(hold_ps),
                        hold_index=int(hold_idx), initial_lattice=init_lat, melt_msd_A2=float(msd[r]),
                        tau_p_ps=tau_p, compressibility_bar_inv=spec["beta"],
                    )
                    pending.append(pool.submit(
                        save_npz, targets[r],
                        q_f16=rec["q_f16"][r].copy(), v_f16=rec["v_f16"][r].copy(),
                        box_f32=rec["box_f32"][r].copy(), th_f64=rec["th_f64"][r].copy(),
                        pxyz_f64=rec["pxyz_f64"][r].copy(), md_step=rec["steps"].copy(),
                        max_err=float(rec["max_err"][r]), meta=meta, types=types,
                    ))
                dt = time.perf_counter() - t0
                dpe = (rec["th_f64"][:, -1, 2] - rec["th_f64"][:, hold_idx, 2]) / atoms
                cryst = int((dpe < -0.045).sum())
                print(f"[MD] {mat}{atoms} {tag} h{hold_ps}ps T={T:4d}K reps={reps}: "
                      f"msd={msd.mean():.1f} dPE/N={dpe.mean():+.4f} (min={dpe.min():+.4f}, cryst~{cryst}/{reps}) [{dt:.1f}s]",
                      flush=True)
        for fut in pending:
            fut.result()
    print("[MD] GENERATION COMPLETE", flush=True)


def probe_fe(atoms: int = 8192, hold_ps: int = 400, reps: int = 4, cool_ps: int = 20, device: int = 0):
    _probe("Fe", atoms, hold_ps, reps, cool_ps, device)


def probe_alni(atoms: int = 8192, hold_ps: int = 400, reps: int = 4, cool_ps: int = 20, device: int = 0):
    _probe("AlNi", atoms, hold_ps, reps, cool_ps, device)


def _probe(mat, atoms, hold_ps, reps, cool_ps, device):
    """In-memory TTT nose probe without writing large NPZ files."""
    import torch
    from tools.liquid.gpu_labels import crystal_components

    spec = MATERIALS[mat]
    tau_p = spec.get("tau_p", 0.5)
    q0, box0, _, types = init_bulk(mat, atoms)
    temps = [750, 850, 950, 1000, 1050, 1100, 1150, 1200, 1300] if mat == "Fe" else spec["temps"]
    checkpoints = [p for p in (100, 200, 300, 400, 500, hold_ps) if p <= hold_ps]
    checkpoints = sorted(set(checkpoints))
    print(f"=== {mat} PROBE (N={atoms}, cool={cool_ps}ps, hold={hold_ps}ps, reps={reps}) ===", flush=True)
    for ti, T in enumerate(temps):
        t0 = time.perf_counter()
        seed = 899_000_000 + ti * 100
        v0 = thermal_velocities(mat, atoms, spec["t_hot"], batches=reps, seed=seed, types=types)
        with FastEAMBatchedGPU(mat, atoms, batches=reps, seed=seed + 17, device=device) as md:
            md.set_state(q0, v0, box0, types)
            melt_and_verify(md, mat, seed)
            md.step_block(cool_ps * 1000, mode=MODE_NPT_ISO, dt=0.001, temp_start=spec["t_hot"],
                          temp_end=float(T), tau_t=0.1, tau_p=tau_p, compressibility=spec["beta"])
            pe0 = md.get_state()["pe"]
            cur = 0
            reports = []
            for cp in checkpoints:
                md.step_block((cp - cur) * 1000, mode=MODE_NPT_ISO, dt=0.001, temp_start=float(T),
                              temp_end=float(T), tau_t=0.1, tau_p=tau_p, compressibility=spec["beta"])
                cur = cp
                st = md.get_state()
                xyz = torch.as_tensor(st["q"], device=f"cuda:{device}", dtype=torch.float64)
                bx = torch.as_tensor(st["box"], device=f"cuda:{device}", dtype=torch.float64)
                ids, _, _ = crystal_components(xyz % bx[:, None], bx, mat)
                frac = (ids > 0).float().mean(1).cpu().numpy()
                dpe = (st["pe"] - pe0) / atoms
                reports.append(f"{cp}ps:cryst={(frac>0.05).sum()}/{reps}(max={frac.max()*100:.0f}%,dPE={dpe.min():+.3f})")
        print(f"  {mat} T={T:4d}K [{time.perf_counter()-t0:4.1f}s] | " + " | ".join(reports), flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--materials", nargs="+", choices=sorted(MATERIALS), default=["Al", "Ni"])
    cli.add_argument("--temps", nargs="+", type=int)
    cli.add_argument("--atoms", type=int, default=8192)
    cli.add_argument("--cool-ps", type=int, default=20)
    cli.add_argument("--age-ps", type=int, default=0)
    cli.add_argument("--hold-ps", type=int, default=120)
    cli.add_argument("--reps", type=int, default=5)
    cli.add_argument("--seed-offset", type=int, default=0)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--writers", type=int, default=6)
    probes = cli.add_mutually_exclusive_group()
    probes.add_argument("--probe-fe", action="store_true")
    probes.add_argument("--probe-alni", action="store_true")
    args = cli.parse_args(argv)
    if args.probe_fe or args.probe_alni:
        probe = probe_fe if args.probe_fe else probe_alni
        probe(atoms=args.atoms, hold_ps=args.hold_ps, reps=args.reps,
              cool_ps=args.cool_ps, device=args.device)
        return
    if args.out is None:
        cli.error("--out is required unless --probe-fe or --probe-alni is set")
    generate(args.out, args.materials, atoms=args.atoms, cool_ps=args.cool_ps,
             hold_ps=args.hold_ps, age_ps=args.age_ps, reps=args.reps, temps_override=args.temps,
             seed_offset=args.seed_offset, device=args.device, writers=args.writers)


if __name__ == "__main__":
    main()
