"""Isolated v3 MD generation campaign: full R20 train coverage, fast-quench R4 protocol, and 8192-atom train pool."""
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")

from fibwm import timing
from fibwm.data import check_clock, read_md
from tools.growth.reference import COLUMNS, groups
from tools.liquid.dense import EVENTS, events, plan as dense_plan
from tools.liquid.edges import OFFSETS, neighbors
from tools.liquid.melts import CASES, large_cases
from tools.paired_md.panel import PLAN

NEIGH8 = neighbors(8)
NEIGH12 = neighbors(12)
BITS = 1 << np.arange(len(OFFSETS))

OUT = Path("liquid_v3")
DATASETS = Path("../../datasets")
SEED_BASE = 763120001
SEED_STEP = 131

# Block A: Fill every missing/low-count R20 (20 ps ramp) 2048-atom training temperature across dense.py's 61-T grid.
BLOCK_A_NI_8 = (
    125, 200, 300, 400, 500, 550, 600, 650, 700, 750, 800,
    825, 875, 900, 925, 975, 1150, 1250, 1300, 1350, 1400,
)
BLOCK_A_AL_8 = (
    120, 160, 200, 260, 300, 310, 330, 340, 380, 425,
    475, 500, 550, 575, 650, 750, 800, 900, 950, 1000,
)
BLOCK_A_AL_4 = (700, 850)

# Block B: Fast-quench (4 ps ramp by default) 2048-atom paired train (6) + test (8) protocol to eliminate 20 ps nose pre-ordering.
BLOCK_B_TEMPS = {
    "Ni": (125, 150, 200, 250, 300, 350, 450, 550, 650, 750, 850, 950, 1050, 1150, 1250),
    "Al": (120, 160, 200, 240, 280, 320, 360, 400, 450, 520, 600, 700, 800),
}

# Block C: 8192-atom R20 (20 ps ramp) training pool (6 parents/T) matched against dense.py's 488-run 8192-atom test grid.
BLOCK_C_TEMPS = {
    "Ni": (125, 200, 250, 350, 450, 550, 650, 750, 850, 900, 950, 1050, 1150, 1250, 1350),
    "Al": (120, 160, 200, 240, 280, 300, 320, 340, 360, 400, 450, 520, 575, 650, 800),
}


def tag_for(mat, n, cooling_ps, temp, rep):
    prefix = f"{mat}{n}"
    ramp = "" if cooling_ps == 20 else f"-q{cooling_ps}ps"
    return f"{prefix}{ramp}-T{temp}-melt{rep:03d}"


def reserved_seeds():
    used = {x[3] for x in CASES} | {x[3] for x in large_cases()} | {r["parent"] for r in dense_plan()}
    for candidate in (Path("liquid/archive.json"), Path("../liquid_v2/liquid/archive.json"), Path("../liquid_v1/liquid/archive.json")):
        if candidate.is_file():
            used |= {r["parent"] for r in json.loads(candidate.read_text())}
            break
    return used


def manifest(fast_cooling_ps=2):
    raw_a, raw_b, raw_c = [], [], []
    # Block A: 21*8 Ni + (20*8 + 2*4) Al = 336 train melts
    for t in BLOCK_A_NI_8:
        for j in range(8):
            raw_a.append(("A_r20_train2048", "liquid_v3_train2048_010ps", "Ni", t, 2048, 20, 120, 610 + j, "train"))
    for t in BLOCK_A_AL_8:
        for j in range(8):
            raw_a.append(("A_r20_train2048", "liquid_v3_train2048_010ps", "Al", t, 2048, 20, 120, 610 + j, "train"))
    for t in BLOCK_A_AL_4:
        for j in range(4):
            raw_a.append(("A_r20_train2048", "liquid_v3_train2048_010ps", "Al", t, 2048, 20, 120, 610 + j, "train"))

    # Block B: (15 Ni + 13 Al) * (6 train + 8 test) = 392 fast-quench melts
    rng = np.random.default_rng(20261216)
    ds_b = f"liquid_v3_quench{fast_cooling_ps}ps_010ps"
    for mat in ("Ni", "Al"):
        for t in BLOCK_B_TEMPS[mat]:
            perm = rng.permutation(14).tolist()
            train_set = set(perm[:6])
            for j in range(14):
                split = "train" if j in train_set else "test"
                raw_b.append((f"B_r{fast_cooling_ps}_quench2048", ds_b, mat, t, 2048, fast_cooling_ps, 120, 710 + j, split))

    # Block C: (15 Ni + 15 Al) * 6 = 180 8192-atom train melts
    for mat in ("Ni", "Al"):
        for t in BLOCK_C_TEMPS[mat]:
            for j in range(6):
                raw_c.append(("C_r20_train8192", "liquid_v3_train8192_010ps", mat, t, 8192, 20, 120, 810 + j, "train"))

    assert len(raw_a) == 336 and len(raw_b) == 392 and len(raw_c) == 180
    # Interleave deterministically across blocks & temperatures so early shards sample all regimes evenly.
    rng_order = np.random.default_rng(20261217)
    ordered = (
        [raw_a[i] for i in rng_order.permutation(len(raw_a)).tolist()]
        + [raw_b[i] for i in rng_order.permutation(len(raw_b)).tolist()]
        + [raw_c[i] for i in rng_order.permutation(len(raw_c)).tolist()]
    )
    # Mix A, B, C round-robin by quantiles so every GPU worker shares 8192 and 2048 load equally.
    buckets = [ordered[:336], ordered[336:728], ordered[728:]]
    cursors = [0, 0, 0]
    totals = [len(b) for b in buckets]
    mixed = []
    while sum(cursors) < sum(totals):
        best = max(
            (idx for idx in range(3) if cursors[idx] < totals[idx]),
            key=lambda idx: (totals[idx] - cursors[idx]) / totals[idx],
        )
        mixed.append(buckets[best][cursors[best]])
        cursors[best] += 1

    rows = []
    for k, (block, ds, mat, temp, n, cool_ps, hold_ps, rep, split) in enumerate(mixed):
        seed = SEED_BASE + SEED_STEP * k
        assert 1 <= seed < 900_000_000
        tag = tag_for(mat, n, cool_ps, temp, rep)
        hold_idx = cool_ps * 10
        origin = hold_idx + 16
        rows.append(
            dict(
                index=k,
                block=block,
                dataset=ds,
                material=mat,
                T=int(temp),
                n=int(n),
                cooling_ps=int(cool_ps),
                hold_ps=int(hold_ps),
                hold_index=hold_idx,
                forecast_origin=origin,
                last_forecast=origin + 960,
                frames=(cool_ps + hold_ps) * 10 + 1,
                rep=int(rep),
                parent=int(seed),
                split=split,
                tag=tag,
                path=(DATASETS / ds / mat / f"{tag}.npz").as_posix(),
            )
        )
    assert len(rows) == 908
    assert len({r["parent"] for r in rows}) == len({r["path"] for r in rows}) == 908
    used = reserved_seeds()
    assert used.isdisjoint({r["parent"] for r in rows}), "Seed collision with reserved pool!"
    return rows


def simulate_one(row):
    from tools.liquid.work_gpu import FILES, close, device_source, read, setup

    path = Path(row["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    mat, temp, rep, seed, split, n = (
        row["material"],
        row["T"],
        row["rep"],
        row["parent"],
        row["split"],
        row["n"],
    )
    cool_ps, hold_ps = row["cooling_ps"], row["hold_ps"]
    cool_frames = cool_ps * 10
    frames = row["frames"]
    assert frames == (cool_ps + hold_ps) * 10 + 1
    cool_steps = cool_frames * 100
    total_steps = (frames - 1) * 100

    if path.is_file():
        with np.load(path) as data:
            meta = json.loads(str(data["metadata"]))
            assert (
                meta["seed"],
                meta["T"],
                meta["split"],
                meta["n_atoms"],
                meta["cooling_ps"],
                meta["hold_ps"],
                meta["sha256"],
            ) == (seed, temp, split, n, cool_ps, hold_ps, PLAN[mat][2])
            check_clock(data["md_step"], 0.001)
            np.testing.assert_array_equal(data["md_step"], np.arange(frames, dtype=np.int64) * 100)
        return path

    start = time.monotonic()
    l, h, hot = setup(mat, n, True, seed)
    half = 20000 if mat == "Ni" else 15000
    l.commands_string(
        f"""run {half}
compute melt all msd com yes
thermo_style custom step temp press pe ke vol c_melt[4]
run {half}"""
    )
    msd = float(l.extract_compute("melt", 0, 1)[3])
    assert np.isfinite(msd) and msd > 10.0, f"Insufficient liquid melting MSD={msd}"
    l.commands_string(
        f"""thermo_style custom step temp press pe ke vol
uncompute melt
unfix bath
reset_timestep 0
fix bath all npt temp {hot} {temp} 0.1 iso 0 0 1.0
run 0"""
    )
    q = np.empty((frames, n, 3), np.float32)
    v = np.empty((frames, n, 3), np.float32)
    box = np.empty((frames, 3), np.float32)
    th = np.empty((frames, 3), np.float64)
    kv = np.empty((frames, 2), np.float64)
    ticks = np.empty(frames, np.int64)
    trace_frames = min(frames - 1, cool_frames + 50)
    trace = np.empty((trace_frames * 10 + 1, 6), np.float32)
    t_cursor = 0

    for i in range(frames):
        if i == cool_frames + 1:
            l.commands_string(f"unfix bath\nfix bath all npt temp {temp} {temp} 0.1 iso 0 0 1.0\nrun 0")
        if i:
            a, b = (0, cool_steps) if i <= cool_frames else (cool_steps, total_steps)
            if i <= trace_frames:
                for _ in range(10):
                    l.command(f"run 10 start {a} stop {b} pre no post no")
                    t_cursor += 1
                    trace[t_cursor] = [
                        l.get_thermo(k) for k in ("step", "temp", "press", "pe", "ke", "vol")
                    ]
            else:
                l.command(f"run 100 start {a} stop {b} pre no post no")
        else:
            trace[0] = [l.get_thermo(k) for k in ("step", "temp", "press", "pe", "ke", "vol")]
        lo, hi = l.extract_box()[:2]
        span = np.subtract(hi, lo)
        box[i] = span
        q[i] = np.mod(read(l, "x") - lo, span)
        v[i] = read(l, "v")
        ticks[i] = round(l.get_thermo("step"))
        th[i] = [l.get_thermo(k) for k in ("temp", "press", "pe")]
        kv[i] = [l.get_thermo(k) for k in ("ke", "vol")]

    version = l.version()
    close(l, h)
    assert t_cursor == trace_frames * 10
    check_clock(ticks, 0.001)
    np.testing.assert_array_equal(ticks, np.arange(frames, dtype=np.int64) * 100)
    assert all(np.isfinite(arr).all() for arr in (q, v, box, th, kv, trace)) and (box > 0).all()
    meta = dict(
        source=row["tag"],
        block=row["block"],
        dataset=row["dataset"],
        material=mat,
        T=temp,
        temperature_K=temp,
        rep=rep,
        replicate=rep,
        seed=seed,
        split=split,
        n=n,
        n_atoms=n,
        sha256=PLAN[mat][2],
        potential_sha256=PLAN[mat][2],
        potential_file=FILES[mat].name,
        dt=0.001,
        md_step_ps=0.001,
        step_ps=0.1,
        dt_ps=0.1,
        stride=100,
        hold_ps=hold_ps,
        cooling_ps=cool_ps,
        hold_index=row["hold_index"],
        forecast_origin=row["forecast_origin"],
        last_forecast=row["last_forecast"],
        melt_ps=2 * half * 0.001,
        melt_msd_A2=msd,
        ensemble="isotropic NPT",
        pressure_bar=0,
        thermostat_ps=0.1,
        barostat_ps=1.0,
        positions_dtype="float32",
        velocities_dtype="float32",
        lammps_version=version,
        backend="pcm_cuda_graph_fp32",
        kernel_sha256=hashlib.sha256(device_source()).hexdigest(),
        initial_lattice="fcc" if n == 2048 else "bcc",
        duration_s=time.monotonic() - start,
    )
    tmp = path.with_suffix(".tmp.npz")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            positions_A=q,
            velocities_A_ps=v,
            box_A=box,
            thermo_T_P_PE=th,
            thermo_KE_VOL=kv,
            quench_trace_001ps=trace,
            md_step=ticks,
            types=np.ones(n, np.uint8),
            atom_id=np.arange(1, n + 1),
            metadata=json.dumps(meta),
        )
    tmp.replace(path)
    print(
        "MD_SAVED",
        row["block"],
        row["tag"],
        seed,
        f"msd={msd:.1f}",
        f"Pmin={trace[:,2].min():.0f}",
        f"T_hold={th[cool_frames+50:,0].mean():.1f}",
        f"{time.monotonic()-start:.1f}s",
        flush=True,
    )
    return path


def local_targets_grid(xyz, box, recent, n, side, neigh):
    total_cells = side**3
    stride_id = n + 1
    cell = np.floor((xyz.astype(np.float64) % box) * side / box).astype(np.int64) % side
    cell = (cell[:, 0] * side + cell[:, 1]) * side + cell[:, 2]
    labels = recent[-1]
    sel = labels > 0
    mass = np.bincount(cell[sel], minlength=total_cells)
    comp = np.zeros(total_cells, dtype=np.int32)
    if sel.any():
        key, count = np.unique(cell[sel] * stride_id + labels[sel].astype(np.int64), return_counts=True)
        order = np.argsort(-count, kind="stable")
        sites, idx = np.unique(key[order] // stride_id, return_index=True)
        comp[sites] = (key[order[idx]] % stride_id).astype(np.int32)
    links = ((comp[:, None] > 0) & (comp[neigh] == comp[:, None])) @ BITS
    common = np.zeros(total_cells, dtype=np.int64)
    if len(recent) == 5:
        alive = np.all(np.asarray(recent) > 0, axis=0)
        common = np.bincount(cell[alive], minlength=total_cells)
    return np.stack((mass, common, links.ravel()), -1).astype(np.int16)


def pack_one(row, out_root=OUT):
    from tools.paired_md.phase import Observation

    pkt_dir = out_root / "packets"
    pkt_dir.mkdir(parents=True, exist_ok=True)
    seed = row["parent"]
    pkt_path = pkt_dir / f"{seed}.npz"
    sha_path = pkt_dir / f"{seed}.sha"
    json_path = pkt_dir / f"{seed}.json"
    if sha_path.is_file() and pkt_path.is_file() and json_path.is_file():
        return json.loads(json_path.read_text())

    raw_path = Path(row["path"])
    md = read_md(raw_path)
    with np.load(raw_path) as a:
        meta = json.loads(str(a["metadata"]))
        trace = a["quench_trace_001ps"].astype(np.float64)
        th = a["thermo_T_P_PE"].astype(np.float64)
        kv = a["thermo_KE_VOL"].astype(np.float64)
        initial_digest = hashlib.sha256(
            b"".join(a[k][0].tobytes() for k in ("positions_A", "velocities_A_ps", "box_A"))
        ).hexdigest()

    n = row["n"]
    hold_idx = row["hold_index"]
    origin = row["forecast_origin"]
    last_fc = row["last_forecast"]
    assert md["seed"] == seed and md["split"] == row["split"]
    assert meta["cooling_ps"] == row["cooling_ps"] and meta["sha256"] == PLAN[row["material"]][2]
    q, b, t = md["positions"], md["box"], md["timesteps"]
    check_clock(t, md["md_step_ps"])
    assert len(t) == row["frames"] and round(t[hold_idx] * md["md_step_ps"], 6) == row["cooling_ps"]

    stop = min(len(t), last_fc + 1 + 100)
    obs = Observation(row["material"], np.ones(n, np.uint8), component_minimum=2)
    recent = deque(maxlen=5)
    labels = []
    cells8 = []
    cells12 = []
    for i in range(stop):
        mass, _ = obs(q[i], b[i])
        rec = groups(obs.components, recent, n)
        assert mass == rec[0]
        labels.append(rec)
        if hold_idx + 1 <= i <= last_fc:
            y8 = local_targets_grid(q[i], b[i], recent, n, 8, NEIGH8)
            assert y8[:, 0].sum() == mass and y8[:, 1].sum() == rec[5]
            cells8.append(y8)
            if n == 8192:
                y12 = local_targets_grid(q[i], b[i], recent, n, 12, NEIGH12)
                assert y12[:, 0].sum() == mass and y12[:, 1].sum() == rec[5]
                cells12.append(y12)

    y = np.asarray(labels, dtype=np.int16)
    assert int(y[0, 0]) == 0, f"Residual unmelted crystal at start of cooling in {row['tag']}: {y[0,0]}"
    assert len(cells8) == 976
    strict = bool(y[: origin + 1, 0].max() == 0)
    pre8 = bool(y[: origin + 1, 6].max() >= 8)
    ev = events(y[origin + 1 : last_fc + 1], n)

    # Barostat & cooling diagnostics from 0.01 ps trace
    cool_trace_end = row["cooling_ps"] * 100
    hold_early = trace[cool_trace_end : cool_trace_end + 501]
    hold_late_vol = float(np.median(kv[hold_idx + 50 :, 1]))
    baro = dict(
        min_press_bar=round(float(trace[:, 2].min()), 2),
        max_press_bar=round(float(trace[:, 2].max()), 2),
        tensile_ps_below_minus20kbar=round(float((trace[:, 2] < -20000.0).sum() * 0.01), 3),
        tensile_ps_below_minus30kbar=round(float((trace[:, 2] < -30000.0).sum() * 0.01), 3),
        hold_5ps_temp_rmse_K=round(float(np.sqrt(np.mean((hold_early[:, 1] - row["T"]) ** 2))), 3),
        max_vol_overshoot_pct=round(float(100.0 * (trace[:, 5].max() - hold_late_vol) / hold_late_vol), 3),
        hold_mean_T_K=round(float(th[hold_idx + 20 :, 0].mean()), 3),
    )

    clock = timing(16, 960)
    payload = dict(
        connectivity=26,
        positions=q[hold_idx : last_fc + 1],
        box=b[hold_idx : last_fc + 1],
        timesteps=t[hold_idx : last_fc + 1],
        source=row["tag"],
        block=row["block"],
        dataset=row["dataset"],
        seed=seed,
        split=row["split"],
        material=row["material"],
        T=row["T"],
        n_atoms=n,
        cooling_ps=row["cooling_ps"],
        hold_ps=row["hold_ps"],
        hold_index=hold_idx,
        forecast_origin=origin,
        pool=row["block"],
        md_step_ps=md["md_step_ps"],
        initial=initial_digest,
        strict=strict,
        pre8=pre8,
        local=np.stack(cells8),
        targets=y,
        columns=COLUMNS,
        target_ticks=t[:stop],
        **clock,
    )
    if n == 8192:
        payload["local12"] = np.stack(cells12)

    tmp_pkt = pkt_path.with_suffix(".part.npz")
    np.savez_compressed(tmp_pkt, **payload)
    tmp_pkt.replace(pkt_path)
    pkt_sha = hashlib.sha256(pkt_path.read_bytes()).hexdigest()
    sha_path.with_suffix(".tmp").write_text(pkt_sha)
    sha_path.with_suffix(".tmp").replace(sha_path)

    stats = dict(
        **row,
        **clock,
        initial_sha256=initial_digest,
        packet_sha256=pkt_sha,
        melt_msd_A2=round(float(meta["melt_msd_A2"]), 3),
        strict=strict,
        pre8=pre8,
        cool_max_mass=int(y[: hold_idx + 1, 0].max()),
        hold_entry_mass=int(y[hold_idx, 0]),
        origin_mass=int(y[origin, 0]),
        **baro,
        **ev,
    )
    json_path.with_suffix(".tmp").write_text(json.dumps(stats, indent=2))
    json_path.with_suffix(".tmp").replace(json_path)
    print(
        "PACK_SAVED",
        row["block"],
        row["tag"],
        row["split"],
        f"strict={int(strict)}",
        f"pre8={int(pre8)}",
        f"p5={ev['p5']}",
        f"Pmin={baro['min_press_bar']:.0f}",
        flush=True,
    )
    return stats


def summarize(out_root=OUT):
    pkt_dir = out_root / "packets"
    files = sorted(pkt_dir.glob("*.json"))
    if not files:
        return
    results = [json.loads(f.read_text()) for f in files]
    assert len({r["initial_sha256"] for r in results}) == len(results), "Duplicate initial MD states!"
    grouped = defaultdict(list)
    for r in results:
        grouped[r["block"], r["material"], r["n"], r["cooling_ps"], r["split"], r["T"]].append(r)

    tmp = out_root / "points.tmp.csv"
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "block", "material", "atoms", "cooling_ps", "split", "T",
                "parents", "strict_count", "pre8_count", "min_press_bar",
                "event", "hits", "mean_ps", "se_ps", "censor_ps",
            ]
        )
        for key, rows in sorted(grouped.items()):
            strict_c = sum(bool(r["strict"]) for r in rows)
            pre8_c = sum(bool(r["pre8"]) for r in rows)
            pmin = min(r["min_press_bar"] for r in rows)
            for ev_name in EVENTS:
                vals = [r[ev_name] for r in rows]
                cens = [v if v is not None else 95.6 for v in vals]
                se = round(float(np.std(cens, ddof=1) / np.sqrt(len(cens))), 3) if len(cens) > 1 else ""
                writer.writerow(
                    [
                        *key,
                        len(rows),
                        strict_c,
                        pre8_c,
                        pmin,
                        ev_name,
                        sum(v is not None for v in vals),
                        round(float(np.mean(cens)), 3),
                        se,
                        95.6,
                    ]
                )
    tmp.replace(out_root / "points.csv")


def run_probe():
    probe_dir = OUT / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_rows = []
    specs = [("Ni", 125, 2), ("Ni", 125, 4), ("Al", 120, 2), ("Al", 120, 4)]
    for idx, (mat, temp, cool_ps) in enumerate(specs):
        seed = 799900001 + 131 * idx
        hold_idx = cool_ps * 10
        origin = hold_idx + 16
        tag = f"probe-{mat}2048-q{cool_ps}ps-T{temp}"
        probe_rows.append(
            dict(
                index=idx,
                block="probe",
                dataset="probe",
                material=mat,
                T=temp,
                n=2048,
                cooling_ps=cool_ps,
                hold_ps=120,
                hold_index=hold_idx,
                forecast_origin=origin,
                last_forecast=origin + 960,
                frames=(cool_ps + 120) * 10 + 1,
                rep=990 + idx,
                parent=seed,
                split="test",
                tag=tag,
                path=(probe_dir / f"{tag}.npz").as_posix(),
            )
        )
    out = []
    for r in probe_rows:
        simulate_one(r)
        out.append(pack_one(r, out_root=probe_dir))
    (probe_dir / "probe_summary.json").write_text(json.dumps(out, indent=2))
    print("PROBE_SUMMARY", json.dumps(out, indent=2), flush=True)


def run_shard(worker_id, num_workers, fast_cooling_ps=2):
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    rows = manifest(fast_cooling_ps=fast_cooling_ps)
    if worker_id == 0:
        tmp = OUT / "manifest.tmp.json"
        tmp.write_text(json.dumps(rows, indent=2))
        tmp.replace(OUT / "manifest.json")
    subset = rows[worker_id::num_workers]
    print(f"SHARD {worker_id}/{num_workers}: {len(subset)} trajectories assigned (fast_cooling_ps={fast_cooling_ps})", flush=True)
    pending = []
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        for r in subset:
            if shutil.disk_usage(".").free < 20_000_000_000:
                raise RuntimeError("Low disk space (<20 GB)")
            while len(pending) >= 6:
                done_now = [f for f in pending if f.done()]
                if not done_now:
                    time.sleep(0.5)
                    continue
                for f in done_now:
                    f.result()
                    pending.remove(f)
            sha_path = OUT / "packets" / f"{r['parent']}.sha"
            if not (sha_path.is_file() and (OUT / "packets" / f"{r['parent']}.json").is_file()):
                simulate_one(r)
                pending.append(pool.submit(pack_one, r, OUT))
            for f in [x for x in pending if x.done()]:
                f.result()
                pending.remove(f)
        for f in pending:
            f.result()
    with (OUT / "summary.lock").open("w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        summarize(OUT)
    print(f"SHARD_DONE {worker_id}/{num_workers}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        OUT.mkdir(parents=True, exist_ok=True)
        rows = manifest(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
        (OUT / "manifest.json").write_text(json.dumps(rows, indent=2))
        print("MANIFEST", len(rows), "train=", sum(r["split"] == "train" for r in rows), "test=", sum(r["split"] == "test" for r in rows))
    elif cmd == "probe":
        run_probe()
    elif cmd == "shard":
        run_shard(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif cmd == "summarize":
        summarize(OUT)
    else:
        raise ValueError(f"Unknown command: {cmd}")
