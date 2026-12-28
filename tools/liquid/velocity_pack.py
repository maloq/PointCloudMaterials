"""Join the two Ni/Al campaigns to their instantaneous velocities and archived PTM labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from fibwm import data, timing
from tools.liquid.gpu_labels import COLUMNS, label_trajectory
from tools.liquid.local_70_30 import HISTORY, split_parents

STEPS = 960
CLOCK = timing(HISTORY, STEPS)


def campaign(root, cooling):
    source = json.loads((root/"liquid_v3/manifest.json").read_text())
    records = {r["parent"]: r for r in source if r["n"] == 2048 and r["cooling_ps"] == cooling}
    # Assign by exactly the same stratum sizes and sorted seeds as v4.2.
    split = split_parents([dict(parent=k, material=r["material"], T=r["T"], initial=str(k))
                           for k, r in records.items()])
    return [dict(records[r["parent"]], split=r["split"]) for r in split]


def read(root, r):
    seed = r["parent"]
    start, stop = r["hold_index"], r["last_forecast"]+1
    with np.load(root/r["path"]) as raw, np.load(root/f"liquid_v3/packets/{seed}.npz") as pack:
        meta = json.loads(str(raw["metadata"]))
        time_step = meta["md_step_ps"]
        ticks = raw["md_step"]
        data.check_clock(ticks, time_step)
        q, b, v = raw["positions_A"], raw["box_A"], raw["velocities_A_ps"]
        ids = raw["atom_id"]
        digest = hashlib.sha256(b"".join(x[0].tobytes() for x in (q, v, b))).hexdigest()
        if (seed != meta["seed"] or int(pack["seed"]) != seed or str(pack["initial"]) != digest
                or str(pack["material"]) != r["material"] or meta["material"] != r["material"]
                or float(pack["T"]) != r["T"] or meta["T"] != r["T"]
                or start != meta["hold_index"] or start + HISTORY != meta["forecast_origin"]
                or stop-start != HISTORY+STEPS+1 or v.shape != q.shape or q.shape[1:] != (2048, 3)
                or ids.shape != (2048,) or len(np.unique(ids)) != 2048
                or not np.array_equal(pack["positions"], q[start:stop])
                or not np.array_equal(pack["box"], b[start:stop])
                or not np.array_equal(pack["timesteps"], ticks[start:stop])
                or float(pack["md_step_ps"]) != time_step or tuple(pack["columns"]) != COLUMNS
                or not np.array_equal(pack["target_ticks"][start+1:stop], ticks[start+1:stop])):
            raise ValueError(f"Raw frame, parent or PTM mismatch for {seed}")
        coord = hashlib.sha256(b"".join(np.asarray(x[start], dtype="<f4").tobytes() for x in (q,b)))
        row = dict(parent=seed, material=r["material"], T=float(r["T"]), n_atoms=2048,
                   initial=digest, coordinate_hash=coord.hexdigest(), hold_index=0,
                   source=str(seed), raw_path=r["path"], split=r["split"], side=8,
                   cooling_ps=r["cooling_ps"], strict=bool(pack["strict"]))
        md = dict(positions=q[start:stop], box=b[start:stop], timesteps=ticks[start:stop],
                  md_step_ps=time_step, seed=seed, source=str(seed), split=row["split"])
        ptm = pack["targets"][start+1:stop], pack["local"]
        return row, md, v[start:stop], ptm


def prepare_one(dest, bundle, device):
    row, md, v, ptm = bundle
    name = str(row["parent"])+".npz"
    data.prepare(md, dest/"fields"/name, device=device, velocities=v, history=HISTORY, forecast=STEPS)
    with np.load(dest/"fields"/name) as f:
        if int(f["side"]) != row["side"]:
            raise ValueError("PTM grid differs from field grid")
    # Match the saved 4.2 packet, including its initial four-frame survival warmup.
    y, local = label_trajectory(md["positions"], md["box"], row["material"], row["side"],
                                device=device, atom_budget=32768)
    for folder, (target, grid) in (("labels", (y[1:].int().cpu().numpy(), local[1:].int().cpu().numpy())),
                                   ("labels_ptm", ptm)):
        if target.shape != (976, len(COLUMNS)) or grid.shape != (976,512,3):
            raise ValueError(f"Broken {folder} label dimensions")
        np.savez(dest/folder/name, targets=target.astype(np.int32), local=grid.astype(np.int32),
                 columns=COLUMNS, ticks=md["timesteps"][1:], connectivity=26, **CLOCK, **row)
    return row


def build(root, dest, cooling, shard, count, device):
    for sub in ("fields","labels","labels_ptm"):
        (dest/sub).mkdir(parents=True, exist_ok=True)
    records = campaign(root, cooling)[shard::count]
    start = time.monotonic()
    rows = []
    # Keep at most three raw trajectories resident and overlap decompression with projection.
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(read, root, r) for r in records[:2]]
        for i in range(len(records)):
            item = pending.pop(0).result()
            if i+2 < len(records):
                pending.append(pool.submit(read, root, records[i+2]))
            rows.append(prepare_one(dest, item, device))
            if i%10 == 0 or i+1 == len(records):
                print("Projected", cooling, shard, i+1, len(records), "seconds",
                      round(time.monotonic()-start,1), flush=True)
    (dest/f"rows-{shard}.json").write_text(json.dumps(rows))


def combine(root, dest, cooling, count):
    chunks = [json.loads((dest/f"rows-{k}.json").read_text()) for k in range(count)]
    rows = sorted(sum(chunks, []), key=lambda r:(r["material"],r["T"],r["parent"]))
    expected = campaign(root, cooling)
    if (split_parents(rows) != rows or [(r["parent"],r["split"]) for r in expected] !=
            [(r["parent"],r["split"]) for r in rows]):
        raise ValueError("Non-reproducible parent split")
    if len(rows) != {20:336, 2:392}[cooling]:
        raise ValueError("Incomplete campaign")
    (dest/"manifest.json").write_text(json.dumps(dict(rows=rows, **CLOCK), indent=2))
    print("Validated",len(rows),"parents",sum(r["split"]=="test" for r in rows),"test",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("cooling", type=int, choices=[20,2])
    cli.add_argument("--shard", type=int)
    cli.add_argument("--count", type=int, default=2)
    args = cli.parse_args()
    if args.shard is None:
        combine(args.root,args.dest,args.cooling,args.count)
    else:
        build(args.root,args.dest,args.cooling,args.shard,args.count,"cuda")
