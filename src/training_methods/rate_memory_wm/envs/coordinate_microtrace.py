"""Measure two successive NVE Verlet steps in float64 and export only positions."""

import h5py
import numpy as np
import torch
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..melt_transition import sha
from .lj3d import _integrate_verlet_segment


@torch.no_grad()
def measure(cfg):
    source = resolve_path(cfg["training_root"])
    out = resolve_path(cfg["microtrajectory_root"])
    out.mkdir(parents=True, exist_ok=True)
    manifest = source / "manifest.json"
    if sha(manifest) != cfg["training_manifest_sha256"]:
        raise ValueError("Changed training source")
    histories = {
        r["shard"]: r for r in load_config(manifest)["shards"] if r["role"] == "train"
    }
    rng = torch.Generator(device="cuda").manual_seed(cfg["microvelocity_seed"])
    records = []
    for shard in cfg["train_shards"]:
        path = source / shard / "history.h5"
        if sha(path) != histories[shard]["sha256"]:
            raise ValueError(f"Changed training history {path}")
        recipe = load_config(source / shard / "recipe.json")["generator"]
        box = float(load_config(source / shard / "recipe.json")["box"])
        step = recipe["dt_md"]
        destination = out / (shard + ".npz")
        frames = []
        with h5py.File(path) as f:
            ids = f["atom_id"][:]
            for t in cfg["train_frames"]:
                p = torch.from_numpy(f["positions"][t]).cuda().double()
                v = (
                    torch.randn(p.shape, generator=rng, device=p.device, dtype=p.dtype)
                    * cfg["production_temperature"] ** 0.5
                )
                trace = [p.cpu().numpy()]
                for _ in range(2):
                    p, v, _, _, _, _ = _integrate_verlet_segment(
                        p,
                        v,
                        box_len=box,
                        steps=1,
                        dt=step,
                        t_star=0.0,
                        gamma=0.0,
                        r_cut=recipe["r_cut"],
                        verlet_k=recipe["verlet_skin_k"],
                        rebuild_every=recipe["verlet_rebuild_every"],
                    )
                    trace.append(p.cpu().numpy())
                frames.append(np.stack(trace))
        np.savez_compressed(
            destination,
            positions=np.stack(frames),
            atom_id=ids,
            box=box,
            dt=step,
            source_frame=cfg["train_frames"],
        )
        records.append(
            dict(
                shard=shard,
                source_sha256=histories[shard]["sha256"],
                path=destination.name,
                sha256=sha(destination),
            )
        )
        print("Saved raw three-position observations", shard, flush=True)
    save_json(
        out / "manifest.json",
        dict(
            training_sha256=cfg["training_manifest_sha256"],
            generator_sha256=sha(__file__),
            records=records,
            schema="positions[4 selected points,3 consecutive native times,8 parents,2048 atoms,3 Cartesian]; float64 wrapped positions only; no energies or forces",
        ),
    )
