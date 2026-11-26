"""Propagate the force-matched interaction from full-precision unseen parent restarts."""

from dataclasses import asdict
import os

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..lj_force_match import load_force
from ..lj_pair_surrogate import segment
from ..melt_transition import sha
from .lj3d import LJ3DSwarmConfig, _integrate_verlet_segment
from .order_params import compute_steinhardt_lechner_dellago, largest_cluster_membership


@torch.no_grad()
def rollout(cfg, shard, draw):
    parent = resolve_path(cfg["reference_root"]) / shard
    restart = parent / "launch_state.npz"
    origin = load_config(parent / "recipe.json")
    c = LJ3DSwarmConfig(**origin["generator"])
    box = float(origin["box"])
    with np.load(restart) as z:
        p, v, bar = [
            torch.from_numpy(z[k]).cuda()
            for k in ["positions", "velocities", "smoothed_positions"]
        ]
        ids = z["atom_id"]
        np.testing.assert_array_equal(ids, np.arange(c.n_atoms))
        if int(z["step"]) != 0:
            raise ValueError("Reference restart must be at step zero")
    out = resolve_path(cfg["simulation_output"]) / shard / f"draw-{draw:02d}"
    out.mkdir(parents=True, exist_ok=True)
    receipt = load_config(resolve_path(cfg["output"]) / "technical/fit.json")
    seed = cfg["thermostat_seed"] + 4 * cfg["test_shards"].index(shard) + draw
    save_json(
        out / "recipe.json",
        dict(
            shard=shard,
            draw=draw,
            seed=seed,
            source_restart=str(restart),
            restart_sha256=sha(restart),
            table_sha256=receipt["table_sha256"],
            generator=asdict(c),
            production_temperature=cfg["production_temperature"],
            gpu=torch.cuda.get_device_name(),
            job=os.getenv("SLURM_JOB_ID"),
            source_sha256=sha(__file__),
        ),
    )
    torch.manual_seed(seed)
    kernel = load_force(cfg)
    args = segment(c, box, cfg["production_temperature"])
    nframe = cfg["n_macros"] + 1
    tmp = out / "history.partial.h5"
    err = 0.0
    with h5py.File(tmp, "w") as f:
        f["step"] = np.arange(nframe, dtype="i8") * c.steps_per_macro
        f["atom_id"] = ids
        f["source_cell"] = np.arange(len(p))
        f["box_length"] = np.float32(box)
        f.attrs.update(dt_md=c.dt_md, saved_frames=0)
        for key, width, dtype in (
            ("positions", (c.n_atoms, 3), "f2"),
            ("smoothed_positions", (c.n_atoms, 3), "f2"),
            ("component_id", (c.n_atoms,), "i4"),
            ("largest_member", (c.n_atoms,), "?"),
            ("n_core_pre", (2,), "f4"),
            ("w_core", (c.n_atoms,), "f4"),
            ("w_pre", (c.n_atoms,), "f4"),
            ("q6_bar", (c.n_atoms,), "f4"),
            ("q4_bar", (c.n_atoms,), "f4"),
        ):
            f.create_dataset(
                key, (nframe, len(p), *width), dtype=dtype, chunks=(1, 1, *width)
            )
        for t in range(nframe):
            if t:
                p, v, _, bar, _, _ = _integrate_verlet_segment(
                    p, v, **args, force_fn=kernel
                )
            op = compute_steinhardt_lechner_dellago(bar, box)
            mass, mask, labels = largest_cluster_membership(
                op["w_core"], op["w_pre"], op["nbr_idx"], op["dist"]
            )
            if not all(torch.isfinite(x).all() for x in (p, v, mass)):
                raise ValueError(f"Nonfinite simulation in {shard}/{draw} frame {t}")
            for key, x in (("positions", p), ("smoothed_positions", bar)):
                arr = x.cpu().numpy()
                quant = arr.astype("f2")
                err = max(err, float(np.max(abs(quant - arr))))
                f[key][t] = quant
            for key, x in (
                ("component_id", labels),
                ("largest_member", mask),
                ("n_core_pre", mass),
                *((k, op[k]) for k in ("w_core", "w_pre", "q6_bar", "q4_bar")),
            ):
                f[key][t] = x.cpu().numpy()
            f.attrs.modify("saved_frames", t + 1)
            if t % 50 == 0:
                f.flush()
                print("Saved", t + 1, "of", nframe, shard, draw, flush=True)
        f.attrs["max_quantization_error_sigma"] = err
    path = out / "history.h5"
    tmp.replace(path)
    np.savez(
        out / "final_state.npz",
        positions=p.cpu().numpy(),
        velocities=v.cpu().numpy(),
        cuda_rng=torch.cuda.get_rng_state().cpu().numpy(),
        step=(nframe - 1) * c.steps_per_macro,
    )
    save_json(
        out / "complete.json",
        dict(
            frames=nframe,
            history_sha256=sha(path),
            final_state_sha256=sha(out / "final_state.npz"),
            max_quantization_error_sigma=err,
        ),
    )
