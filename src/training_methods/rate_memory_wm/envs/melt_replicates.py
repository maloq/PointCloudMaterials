"""Draw independent native Langevin trajectories from verified LJ melt restart states."""

import argparse
import hashlib
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .lj3d import LJ3DSwarmConfig, _integrate_verlet_segment
from .order_params import compute_steinhardt_lechner_dellago, largest_cluster_membership
from .unseeded import persistent_start


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def simulate(root, tag, draw):
    plan = load_config(root / "plan.json")
    source = root / tag
    r = load_config(source / "recipe.json")
    c = LJ3DSwarmConfig(**r["generator"])
    replay = load_config(source / "launch-replay.json")
    native = load_config(source / "complete.json")
    rep = plan["replicates"]
    if plan["shards"][tag]["role"] != rep["split"] or draw not in rep["draw_ids"]:
        raise ValueError(f"Undeclared native replicate {tag}/{draw}")
    restart = source / "launch_state.npz"
    if digest(restart) != replay["sha256"] or not replay["final_state_bitwise"]:
        raise ValueError(f"Unverified launch state for {tag}")
    with np.load(restart) as init:
        p, v, bar = [torch.from_numpy(init[name]).cuda() for name in ("positions","velocities","smoothed_positions")]
        ids = init["atom_id"]
        np.testing.assert_array_equal(ids, np.arange(c.n_atoms))
        assert int(init["step"]) == 0
    ix = int(tag.rsplit("-", 1)[-1])
    seed = rep["seed_base"] + 10 * ix + draw
    torch.manual_seed(seed)
    out = root / "replicates" / tag / f"draw-{draw:02d}"
    out.mkdir(parents=True, exist_ok=True)
    n = plan["common"]["max_macros"] + 1
    if native["frames"] != n:
        raise ValueError(f"Incomplete primary history {tag}")
    save_json(out / "recipe.json", dict(
        collection=plan["collection"], role="test", parent_shard=tag, draw=draw, seed=seed,
        source_restart=f"{tag}/launch_state.npz", source_restart_sha256=replay["sha256"],
        source_native_history_sha256=native["history_sha256"], generator=r["generator"],
        production_temperature=plan["common"]["production_temperature"], box=r["box"],
        native_path_seed_rule=rep["seed_rule"], native_steps=(n-1)*c.steps_per_macro,
        inputs="exact shared float32 positions, velocities, smoothed positions; independent thermostat",
        atom_ids="fixed across all frames and replicates", gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, job=os.environ.get("SLURM_JOB_ID"), source_sha256=digest(Path(__file__))))
    tmp = out / "history.partial.h5"
    numerical_error = 0.0
    first = None
    kw = dict(box_len=r["box"], steps=c.steps_per_macro, dt=c.dt_md,
              t_star=plan["common"]["production_temperature"], gamma=c.gamma_langevin,
              r_cut=c.r_cut, verlet_k=c.verlet_skin_k, rebuild_every=c.verlet_rebuild_every,
              vib_window=c.vib_window_steps)
    with h5py.File(source / "history.h5") as template, h5py.File(tmp, "x") as f:
        for key, ref in template.items():
            f.create_dataset(key, shape=ref.shape, dtype=ref.dtype, chunks=ref.chunks)
        f["atom_id"][:] = ids
        f["box_length"][()] = r["box"]
        f["step"][:] = np.arange(n, dtype=np.int64) * c.steps_per_macro
        f.attrs.update(saved_frames=0, dt_md=c.dt_md)
        for t in range(n):
            if t:
                p, v, _, bar, _, _ = _integrate_verlet_segment(p, v, **kw)
            op = compute_steinhardt_lechner_dellago(bar, r["box"])
            m, mask, labels = largest_cluster_membership(op["w_core"],op["w_pre"],op["nbr_idx"],op["dist"])
            if not all(torch.isfinite(x).all() for x in (p, v, m)):
                raise FloatingPointError(f"Nonfinite native state {tag}/{draw}/{t}")
            for key, tensor in (("positions",p),("smoothed_positions",bar)):
                arr = tensor.cpu().numpy()
                stored = arr.astype(np.float16)
                numerical_error = max(numerical_error, float(np.abs(arr-stored.astype(np.float32)).max()))
                f[key][t] = stored
                if t == 0:
                    np.testing.assert_array_equal(stored, template[key][0])
            for key,tensor in (("n_core_pre",m),("largest_member",mask),("component_id",labels),
                               *((k, op[k]) for k in ("q4_bar","q6_bar","w_core","w_pre"))):
                f[key][t] = tensor.cpu().numpy()
            if t == 0:
                np.testing.assert_array_equal(f["largest_member"][0],template["largest_member"][0])
            if first is None:
                cell = persistent_start(f["n_core_pre"], f["largest_member"], t, plan["common"],
                                        c.cryst_absorb_threshold)
                if cell is not None:
                    first = dict(cell=cell, first=t-plan["common"]["persistence_frames"]+1, confirmed=t)
            f.attrs.modify("saved_frames", t+1)
            if t % 25 == 0 or t+1 == n:
                f.flush()
                print(f"{tag} {draw}: saved {t+1}/{n} frames", flush=True)
        f.attrs["max_quantization_error_sigma"] = numerical_error
    tmp.replace(out / "history.h5")
    np.savez(out / "final_state.npz", positions=p.cpu().numpy(), velocities=v.cpu().numpy(),
             cuda_rng=torch.cuda.get_rng_state().cpu().numpy(), step=(n-1)*c.steps_per_macro)
    save_json(out / "complete.json", dict(event=first, last_macro=n-1, frames=n,
                                         history_sha256=digest(out / "history.h5"),
                                         max_quantization_error_sigma=numerical_error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/simulation/lj3d_spatial_dynamics_20261126.yaml")
    parser.add_argument("--shard",required=True)
    parser.add_argument("--draw",required=True,type=int)
    a = parser.parse_args()
    cfg = load_config(a.config, resolve_tokens=True)
    simulate(resolve_path(cfg["output"]),a.shard,a.draw)
