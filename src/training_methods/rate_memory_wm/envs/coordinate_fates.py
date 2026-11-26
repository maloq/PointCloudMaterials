"""Independent learned-coordinate continuations from first-passage spontaneous nuclei."""

import argparse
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
def run(cfg, shard):
    native = resolve_path(cfg["reference_root"]) / shard
    old = load_config(native / "recipe.json")
    c = LJ3DSwarmConfig(**old["generator"])
    box = float(old["box"])
    model = load_config(cfg["model_config"], resolve_tokens=True)
    kernel = load_force(model)
    args = segment(c, box, old["plan"]["production_temperature"])
    location = resolve_path(cfg["simulation_output"]) / shard
    n = cfg["n_macros"] + 1
    for band_id, band in enumerate(cfg["bands"]):
        src = native / "anchors" / f"{band}.npz"
        with np.load(src) as z:
            start = [
                z[k].copy() for k in ("positions", "velocities", "smoothed_positions")
            ]
            ids = z["atom_id"].copy()
            cells = z["source_cell"].copy()
            frame = z["frame"].copy()
            initial = z["initial_member"].copy()
            initial_core = (z["w_core"] * initial).sum(1)
        target = location / band
        target.mkdir(parents=True, exist_ok=True)
        record = dict(
            source=str(src),
            sha256=sha(src),
            n=len(cells),
            cells=cells.tolist(),
            frame=frame.tolist(),
            initial_mass=initial_core.tolist(),
            model_sha256=load_config(
                resolve_path(model["output"]) / "technical/fit.json"
            )["table_sha256"],
        )
        save_json(target / "anchors.json", record)
        if not len(cells):
            continue
        for draw in range(cfg["draws"]):
            dest = target / f"draw-{draw:02d}"
            dest.mkdir(exist_ok=True)
            receipt = dest / "complete.json"
            if receipt.exists():
                if sha(dest / "history.h5") != load_config(receipt)["history_sha256"]:
                    raise ValueError(f"Changed prior history {dest}")
                continue
            p, v, bar = [torch.from_numpy(a).cuda() for a in start]
            seed = (
                cfg["thermostat_seed"]
                + 100 * cfg["shards"].index(shard)
                + band_id * 10
                + draw
            )
            torch.manual_seed(seed)
            save_json(
                dest / "recipe.json",
                dict(
                    shard=shard,
                    band=band,
                    draw=draw,
                    seed=seed,
                    source=record,
                    job=os.environ.get("SLURM_JOB_ID"),
                    source_sha256=sha(__file__),
                ),
            )
            path = dest / "history.h5"
            tmp = dest / "history.partial.h5"
            qerr = 0.0
            with h5py.File(tmp, "w") as f:
                f["step"] = np.arange(n) * c.steps_per_macro
                f["atom_id"] = ids
                f["source_cell"] = cells
                f["box_length"] = np.float32(box)
                f.attrs.update(dt_md=c.dt_md, saved_frames=0)
                for key, dtype, tail in [
                    ("positions", "f2", (c.n_atoms, 3)),
                    ("smoothed_positions", "f2", (c.n_atoms, 3)),
                    ("component_id", "i4", (c.n_atoms,)),
                    ("largest_member", "?", (c.n_atoms,)),
                    ("w_core", "f4", (c.n_atoms,)),
                    ("w_pre", "f4", (c.n_atoms,)),
                    ("q6_bar", "f4", (c.n_atoms,)),
                    ("n_core_pre", "f4", (2,)),
                ]:
                    f.create_dataset(
                        key, (n, len(p), *tail), dtype=dtype, chunks=(1, 1, *tail)
                    )
                for t in range(n):
                    if t:
                        p, v, _, bar, _, _ = _integrate_verlet_segment(
                            p, v, **args, force_fn=kernel
                        )
                    op = compute_steinhardt_lechner_dellago(bar, box)
                    m, mask, labels = largest_cluster_membership(
                        op["w_core"], op["w_pre"], op["nbr_idx"], op["dist"]
                    )
                    if not all(torch.isfinite(x).all() for x in (p, v, m)):
                        raise ValueError(f"Nonfinite {dest}/{t}")
                    if t == 0:
                        np.testing.assert_array_equal(mask.cpu().numpy(), initial)
                    for key, arr in (("positions", p), ("smoothed_positions", bar)):
                        full = arr.cpu().numpy()
                        half = full.astype("f2")
                        qerr = max(qerr, float(abs(full - half).max()))
                        f[key][t] = half
                    for key, arr in [
                        ("component_id", labels),
                        ("largest_member", mask),
                        ("n_core_pre", m),
                        *((k, op[k]) for k in ("w_core", "w_pre", "q6_bar")),
                    ]:
                        f[key][t] = arr.cpu().numpy()
                    f.attrs.modify("saved_frames", t + 1)
                f.attrs["max_quantization_error_sigma"] = qerr
            tmp.replace(path)
            np.savez(
                dest / "final_state.npz",
                positions=p.cpu().numpy(),
                velocities=v.cpu().numpy(),
                step=(n - 1) * c.steps_per_macro,
                cuda_rng=torch.cuda.get_rng_state().cpu().numpy(),
            )
            save_json(
                receipt,
                dict(
                    frames=n,
                    history_sha256=sha(path),
                    final_sha256=sha(dest / "final_state.npz"),
                    max_quantization_error_sigma=qerr,
                ),
            )
            print("Completed draw", shard, band, draw, flush=True)
    save_json(
        location / "complete.json",
        dict(shard=shard, source_sha256=sha(__file__), bands=cfg["bands"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", default="configs/analysis/lj_coordinate_dissolution_20261126.yaml"
    )
    p.add_argument("--shard", required=True)
    a = p.parse_args()
    run(load_config(a.config, resolve_tokens=True), a.shard)
