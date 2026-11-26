"""Simulate a user-supplied periodic melt with a trained radial interaction."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from src.runtime.config import load_config
from src.runtime.paths import resolve_path
from ..lj_force_match import load_force
from ..lj_pair_surrogate import segment
from ..melt_transition import sha
from .lj3d import LJ3DSwarmConfig, _integrate_verlet_segment
from .order_params import compute_steinhardt_lechner_dellago, largest_cluster_membership


@torch.no_grad()
def simulate(restart, box, model, frames, seed, destination, *, temperature=None):
    """Write frame zero and `frames` generated observations, with an independent thermostat stream."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(model, resolve_tokens=True)
    protocol = load_config("configs/simulation/lj3d_spatial_dynamics_20261126.yaml")[
        "common"
    ]
    reference = load_config(protocol["parent_config"])
    physics = LJ3DSwarmConfig(
        **{k: v for k, v in reference["data"]["generator"].items() if k != "kind"}
    )
    if frames < 1 or not np.isfinite(box) or box <= 2 * physics.r_cut:
        raise ValueError(
            "Use at least one future frame and a cubic box longer than twice the fitted cutoff"
        )
    bath = protocol["production_temperature"] if temperature is None else temperature
    if not np.isfinite(bath) or bath < 0:
        raise ValueError("Supply a finite nonnegative reduced bath temperature")
    args = segment(physics, box, bath)
    tech = resolve_path(cfg["output"]) / "technical"
    kernel = load_force(cfg)
    with np.load(restart) as data:
        p, v = (
            torch.as_tensor(data[k], device="cuda") for k in ("positions", "velocities")
        )
        if p.shape != v.shape or p.ndim not in (2, 3) or p.shape[-1] != 3:
            raise ValueError(
                "Expected matching positions and velocities of shape (N,3) or (B,N,3)"
            )
        if any(x.dtype != torch.float32 or not x.isfinite().all() for x in (p, v)):
            raise ValueError("Supply finite float32 phase-space state in LJ units")
        input_shape = tuple(p.shape)
        p, v = (x.reshape(-1, *x.shape[-2:]) for x in (p, v))
        bar = None
        if "smoothed_positions" in data:
            if data["smoothed_positions"].shape != input_shape:
                raise ValueError(
                    "Smoothed and instantaneous positions must use identical atom and batch axes"
                )
            bar = torch.as_tensor(
                data["smoothed_positions"], device="cuda", dtype=p.dtype
            ).reshape_as(p)
            if not bar.isfinite().all():
                raise ValueError("Nonfinite initial smoothed positions")
        ids = data["atom_id"] if "atom_id" in data else np.arange(p.shape[1])
        if ids.shape != (p.shape[1],) or len(np.unique(ids)) != len(ids):
            raise ValueError("Atom IDs must be distinct and match the position rows")
    torch.manual_seed(seed)
    batch, atoms = p.shape[:2]
    with TemporaryDirectory(dir=destination.parent) as temporary:
        path = Path(temporary) / "trajectory.h5"
        with h5py.File(path, "w") as f:
            f.attrs.update(
                temperature=args["t_star"],
                dt_md=args["dt"],
                box_length=box,
                thermostat_seed=seed,
                interaction_sha256=load_config(tech / "fit.json")["table_sha256"],
                restart_sha256=sha(restart),
                gpu=torch.cuda.get_device_name(),
            )
            f["step"] = np.arange(frames + 1) * args["steps"]
            f["atom_id"] = ids
            xyz = f.create_dataset(
                "positions",
                (frames + 1, batch, atoms, 3),
                dtype="f2",
                chunks=(1, 1, atoms, 3),
            )
            mass = f.create_dataset(
                "n_core_pre", (frames + 1, batch, 2), dtype="f4", fillvalue=np.nan
            )
            label = f.create_dataset(
                "component_id", (frames + 1, batch, atoms), dtype="i4", fillvalue=-1
            )
            err = 0.0
            for t in range(frames + 1):
                if t:
                    p, v, _, bar, _, _ = _integrate_verlet_segment(
                        p, v, **args, force_fn=kernel
                    )
                pos = p.cpu().numpy()
                packed = pos.astype("f2")
                if not np.isfinite(packed).all() or not v.isfinite().all():
                    raise ValueError(f"Nonfinite state at frame {t}")
                err = max(err, float(np.max(abs(packed - pos))))
                xyz[t] = packed
                if bar is not None:
                    op = compute_steinhardt_lechner_dellago(bar, box)
                    sizes, _, components = largest_cluster_membership(
                        op["w_core"], op["w_pre"], op["nbr_idx"], op["dist"]
                    )
                    mass[t], label[t] = sizes.cpu().numpy(), components.cpu().numpy()
            f.attrs["maximum_position_quantization_error_sigma"] = err
            for key, x in (
                ("positions", p),
                ("velocities", v),
                ("smoothed_positions", bar),
            ):
                f["final_state/" + key] = x.cpu().numpy()
        os.link(path, destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", required=True, type=Path)
    parser.add_argument(
        "--box", required=True, type=float, help="Cubic periodic box length in sigma"
    )
    parser.add_argument(
        "--model",
        default="configs/training/lj3d_total_force_match_20261126.yaml",
        help="Frozen training config identifying its fitted interaction",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=299,
        help="Number of future frames at native cadence 0.4",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--temperature",
        type=float,
        help="Reduced Langevin bath temperature (default from the simulation protocol)",
    )
    parser.add_argument("--output", required=True, type=Path)
    a = parser.parse_args()
    print(
        simulate(
            a.restart,
            a.box,
            a.model,
            a.frames,
            a.seed,
            a.output,
            temperature=a.temperature,
        )
    )
