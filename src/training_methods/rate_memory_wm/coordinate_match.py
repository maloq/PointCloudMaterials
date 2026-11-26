"""Fit a radial interaction solely to three consecutive periodic coordinate observations."""

import numpy as np
import torch
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from .central_radial import design, displacements, potential_energy
from .envs.lj3d import build_verlet_list
from .melt_transition import sha


def fit(cfg):
    raw = resolve_path(cfg["microtrajectory_root"])
    tech = resolve_path(cfg["output"]) / "technical"
    rec = load_config(raw / "manifest.json")
    if rec["training_sha256"] != cfg["training_manifest_sha256"]:
        raise ValueError("Unexpected coordinate observations ancestry")
    nodes = cfg["nodes"]
    mat = torch.zeros((nodes, nodes), dtype=torch.float64, device="cuda")
    rhs = mat.new_zeros(nodes)
    components = 0
    excluded = 0
    cutoff = 2.5
    quantization_errors = []
    with make_tracker(cfg, output_dir=tech, run_id=cfg["run_id"]) as tracker:
        for entry in rec["records"]:
            path = raw / entry["path"]
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Changed coordinate observations {path}")
            with np.load(path) as data:
                dt = float(data["dt"])
                box = float(data["box"])

                def second(triple):
                    step = triple[1:] - triple[:-1]
                    step = step - box * torch.round(step / box)
                    return (step[1] - step[0]) / dt**2

                for xyz in data["positions"]:
                    triple = torch.from_numpy(xyz).cuda()
                    target = second(triple)
                    noisy = second(triple.half().double())
                    quantization_errors.append((target - noisy).square().mean().item())
                    central = triple[1]
                    ix = build_verlet_list(central, box, max_k=128)
                    for pos, index, tgt in zip(
                        central.split(1), ix.split(1), target.split(1)
                    ):
                        feats = design(displacements(pos, index, box), cutoff, nodes)
                        y = tgt.flatten()
                        mask = y.abs() < 150 - 1e-7
                        a = feats[mask]
                        mat.addmm_(a.T, a)
                        rhs.addmv_(a.T, y[mask])
                        components += int(mask.sum())
                        excluded += int((~mask).sum())
            print("Coordinate equations", entry["shard"], components, flush=True)
        eye = torch.eye(nodes, device=mat.device, dtype=mat.dtype)
        d2 = eye[:-2] - 2 * eye[1:-1] + eye[2:]
        coef = (
            torch.linalg.solve(
                mat + cfg["roughness_weight"] * d2.T @ d2 + cfg["ridge_weight"] * eye,
                rhs,
            )
            .cpu()
            .numpy()
        )
        if not np.isfinite(coef).all():
            raise ValueError("Non-finite coordinate fit")
        energy = potential_energy(coef, cutoff**2 / (nodes - 1))
        out = tech / "learned-interaction.npz"
        np.savez(
            out,
            coefficient=coef.astype("f4"),
            energy=energy.astype("f4"),
            cutoff=cutoff,
        )
        diag = dict(
            train_position_components=components,
            excluded_saturated=excluded,
            float16_second_increment_rmse_over_dt2=float(
                np.sqrt(np.mean(quantization_errors))
            ),
            train_microtrajectories=32 * len(cfg["train_frames"]),
        )
        tracker.log(
            {
                "fit/position_quantization_equivalent_acceleration_rmse": diag[
                    "float16_second_increment_rmse_over_dt2"
                ]
            },
            step=1,
        )
        tracker.summary(diag)
    save_json(
        tech / "fit.json",
        dict(
            **diag,
            table_sha256=sha(out),
            coordinate_manifest_sha256=sha(raw / "manifest.json"),
            source_sha256=sha(__file__),
            fitting_inputs="raw float64 coordinates, box, timestep; fixed cutoff and atom clipping only",
        ),
    )
    print("Fit complete", diag, flush=True)
