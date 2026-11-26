"""Cache the instantaneous frozen LJ posterior and independently measured MD fields."""

import argparse

import h5py
import numpy as np
import torch

from src.runtime.config import load_config
from src.runtime.paths import resolve_path, storage_path
from .eval.melt_component_fields import deposit, first_passage, grid_overlap
from .melt_latent_only import posterior
from .melt_transition import invariants, load_parent, observe, sha
from .models.grid_encoder import make_periodic_grid_centers


TECH = resolve_path("output/rate_memory_wm/lj-spatial-dynamics-20261126/technical")
TRAIN = [f"train-{i:02}" for i in range(4)] + [f"extra-{i:02}" for i in range(8)]


def source(shard):
    directory = storage_path("simulation_runs")
    if shard == "historical":
        return directory / "lj3d-unseeded-cold-20261126/history.h5"
    role, i = shard.split("-")
    release, native = {
        "train": ("lj3d-melt-birth-fixed-20261126", "train"),
        "test": ("lj3d-melt-birth-fixed-20261126", "test"),
        "confirm": ("lj3d-melt-birth-confirm-20261126", "confirm"),
        "extra": ("lj3d-spatial-dynamics-20261126", "train"),
        "holdout": ("lj3d-spatial-dynamics-20261126", "test"),
        "pool": ("lj3d-spatial-extension-20261126", "train"),
        "prospect": ("lj3d-spatial-extension-20261126", "test"),
    }[role]
    return directory / release / f"{native}-{i}" / "history.h5"


def write_targets(f, d):
    n = int(f.attrs["saved_frames"])
    nparents = f["smoothed_positions"].shape[1]
    box = float(f["box_length"][()])
    d.create_dataset(
        "target", (nparents, n, 3, 8, 8, 8), dtype="f2", chunks=(1, 8, 3, 8, 8, 8)
    )
    for i in range(n):
        x, y, zz = (
            np.floor(f["smoothed_positions"][i].astype(np.float32) * (8 / box)).astype(
                np.int64
            )
            % 8
        ).transpose(2, 0, 1)
        weight = np.stack((f["w_core"][i], f["w_pre"][i]), -1)
        fields = deposit((x * 8 + y) * 8 + zz, weight, f["largest_member"][i])
        d["target"][:, i] = np.moveaxis(fields, -1, 1).astype(np.float16)
    mass = f["n_core_pre"][:n]
    d["md_mass"] = np.moveaxis(mass, 1, 0)
    member = f["largest_member"][:n]
    ov = grid_overlap(member)
    d["atom_first"] = first_passage(mass[..., 0], ov)
    d["atom_overlap"] = ov.T


@torch.no_grad()
def encode(shard):
    path = source(shard)
    receipt = load_config(path.parent / "complete.json")
    fingerprint = receipt["history_sha256"]
    if sha(path) != fingerprint:
        raise ValueError(f"Changed source {path}")
    cfg = load_config(
        "configs/training/rmwm_lj3d_frozen_transition.yaml", resolve_tokens=True
    )
    model = load_parent(cfg)
    target = TECH / "encoded" / f"{shard}.h5"
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".partial.h5")
    with h5py.File(path) as f, h5py.File(pending, "w") as d:
        n = int(f.attrs["saved_frames"])
        nparents = f["positions"].shape[1]
        time = f["step"][:n] * f.attrs["dt_md"]
        np.testing.assert_allclose(time, np.arange(n) * 0.4, atol=1e-5)
        d["time"] = time
        d.attrs.update(
            source=str(path),
            source_sha256=fingerprint,
            encoder_sha256=cfg["parent_sha256"],
        )
        d.create_dataset(
            "z", (nparents, n, 16, 8, 8, 8), dtype="f2", chunks=(1, 8, 16, 8, 8, 8)
        )
        box = float(f["box_length"][()])
        cent = make_periodic_grid_centers(8, box, "cpu", torch.float32).numpy()
        gx, gy, gz = np.floor(cent * (8 / box)).astype(int).T
        np.testing.assert_array_equal((gx * 8 + gy) * 8 + gz, np.arange(512))
        # Encode independent instantaneous positions. Structural labels are computed by the native MD producer on smoothed coordinates.
        for i in range(n):
            xyz = torch.as_tensor(f["positions"][i], device="cuda").float()
            codes = posterior(model, xyz, box)
            if i == 0:
                independent, _ = observe(model, xyz[:1], box)
                torch.testing.assert_close(
                    codes[:1], independent, rtol=3e-4, atol=1.2e-4
                )
            z = invariants(codes).transpose(-2, -1).reshape(nparents, 16, 8, 8, 8)
            d["z"][:, i] = z.cpu().numpy().astype(np.float16)
            if i % 50 == 0:
                print(shard, i, n, flush=True)
        write_targets(f, d)
    pending.replace(target)
    if shard.startswith(("holdout-", "prospect-")):
        ref = TECH / "reference" / f"{shard}-draw-0.h5"
        ref.parent.mkdir(parents=True, exist_ok=True)
        link = ref.with_suffix(".partial.h5")
        link.unlink(missing_ok=True)
        link.hardlink_to(target)
        link.replace(ref)


def reference(shard, draw):
    primary = source(shard)
    native = primary.parent.name
    path = primary.parents[1] / "replicates" / native / f"draw-{draw:02}" / "history.h5"
    fingerprint = load_config(path.parent / "complete.json")["history_sha256"]
    if sha(path) != fingerprint:
        raise ValueError(f"Changed source {path}")
    target = TECH / "reference" / f"{shard}-draw-{draw}.h5"
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".partial.h5")
    with h5py.File(path) as f, h5py.File(pending, "w") as dst:
        n = int(f.attrs["saved_frames"])
        time = f["step"][:n] * f.attrs["dt_md"]
        np.testing.assert_allclose(time, np.arange(n) * 0.4, atol=1e-5)
        dst["time"] = time
        dst.attrs.update(source=str(path), source_sha256=fingerprint, draw=draw)
        write_targets(f, dst)
    pending.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", required=True)
    p.add_argument("--reference-draw", type=int, choices=(1, 2, 3))
    args = p.parse_args()
    if args.reference_draw is None:
        encode(args.shard)
    else:
        reference(args.shard, args.reference_draw)
