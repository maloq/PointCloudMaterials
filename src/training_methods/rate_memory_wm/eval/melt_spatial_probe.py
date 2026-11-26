"""Evaluate a frozen local readout on independently encoded, true MD frames."""

import argparse

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from ..melt_spatial_cache import TECH
from ..melt_spatial_readout import load_readout
from .melt_voxel_component import connected_fields
from .melt_component_fields import first_passage, grid_overlap


def spatial_first(fields):
    counts = fields[:, :, 2].reshape(*fields.shape[:2], 512).transpose(1, 0, 2)
    mass = fields[:, :, 0].sum((2, 3, 4), dtype=np.float64).T
    return first_passage(mass, grid_overlap(counts))


def spatial_r(a, b):
    dx = a - a.mean(-1, keepdims=True)
    dy = b - b.mean(-1, keepdims=True)
    scale = np.sqrt((dx**2).sum(-1) * (dy**2).sum(-1))
    return np.divide(
        (dx * dy).sum(-1), scale, out=np.full_like(scale, np.nan), where=scale > 0
    )


def peak_cube(maps):
    cube = maps
    for axis in (-1, -2, -3):
        cube = np.roll(cube, 1, axis) + cube + np.roll(cube, -1, axis)
    flat = cube.reshape(-1, 512)
    idx = flat.argmax(-1)
    return flat, idx


@torch.no_grad()
def evaluate(shard):
    for arm in ("macro64", "macro256"):
        if not (TECH.parent / "analyses" / arm / "technical/final.pt").is_file():
            raise FileNotFoundError(
                f"Both latent fits must be frozen before evaluating held-out outcomes: missing {arm}"
            )
    head = load_readout()
    fit = load_config(TECH / "readout/fit.json")
    evaluate_readout(shard, head, fit, TECH / "readout/heldout")


@torch.no_grad()
def evaluate_readout(shard, head, fit, output):
    with h5py.File(TECH / "encoded" / f"{shard}.h5") as f:
        if f.attrs["source_sha256"] in {s["sha256"] for s in fit["train_sources"]}:
            raise ValueError(f"Training source encountered in held-out probe {shard}")
        if f.attrs["encoder_sha256"] != fit["encoder_sha256"]:
            raise ValueError(f"Frozen encoder mismatch {shard}")
        true = f["target"][:].astype(np.float32)
        native = f["md_mass"][:, :, 0]
        first = f["atom_first"][:]
        times = f["time"][:]
        shape = true.shape
        pred = np.zeros_like(true)
        for cell in range(len(true)):
            z = torch.from_numpy(f["z"][cell]).cuda()
            pred[cell] = torch.cat([head(u).cpu() for u in z.split(128)]).numpy()
        source = f.attrs["source_sha256"]
    raw_first = spatial_first(pred)
    connected = connected_fields(pred.reshape(-1, 3, 8, 8, 8)).reshape(shape)
    coarse = connected_fields(true.reshape(-1, 3, 8, 8, 8)).reshape(shape)
    p_first = spatial_first(connected)
    y_first = spatial_first(coarse)
    predmass = pred[:, :, 0].sum((2, 3, 4))
    mass = connected[:, :, 0].sum((2, 3, 4))
    rows = []
    for cell, t in enumerate(first):
        a = true[cell].reshape(-1, 3, 512)
        b = pred[cell].reshape(-1, 3, 512)
        row = dict(
            shard=shard,
            cell=cell,
            native_first=int(t),
            coarse_md_first=int(y_first[cell]),
            raw_decoded_first=int(raw_first[cell]),
            decoded_first=int(p_first[cell]),
            raw_mass_mae=float(np.abs(predmass[cell] - native[cell]).mean()),
            raw_mass_r=float(np.corrcoef(predmass[cell], native[cell])[0, 1]),
            connected_mass_mae=float(np.abs(mass[cell] - native[cell]).mean()),
            connected_mass_r=float(np.corrcoef(mass[cell], native[cell])[0, 1]),
            spatial_r=np.nanmean(spatial_r(a, b), axis=0).tolist(),
        )
        if t >= 0:
            md = true[cell, t : t + 6, 0]
            estimate = connected[cell, t : t + 6, 0]
            fy = md.reshape(6, 512)
            fp = estimate.reshape(6, 512)
            my, iy = peak_cube(md)
            _, ix = peak_cube(estimate)
            center1 = np.array(np.unravel_index(iy, (8, 8, 8))).T
            center2 = np.array(np.unravel_index(ix, (8, 8, 8))).T
            delta = (center1 - center2 + 4) % 8 - 4
            raster = (fp.sum(-1) > 0).all()
            row["at_native_birth"] = dict(
                core_r=float(np.nanmean(spatial_r(fy, fp))) if raster else None,
                half_box_r=float(
                    np.nanmean(spatial_r(fy, np.roll(estimate, 4, 1).reshape(6, 512)))
                )
                if raster
                else None,
                densest_cube_center_distance_voxels=float(
                    np.linalg.norm(delta, axis=1).mean()
                )
                if raster
                else None,
                native_core_in_predicted_cube_relative_to_optimum=float(
                    (my[np.arange(6), ix] / my[np.arange(6), iy]).mean()
                )
                if raster
                else None,
                md_support=float(((fy.sum(-1) ** 2) / (fy**2).sum(-1)).mean()),
                decoded_support=float(((fp.sum(-1) ** 2) / (fp**2).sum(-1)).mean())
                if raster
                else None,
            )
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    save_json(
        output / f"{shard}.json",
        dict(rows=rows, source_sha256=source, head_sha256=fit["sha256"]),
    )
    np.savez_compressed(
        output / f"{shard}.npz",
        time=times,
        md_first=first,
        coarse_first=y_first,
        decoded_first=p_first,
        md_mass=native,
        raw_decoded_mass=predmass,
        decoded_mass=mass,
        decoded_fields=connected.astype(np.float16),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", required=True)
    evaluate(p.parse_args().shard)
