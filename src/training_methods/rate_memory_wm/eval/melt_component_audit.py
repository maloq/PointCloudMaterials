"""Check spatial specificity and atom-ID agreement of a coarse-grid birth criterion."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from src.runtime.config import load_config, save_json
from .melt_component_fields import grid_overlap


def pair_correlation(a, b):
    """Pearson correlation across spatial nodes for each pair of adjacent maps."""
    ac = a - a.mean(-1, keepdims=True)
    bc = b - b.mean(-1, keepdims=True)
    return (ac * bc).sum(-1) / np.sqrt((ac * ac).sum(-1) * (bc * bc).sum(-1))


def birth_geometry(fields, first, frames=6, cutoff=0.5):
    """Summarize positive paths, taking one window at the first onset per path.

    fields are time x path x 8 x 8 x 8 x (core mass, precursor mass, member count).
    The half-box control translates the successor independently on each adjacent comparison.
    """
    geometry = []
    for path in np.flatnonzero(first >= 0):
        window = fields[first[path] : first[path] + frames, path]
        core = window[..., 0]
        cube = core
        for axis in (1, 2, 3):
            cube = np.roll(cube, -1, axis) + cube + np.roll(cube, 1, axis)
        centered = core - core.mean((1, 2, 3), keepdims=True)
        adjacent = (
            sum(
                np.roll(centered, shift, axis)
                for axis in (1, 2, 3)
                for shift in (-1, 1)
            )
            / 6
        )
        moran = (centered * adjacent).sum((1, 2, 3)) / (centered**2).sum((1, 2, 3))
        members = window[..., 2].reshape(frames, -1)
        nxt = np.roll(window[1:], window.shape[1] // 2, axis=1)
        shifted_members = nxt[..., 2].reshape(frames - 1, -1)
        size = np.minimum(members[:-1].sum(-1), shifted_members.sum(-1))
        nonempty = size > 0
        shifted_overlap = np.divide(
            np.minimum(members[:-1], shifted_members).sum(-1),
            size,
            out=np.zeros(frames - 1),
            where=nonempty,
        )
        on = pair_correlation(
            core[:-1].reshape(frames - 1, -1), core[1:].reshape(frames - 1, -1)
        )
        off = pair_correlation(
            core[:-1].reshape(frames - 1, -1), nxt[..., 0].reshape(frames - 1, -1)
        )
        geometry.append(
            dict(
                path=int(path),
                first_frame=int(first[path]),
                core_r=float(on.mean()),
                shifted_core_r=float(off.mean()),
                effective_core_voxels=float(
                    (
                        core.sum(axis=(1, 2, 3)) ** 2 / (core**2).sum(axis=(1, 2, 3))
                    ).mean()
                ),
                peak_voxel_members=float(members.max(-1).mean()),
                peak_cube_fraction=float(
                    (cube.max((1, 2, 3)) / core.sum((1, 2, 3))).mean()
                ),
                core_moran_i=float(moran.mean()),
                member_overlap_min=float(grid_overlap(members).min()),
                shifted_member_overlap_min=float(shifted_overlap.min()),
                shifted_would_pass=bool((shifted_overlap >= cutoff).all()),
            )
        )
    return geometry


def audit(directory, output):
    cohorts = {}
    for role in ("train", "test", "historical", "confirm"):
        parents = positives = grid_fps = grid_fns = timing = 0
        links = np.zeros(3, dtype=np.int64)
        geometry = []
        for file in sorted(directory.glob(f"{role}*.npz")):
            receipt = load_config(file.with_suffix(".json"))
            pair = receipt["adjacent_pair_agreement"]["both_above_threshold"]
            links += np.array([pair["pairs"], pair["spatial_only"], pair["atom_only"]])
            with np.load(file) as f:
                native = f["atom_first"]
                spatial = f["grid_first"]
                parents += len(native)
                positives += int((native >= 0).sum())
                grid_fps += int(((native < 0) & (spatial >= 0)).sum())
                grid_fns += int(((native >= 0) & (spatial < 0)).sum())
                timing += int(
                    ((native >= 0) & (spatial >= 0) & (native != spatial)).sum()
                )
                for row in birth_geometry(f["fields"], native):
                    geometry.append(dict(shard=file.stem, **row))
        cohorts[role] = dict(
            parents=parents,
            native_positive=positives,
            spatial_only=grid_fps,
            atom_only=grid_fns,
            different_onset=timing,
            links_above_threshold=dict(
                n=int(links[0]), spatial_only=int(links[1]), atom_only=int(links[2])
            ),
            birth_geometry=geometry,
        )
    save_json(output, cohorts)


def training_packing(directory, output):
    """Measure packing and per-voxel changes over train MD without accessing test."""
    quantiles = [0.1, 0.5, 0.9, 0.99, 1.0]
    observations = {}

    def collect(key, array):
        observations.setdefault(key, []).append(array.ravel())

    def changes(group, member, core, mask):
        previous = member[:-1][mask]
        following = member[1:][mask]
        change = np.abs(following - previous)
        collect(f"{group}/mean_abs_member_change_per_voxel", change.mean(-1))
        collect(f"{group}/fraction_voxels_changing_members", (change != 0).mean(-1))
        den = following.sum(-1) + previous.sum(-1)
        collect(
            f"{group}/normalized_member_churn", change[den > 0].sum(-1) / den[den > 0]
        )
        lx = core[:-1][mask]
        rx = core[1:][mask]
        nonconstant = (lx.std(-1) > 0) & (rx.std(-1) > 0)
        collect(
            f"{group}/core_pearson", pair_correlation(lx[nonconstant], rx[nonconstant])
        )

    for path in sorted(directory.glob("train-*.npz")):
        meta = load_config(path.with_suffix(".json"))
        with np.load(path) as archive, h5py.File(meta["source"]) as raw:
            grids = archive["fields"].reshape(
                meta["frame_count"], meta["cells"], 512, 3
            )
            first = archive["atom_first"]
            for cell in range(meta["cells"]):
                core = grids[:, cell, :, 0]
                member = grids[:, cell, :, 2]
                above = core.sum(-1) > 200
                all_pairs = np.ones(len(above) - 1, dtype=bool)
                changes("all_pairs", member, core, all_pairs)
                changes("pairs_above_200", member, core, above[:-1] & above[1:])
                xyz = raw["smoothed_positions"][:, cell].astype(np.float32)
                x, y, z = (
                    np.floor(xyz * (8 / meta["box_length"])).astype(int) % 8
                ).transpose(2, 0, 1)
                bins = z + 8 * (y + 8 * x) + np.arange(len(x))[:, None] * 512
                density = np.bincount(bins.ravel(), minlength=len(x) * 512).reshape(
                    -1, 512
                )
                collect("all_frames/peak_atom_occupancy", density.max(-1))
                collect("all_frames/peak_member_occupancy", member.max(-1))
                collect(
                    "all_pairs/mean_abs_atom_change_per_voxel",
                    np.abs(np.diff(density, axis=0)).mean(-1),
                )
                collect(
                    "all_pairs/fraction_voxels_changing_atom_count",
                    (np.diff(density, axis=0) != 0).mean(-1),
                )
                collect(
                    "all_pairs/normalized_atom_churn",
                    np.abs(np.diff(density, axis=0)).sum(-1) / (2 * xyz.shape[1]),
                )
                if first[cell] >= 0:
                    steps = np.arange(len(above) - 1)
                    onset = int(first[cell])
                    birth = (steps >= onset) & (steps < onset + 5)
                    changes("first_birth_pairs", member, core, birth)
                    sl = slice(onset, onset + 6)
                    collect(
                        "first_birth_frames/peak_actual_atom_count", density[sl].max(-1)
                    )
                    collect(
                        "first_birth_frames/peak_member_occupancy", member[sl].max(-1)
                    )
                    collect(
                        "first_birth_frames/voxel_excess_vs_launch_slots",
                        np.maximum(member[sl] - density[0], 0).sum(-1)
                        / member[sl].sum(-1),
                    )
                    collect(
                        "first_birth_frames/effective_core_support",
                        core[sl].sum(-1) ** 2 / (core[sl] ** 2).sum(-1),
                    )
    summaries = {}
    for key, parts in observations.items():
        values = np.concatenate(parts)
        summaries[key] = dict(
            n=len(values),
            mean=float(values.mean()),
            quantiles=np.quantile(values, quantiles).tolist(),
        )
    save_json(
        output,
        dict(
            training_only=True,
            quantiles=quantiles,
            cadence_tau=0.4,
            summaries=summaries,
            definitions={
                "normalized_churn": "sum |next_count-previous_count| divided by sum of both frame counts; independent of atom ID",
                "voxel_excess_vs_launch_slots": "fraction of real largest component members that would exceed exact per-voxel launch capacities",
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--training-packing", action="store_true")
    args = p.parse_args()
    (training_packing if args.training_packing else audit)(args.directory, args.output)
