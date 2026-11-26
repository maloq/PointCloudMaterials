"""Mass-conserving periodic component maps and a spatial continuity audit against MD atom identities."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from src.runtime.config import save_json
from ..envs.unseeded import persistent_start


GRID = 8


def grid_overlap(counts):
    """Adjacent histogram intersection divided by the smaller occupancy, with time first."""
    prev = counts[:-1]
    nxt = counts[1:]
    den = np.minimum(prev.sum(-1), nxt.sum(-1))
    overlap = np.minimum(prev, nxt).sum(-1)
    return np.divide(
        overlap, den, out=np.zeros(den.shape, dtype=np.float64), where=den > 0
    )


def first_passage(mass, overlap, *, threshold=200.0, frames=6, min_overlap=0.5):
    """First qualifying window start for each path. The leading dimension indexes time."""
    mass_windows = np.lib.stride_tricks.sliding_window_view(mass, frames, axis=0)
    links = np.lib.stride_tricks.sliding_window_view(overlap, frames - 1, axis=0)
    valid = (
        (mass_windows.min(-1) > threshold)
        & (mass_windows[..., -1] > mass_windows[..., 0])
        & (links.min(-1) >= min_overlap)
    )
    return np.where(valid.any(0), valid.argmax(0), -1)


def deposit(index, weight, member):
    """Unsmoothed hard-bin sums in contiguous batches of independent periodic cells."""
    n = len(index)
    nodes = GRID**3
    idx = (index + nodes * np.arange(n)[:, None])[member]

    def hist(value):
        return np.bincount(idx, value, minlength=n * nodes).reshape(n, GRID, GRID, GRID)

    return np.stack(
        (hist(weight[..., 0][member]), hist(weight[..., 1][member]), hist(None)),
        axis=-1,
    )


def extract(history, output):
    source_dir = history.parent
    receipt = json.loads((source_dir / "complete.json").read_text())
    recipe = json.loads((source_dir / "recipe.json").read_text())
    with history.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != receipt["history_sha256"]:
        raise ValueError(f"History fingerprint mismatch in {history}")
    plan = recipe["plan"]
    threshold = recipe["generator"]["cryst_absorb_threshold"]
    count = plan["persistence_frames"]
    cutoff = plan["minimum_overlap"]
    with h5py.File(history) as f:
        n = int(f.attrs["saved_frames"])
        step = f["step"][:n]
        np.testing.assert_array_equal(
            step, np.arange(n) * recipe["generator"]["steps_per_macro"]
        )
        time = step * float(f.attrs["dt_md"])
        mass = f["n_core_pre"][:n]
        _, cells, _ = mass.shape
        fields = np.empty((n, cells, GRID, GRID, GRID, 3), np.float32)
        all_fields = np.empty_like(fields)
        total_order = np.empty_like(mass)
        overlap = np.empty((n - 1, cells), np.float64)
        atom_first = np.full(cells, -1, dtype=np.int64)
        side = float(f["box_length"][()])
        for cell in range(cells):
            member = f["largest_member"][:n, cell]
            overlap[:, cell] = grid_overlap(member)
            for stop in range(count - 1, n):
                if (
                    persistent_start(
                        mass[:, cell : cell + 1], member[:, None], stop, plan, threshold
                    )
                    is not None
                ):
                    atom_first[cell] = stop - count + 1
                    break
            for i in range(0, n, 32):
                sl = slice(i, min(n, i + 32))
                xyz = f["smoothed_positions"][sl, cell].astype(np.float32)
                ix, iy, iz = (
                    np.floor(xyz * (GRID / side)).astype(np.int64) % GRID
                ).transpose(2, 0, 1)
                voxels = (ix * GRID + iy) * GRID + iz
                weight = np.stack(
                    [f[k][sl, cell] for k in ("w_core", "w_pre")], axis=-1
                )
                total_order[sl, cell] = weight.sum(axis=1, dtype=np.float64)
                fields[sl, cell] = deposit(voxels, weight, member[sl])
                all_fields[sl, cell] = deposit(
                    voxels, weight, f["component_id"][sl, cell] != 0
                )
            summed = fields[:, cell, ..., :2].sum(axis=(1, 2, 3), dtype=np.float64)
            # If no active atom exists, the MD producer records the whole-liquid soft mass.
            expected = np.where(member.any(-1)[:, None], summed, total_order[:, cell])
            np.testing.assert_allclose(
                expected, mass[:, cell], rtol=3.0e-5, atol=2.0e-4
            )
    counts = fields[..., 2].reshape(n, cells, GRID**3)
    proxy = grid_overlap(counts)
    criteria = dict(threshold=threshold, frames=count, min_overlap=cutoff)
    np.testing.assert_array_equal(
        first_passage(mass[..., 0], overlap, **criteria), atom_first
    )
    grid_first = first_passage(mass[..., 0], proxy, **criteria)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.npz")
    np.savez_compressed(
        partial,
        time=time,
        step=step,
        mass=mass,
        fields=fields,
        all_fields=all_fields,
        total_order=total_order,
        atom_overlap=overlap,
        grid_overlap=proxy,
        atom_first=atom_first,
        grid_first=grid_first,
    )
    partial.replace(output)
    active = np.minimum(counts[:-1].sum(-1), counts[1:].sum(-1)) > 0
    both = np.minimum(mass[:-1, :, 0], mass[1:, :, 0]) > threshold
    diagnostics = {}
    for name, mask in (("both_nonempty", active), ("both_above_threshold", both)):
        diagnostics[name] = dict(
            pairs=int(mask.sum()),
            spatial_only=int(np.sum(mask & (proxy >= cutoff) & (overlap < cutoff))),
            atom_only=int(np.sum(mask & (proxy < cutoff) & (overlap >= cutoff))),
        )
    onset = lambda arr: [None if a < 0 else float(time[a]) for a in arr]
    save_json(
        output.with_suffix(".json"),
        dict(
            source=str(history),
            source_sha256=checksum,
            generator_seed=recipe["seed"],
            box_length=side,
            frame_count=n,
            cells=cells,
            grid=GRID,
            field_channels=["soft core mass", "soft precursor mass", "member count"],
            criteria=criteria,
            first_atom_birth_times=onset(atom_first),
            first_spatial_birth_times=onset(grid_first),
            adjacent_pair_agreement=diagnostics,
            md_horizon=float(time[-1]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.history, args.output)
