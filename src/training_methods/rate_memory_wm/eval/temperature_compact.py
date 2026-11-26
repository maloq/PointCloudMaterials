"""Compact an atom-resolved quench, retaining masses, membership and geometry at onset."""

import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from src.runtime.config import load_config, save_json
from ..melt_transition import sha
from .melt_component_fields import first_passage, grid_overlap

SNAPSHOT_FRAMES = [0, 100, 200, 250, 299]


def compact(history, restart, destination):
    history, restart, destination = map(Path, (history, restart, destination))
    if (destination / "complete.json").is_file():
        return load_config(destination / "complete.json")
    original = history.parent
    native = load_config(original / "complete.json")
    if sha(history) != native["history_sha256"]:
        raise ValueError(f"Bad source trajectory fingerprint {history}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as td:
        tmp = Path(td) / "compact"
        tmp.mkdir()
        with h5py.File(history) as h, np.load(restart) as launch:
            step = h["step"][:]
            np.testing.assert_array_equal(step, np.arange(300) * 100)
            if int(h.attrs["saved_frames"]) != 300 or h.attrs["dt_md"] != 0.004:
                raise ValueError(f"Invalid temperature transfer timeline {history}")
            ids = h["atom_id"][:]
            np.testing.assert_array_equal(ids, launch["atom_id"])
            for name in ("positions", "smoothed_positions"):
                np.testing.assert_array_equal(h[name][0], launch[name].astype("f2"))
            side = float(h["box_length"][()])
            mass = h["n_core_pre"][:]
            mask = h["largest_member"][:].astype(bool)
            overlap = grid_overlap(mask)
            onset = first_passage(mass[..., 0], overlap)
            parents = mass.shape[1]
            grid = np.zeros((300, parents, 8, 8, 8), dtype=np.float32)
            for t in range(0, 300, 25):
                window = slice(t, t + 25)
                xyz = h["smoothed_positions"][window].astype("f4")
                weight = h["w_core"][window]
                ijk = np.floor(xyz * (8 / side)).astype(np.int64) % 8
                ix = (ijk[..., 0] * 8 + ijk[..., 1]) * 8 + ijk[..., 2]
                ix += 512 * np.arange(len(ix) * parents).reshape(len(ix), parents, 1)
                use = mask[window]
                grid[window] = np.bincount(
                    ix[use], weight[use], minlength=len(ix) * parents * 512
                ).reshape(len(ix), parents, 8, 8, 8)
            expected = np.where(mask.any(-1), mass[..., 0], 0.0)
            np.testing.assert_allclose(
                grid.sum((-1, -2, -3), dtype=np.float64), expected, rtol=3e-5, atol=2e-4
            )
            np.savez_compressed(
                tmp / "summary.npz",
                step=step,
                atom_id=ids,
                n_core_pre=mass,
                largest_member_packed=np.packbits(mask, axis=-1, bitorder="little"),
                core_grid=grid,
                adjacent_overlap=overlap,
                onset_frame=onset,
                confirmed_frame=np.where(onset >= 0, onset + 5, -1),
                box_length=np.float32(side),
                **(
                    {"kinetic_temperature": h["kinetic_temperature"][:]}
                    if "kinetic_temperature" in h
                    else {}
                ),
            )
            at_birth = {
                k: np.zeros((parents, *h[k].shape[2:]), dtype=h[k].dtype)
                for k in (
                    "smoothed_positions",
                    "q4_bar",
                    "q6_bar",
                    "w_core",
                    "w_pre",
                    "largest_member",
                )
            }
            for j, t in enumerate(onset):
                if t >= 0:
                    for k, vals in at_birth.items():
                        vals[j] = h[k][t, j]
            np.savez_compressed(tmp / "onset.npz", onset_frame=onset, **at_birth)
            if original.name == "draw-00":
                np.savez_compressed(
                    tmp / "snapshots.npz",
                    frame=SNAPSHOT_FRAMES,
                    positions=h["positions"][SNAPSHOT_FRAMES],
                    smoothed_positions=h["smoothed_positions"][SNAPSHOT_FRAMES],
                )
        for name in ["final_state.npz", "recipe.json"]:
            shutil.copyfile(original / name, tmp / name)
        hashes = {p.name: sha(p) for p in tmp.iterdir() if p.is_file()}
        receipt = dict(
            source_history_sha256=native["history_sha256"],
            source_history=str(history),
            restart=str(restart),
            restart_sha256=sha(restart),
            step_count=300,
            first_frame=0,
            last_frame=299,
            files=hashes,
            producer_sha256=sha(__file__),
        )
        save_json(tmp / "complete.json", receipt)
        os.rename(tmp, destination)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "restart", "destination"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    compact(a.history, a.restart, a.destination)
