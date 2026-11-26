"""Verify compact native temperature-transfer ensembles and publish their replayable records."""

import argparse
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path, storage_path
from ..eval.melt_component_fields import first_passage, grid_overlap
from ..eval.temperature_compact import compact
from .melt_replicates import digest
from .temperature_transfer import PLAN


def kinetic(v):
    v = v.astype(np.float64)
    return np.sum((v - v.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2)) / (
        3 * (v.shape[1] - 1)
    )


def release(key):
    cfg = load_config(PLAN)
    arm = cfg["temperatures"][key]
    collection = arm["release"]
    root = storage_path("simulation_runs") / collection
    parent = root.parent / cfg["source_release"]
    shards = {}
    rows = []
    archive_files = [root / "plan.json"]
    inputs = [
        Path(__file__),
        Path(__file__).parents[1] / "eval/temperature_compact.py",
        Path(__file__).parents[1] / "eval/melt_component_fields.py",
        Path(__file__).with_name("melt_replicates.py"),
        Path(__file__).with_name("unseeded.py"),
        Path(__file__).parents[1] / "models/harmonics.py",
    ]
    for f in inputs:
        shutil.copyfile(f, root / "technical" / f.name)
    archive_files.extend(sorted((root / "technical").glob("*")))
    primary_seeds = set()
    for tag in cfg["shards"]:
        primary_seeds.add(load_config(parent / tag / "recipe.json")["seed"])
        for k in (1, 2, 3):
            primary_seeds.add(
                load_config(
                    parent / "replicates" / tag / f"draw-{k:02d}" / "recipe.json"
                )["seed"]
            )
    new_seeds = set()
    for i, tag in enumerate(cfg["shards"]):
        restart = root / tag / "launch_state.npz"
        rs = digest(restart)
        if rs != digest(parent / tag / "launch_state.npz"):
            raise ValueError(f"Changed exact launch {tag}")
        archive_files.extend([restart, root / tag / "launch-replay.json"])
        with np.load(restart) as start:
            k0 = kinetic(start["velocities"])
            xyz0 = start["positions"].astype("f2")
        raw_group = root / tag
        heads = [set() for _ in range(cfg["parents_per_shard"])]
        for draw in cfg["draws"]:
            origin = raw_group / f"draw-{draw:02d}"
            raw = origin / "history.h5"
            dest = root / "compact" / tag / origin.name
            rec = compact(raw, restart, dest)
            for fname, fingerprint in rec["files"].items():
                if digest(dest / fname) != fingerprint:
                    raise ValueError(f"Changed compact {dest / fname}")
            recipe = load_config(origin / "recipe.json")
            seed = recipe["seed"]
            expected = arm["seed_base"] + 10 * i + draw
            assert seed == expected and seed not in (new_seeds | primary_seeds)
            new_seeds.add(seed)
            assert (
                recipe["production_temperature"] == arm["temperature"]
                and recipe["source_restart_sha256"] == rs
            )
            with h5py.File(raw) as full:
                np.testing.assert_array_equal(full["positions"][0], xyz0)
                np.testing.assert_array_equal(full["step"][:], np.arange(300) * 100)
                for j, xyz in enumerate(full["positions"][1]):
                    stamp = xyz.tobytes()
                    if stamp in heads[j]:
                        raise ValueError(f"Repeated propagated future {tag}/{j}")
                    heads[j].add(stamp)
            with (
                np.load(dest / "summary.npz") as f,
                np.load(dest / "final_state.npz") as final,
            ):
                T = f["kinetic_temperature"]
                np.testing.assert_allclose(T[0], k0, rtol=0, atol=3e-12)
                np.testing.assert_allclose(
                    T[-1], kinetic(final["velocities"]), rtol=0, atol=3e-12
                )
                np.testing.assert_array_equal(f["atom_id"], np.arange(cfg["atoms"]))
                unpack = np.unpackbits(
                    f["largest_member_packed"],
                    axis=-1,
                    count=cfg["atoms"],
                    bitorder="little",
                ).astype(bool)
                overlap = grid_overlap(unpack)
                np.testing.assert_allclose(overlap, f["adjacent_overlap"])
                mass = f["n_core_pre"][:, :, 0]
                first = first_passage(mass, overlap)
                np.testing.assert_array_equal(first, f["onset_frame"])
                if draw == 0:
                    obs = origin / "context_state.npz"
                    if (
                        digest(obs)
                        != load_config(origin / "complete.json")["context_sha256"]
                    ):
                        raise ValueError(f"Context changed: {obs}")
                    shutil.copyfile(obs, dest / obs.name)
                    with (
                        np.load(obs) as fullctx,
                        np.load(dest / "snapshots.npz") as snap,
                    ):
                        np.testing.assert_array_equal(
                            fullctx["frame"], cfg["context_frames"]
                        )
                        for n, t in enumerate(fullctx["frame"]):
                            for field in ("positions", "smoothed_positions"):
                                np.testing.assert_array_equal(
                                    fullctx[field][n].astype("f2"),
                                    snap[field][list(snap["frame"]).index(t)],
                                )
                            np.testing.assert_allclose(
                                kinetic(fullctx["velocities"][n]),
                                T[t],
                                rtol=0,
                                atol=3e-12,
                            )
                for j in range(len(first)):
                    rows.append(
                        dict(
                            parent=tag + "/" + str(j),
                            draw=draw,
                            seed=seed,
                            onset_frame=int(first[j]),
                            onset_tau=float(first[j] * 0.4) if first[j] >= 0 else None,
                            Tkin_at0=float(T[0, j]),
                            Tkin_at40=float(T[100, j]),
                            Tkin_at80=float(T[200, j]),
                            Tkin_terminal=float(T[-1, j]),
                            mean_Tkin_after40=float(T[100:, j].mean()),
                            terminal_core_mass=float(mass[-1, j]),
                        )
                    )
            archive_files.extend(sorted(dest.glob("*")))
        shards[tag] = dict(source_restart_sha256=rs, paths=len(cfg["draws"]) * len(k0))
    n = len(rows)
    summary = dict(
        collection=collection,
        production_temperature=arm["temperature"],
        source=cfg["source_release"],
        preparation_temperature=cfg["preparation_temperature"],
        source_manifest_sha256=cfg["source_manifest_sha256"],
        distinct_parents=len({r["parent"] for r in rows}),
        independent_paths=n,
        shards=shards,
        native_confirmed_births=sum(r["onset_frame"] >= 0 for r in rows),
        mean_Tkin={
            k: float(np.mean([r[k] for r in rows]))
            for k in (
                "Tkin_at0",
                "Tkin_at40",
                "Tkin_at80",
                "Tkin_terminal",
                "mean_Tkin_after40",
            )
        },
        horizon=119.6,
        frames=300,
        rows=rows,
        archived_files={
            str(f.relative_to(root)): dict(sha256=digest(f), bytes=f.stat().st_size)
            for f in archive_files
        },
    )
    manifest = root / "manifest.json"
    save_json(manifest, summary)
    archive_files.append(manifest)
    audit = resolve_path(
        "output/rate_memory_wm/lj-temperature-transfer-20261126/technical/native"
    )
    names_path = audit / (key + "-members.txt")
    names_path.write_text(
        "\n".join(str(f.relative_to(root.parent)) for f in archive_files) + "\n"
    )
    dest = storage_path("simulations").parent / "archives" / "lj-temperature-20261126"
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / (collection + ".tar.zst")
    partial = dest / (archive.name + ".partial")
    if archive.exists():
        raise FileExistsError(archive)
    if (
        shutil.disk_usage(dest).free - sum(f.stat().st_size for f in archive_files)
        < 5_000_000_000
    ):
        raise RuntimeError("WORK would have less than the reserved 5 GB")
    subprocess.run(
        [
            "tar",
            "-I",
            "zstd -q -T3 -3",
            "-cf",
            str(partial),
            "-C",
            str(root.parent),
            "-T",
            str(names_path),
        ],
        check=True,
    )
    subprocess.run(
        ["tar", "--zstd", "--compare", "-f", str(partial), "-C", str(root.parent)],
        check=True,
    )
    partial.replace(archive)
    checksum = dest / (archive.name + ".sha256")
    checksum.write_text(f"{digest(archive)}  {archive.name}\n")
    subprocess.run(["sha256sum", "--check", str(checksum)], cwd=dest, check=True)
    shutil.copyfile(manifest, audit / (key + "-manifest.json"))
    shutil.copyfile(checksum, audit / checksum.name)
    print(
        key,
        "verified",
        n,
        "paths; onset count",
        summary["native_confirmed_births"],
        summary["mean_Tkin"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("t050", "t060"))
    release(p.parse_args().arm)
