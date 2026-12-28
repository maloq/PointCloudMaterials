"""Cache archived holds without rounding or projection. No label files are used."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fibwm.data import check_clock
from . import CLOCK, HISTORY, HORIZON

FRAMES = HISTORY + HORIZON + 1
ATOMS = 2048


def campaign(root, split, ramp):
    raw = json.loads((root / "liquid_v3/manifest.json").read_text())
    rows = [r for r in raw if r["cooling_ps"] == ramp and r["n"] == ATOMS]
    with split.open() as stream:
        chosen = [r for r in csv.DictReader(stream) if int(r["cooling_ps"]) == ramp]
    roles = {int(r["parent"]): r for r in chosen}
    if (
        not rows
        or len(rows) != len(chosen)
        or len(roles) != len(rows)
        or set(roles) != {r["parent"] for r in rows}
    ):
        raise ValueError("Field/Atom parent mismatch")
    for r in rows:
        role = roles[r["parent"]]
        if (
            role["material"] != r["material"]
            or float(role["T"]) != r["T"]
            or role["split"] not in ("train", "test")
        ):
            raise ValueError("Inconsistent split")
        r["split"] = role["split"]
    rows.sort(key=lambda r: r["parent"])
    if sum(r["split"] == "train" for r in rows) != round(0.7 * len(rows)):
        raise ValueError("Expected 70/30 split")
    return rows


def read_hold(path, row):
    with np.load(path, allow_pickle=False) as a:
        m = json.loads(str(a["metadata"]))
        ticks = a["md_step"]
        check_clock(ticks, m["md_step_ps"])
        n = row["n"]
        origin = row["hold_index"]
        end = origin + FRAMES
        if (
            origin < 0
            or end > len(ticks)
            or row["forecast_origin"] != origin + HISTORY
            or row["last_forecast"] != end - 1
            or m["seed"] != row["parent"]
            or any(row[k] != m[k] for k in ("material", "T", "hold_index", "cooling_ps"))
            or not np.array_equal(a["atom_id"], np.arange(1, n + 1))
        ):
            raise ValueError(f"Incorrect identity or window in {path}")
        q, v, b = a["positions_A"], a["velocities_A_ps"], a["box_A"]
        if (
            q.shape != (len(ticks), n, 3)
            or v.shape != q.shape
            or b.shape != (len(ticks), 3)
            or not (np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(b).all())
            or np.any(b <= 0)
            or not np.allclose(b, b[:, :1], rtol=1e-6)
        ):
            raise ValueError(f"Invalid phase space or non-cubic box in {path}")
        check_clock(ticks[origin:end], m["md_step_ps"])
        state = np.zeros((FRAMES, n + 1, 6), np.float32)
        state[:, :n, :3] = q[origin:end]
        state[:, :n, 3:] = v[origin:end]
        state[:, n, :3] = b[origin:end]
        digest = hashlib.sha256((q[origin] % b[origin]).astype("<f4").tobytes()).hexdigest()
    return state, digest


def prepare(root, split, out, ramp, workers):
    rows = campaign(root, split, ramp)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "manifest.json").exists():
        raise FileExistsError(out)

    def write(r):
        x, digest = read_hold(root / r["path"], r)
        r["initial"] = digest
        file = out / f"{r['parent']}.npy"
        temp = file.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.save(stream, x, allow_pickle=False)
        temp.replace(file)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(write, rows), 1):
            if i % 25 == 0:
                print(i, "of", len(rows), flush=True)
    if len({r["initial"] for r in rows}) != len(rows):
        raise ValueError("Repeated initial coordinates")
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(dict(rows=rows, **CLOCK), indent=2))
    tmp.replace(out / "manifest.json")
    print(
        "Validated", len(rows), "parents", sum(r["split"] == "train" for r in rows), "train", CLOCK
    )


def records(folder, split, material=None):
    m = json.loads((folder / "manifest.json").read_text())
    if split not in ("train", "test") or any(m[k] != v for k, v in CLOCK.items()):
        raise ValueError("Incorrect clock or role")
    rows = m["rows"]
    for k in ("initial", "parent"):
        if len(set(r[k] for r in rows)) != len(rows):
            raise ValueError("Duplicated parent")
    if material not in (None, "Ni", "Al"):
        raise ValueError("Unknown training material")
    selected = [
        r for r in rows if r["split"] == split and (material is None or r["material"] == material)
    ]
    if not selected:
        raise ValueError(f"No {split} parents for {material}")
    return selected


def load(folder, row):
    state = np.load(folder / f"{row['parent']}.npy", mmap_mode="r")
    if state.shape != (FRAMES, row["n"] + 1, 6) or state.dtype != np.float32:
        raise ValueError("Inconsistent state geometry")
    return state


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("../liquid_v3_md"))
    cli.add_argument("--split", type=Path, default=Path("split.csv"))
    cli.add_argument("--out", type=Path, default=Path("r20"))
    cli.add_argument("--ramp", type=int, default=20)
    cli.add_argument("--workers", type=int, default=5)
    prepare(**vars(cli.parse_args()))
