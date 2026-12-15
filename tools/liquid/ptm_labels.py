"""External OVITO PTM labeling for any cubic grid size, plus cached-packet extraction.

Produces the exact same (targets[T, 7], local[T, side**3, 3]) schema as gpu_labels.py,
using topological Polyhedral Template Matching (independent of Steinhardt harmonics).
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np

from tools.growth.reference import COLUMNS, groups
from tools.liquid.edges import OFFSETS, neighbors

_BITS = 1 << np.arange(len(OFFSETS), dtype=np.int32)
_PTM_CUTOFFS = {"Ni": 3.2, "Fe": 3.45, "AlNi": 3.55, "Al": 3.70, "LJ": 1.4}


def _local_ptm(xyz: np.ndarray, box: np.ndarray, side: int, recent: deque, nbr: np.ndarray) -> np.ndarray:
    n = len(xyz)
    sites = side ** 3
    scaled = np.floor((np.mod(xyz.astype(np.float64), box) / box) * side).astype(np.int64) % side
    cell = (scaled[:, 0] * side + scaled[:, 1]) * side + scaled[:, 2]
    labels = recent[-1]
    sel = labels > 0
    mass = np.bincount(cell[sel], minlength=sites)
    comp = np.zeros(sites, dtype=np.int32)
    if sel.any():
        stride = n + 1
        key, count = np.unique(cell[sel] * stride + labels[sel], return_counts=True)
        order = np.argsort(-count, kind="stable")
        cell_idx, first = np.unique(key[order] // stride, return_index=True)
        comp[cell_idx] = (key[order][first] % stride).astype(np.int32)
    links = ((comp[:, None] > 0) & (comp[nbr] == comp[:, None])) @ _BITS
    common = np.zeros(sites, dtype=np.int32)
    if len(recent) == 5:
        alive = np.all(np.asarray(recent) > 0, axis=0)
        common = np.bincount(cell[alive], minlength=sites)
    return np.stack((mass, common, links.ravel()), axis=-1).astype(np.int32)


def label_trajectory_ptm(positions: np.ndarray, boxes: np.ndarray, material: str, side: int):
    """Compute OVITO PTM targets[T, 7] and local[T, side**3, 3] for a trajectory slice."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from ovito.data import DataCollection, SimulationCell
    from ovito.modifiers import PolyhedralTemplateMatchingModifier as PTM

    q = np.asarray(positions, dtype=np.float64)
    b = np.asarray(boxes, dtype=np.float64)
    if b.ndim == 3:
        b = b.diagonal(axis1=1, axis2=2).copy()
    if b.shape == (3,):
        b = np.broadcast_to(b, (len(q), 3)).copy()
    if side < 3 or q.ndim != 3 or len(q) < 1 or b.shape != (len(q), 3):
        raise ValueError("Invalid PTM trajectory geometry")

    n = q.shape[1]
    data = DataCollection()
    data.objects.append(SimulationCell(pbc=(True, True, True)))
    data.create_particles(count=n)
    ptm = PTM(rmsd_cutoff=0.1)
    if material == "Carbon":
        for idx in (PTM.Type.CUBIC_DIAMOND, PTM.Type.HEX_DIAMOND, PTM.Type.GRAPHENE):
            ptm.structures[idx].enabled = True
    nbr = neighbors(side)
    recent: deque = deque(maxlen=5)
    targets = np.empty((len(q), len(COLUMNS)), dtype=np.int32)
    local = np.empty((len(q), side ** 3, 3), dtype=np.int32)

    for t in range(len(q)):
        box = b[t]
        x = np.mod(q[t], box)
        data.cell_[:, :3] = np.diag(box)
        data.particles_.create_property("Position", data=x)
        data.apply(ptm)
        st = np.asarray(data.particles["Structure Type"])
        if material == "Carbon":
            ordered = np.isin(st, [6, 7, 8])
            cutoff = 1.85
        else:
            ordered = np.isin(st, [1, 2, 3])
            cutoff = _PTM_CUTOFFS.get(material)
            if cutoff is None:
                spacing = float(np.prod(box) / n) ** (1.0 / 3.0)
                cutoff = spacing * (2.0 ** (1.0 / 6.0)) * 1.28
        selected = x[ordered]
        components = []
        if len(selected) >= 2:
            ed = cKDTree(selected, boxsize=box).query_pairs(cutoff, output_type="ndarray")
            if len(ed):
                graph = coo_matrix(
                    (np.ones(len(ed), dtype=np.int8), (ed[:, 0], ed[:, 1])),
                    shape=(len(selected), len(selected)),
                )
                _, lab = connected_components(graph, directed=False)
                counts = np.bincount(lab)
                indices = np.flatnonzero(ordered)
                components = [indices[lab == k] for k in np.flatnonzero(counts >= 2)]
        targets[t] = groups(components, recent, atoms=n)
        local[t] = _local_ptm(x, box, side, recent, nbr)
    return targets, local


def extract_packet_ptm(packet_path: Path, row: dict, ticks: np.ndarray, clock: dict):
    """Extract verified precomputed OVITO PTM targets & local arrays from a legacy packet."""
    with np.load(packet_path, allow_pickle=False) as a:
        if "targets" not in a or "local" not in a or "target_ticks" not in a:
            return None
        if int(a["seed"]) != row["parent"] or str(a["material"]) != row["material"]:
            raise ValueError(f"Mismatched packet identity in {packet_path}")
        if tuple(a["columns"]) != COLUMNS or int(a.get("connectivity", 26)) != 26:
            raise ValueError(f"Mismatched PTM packet schema in {packet_path}")
        local = a["local"]
        if local.shape != (len(ticks), row["side"] ** 3, 3):
            return None
        target_ticks = a["target_ticks"]
        idx = int(np.searchsorted(target_ticks, ticks[0]))
        sl = slice(idx, idx + len(ticks))
        if len(target_ticks[sl]) != len(ticks) or not np.array_equal(target_ticks[sl], ticks):
            raise ValueError(f"Mismatched PTM ticks in {packet_path}")
        targets = a["targets"][sl]
        if targets.shape != (len(ticks), len(COLUMNS)):
            raise ValueError(f"Mismatched PTM targets shape in {packet_path}")
        return targets.astype(np.int32), local.astype(np.int32)


def _label_one(task):
    src, dest, row, clock, history, forecast, packet_dir = task
    src, dest = Path(src), Path(dest)
    if dest.is_file():
        return row["parent"], "skip"
    from tools.liquid.local_70_30 import read_raw

    current, md = read_raw(src)
    if any(row[k] != v for k, v in current.items()):
        raise ValueError(f"Raw parent changed for {src}")
    start = row["hold_index"]
    first = start + 1
    sl = slice(max(0, first - 4), first + history + forecast)
    keep = slice(first - sl.start, None)
    ticks = md["timesteps"][sl][keep]

    extracted = None
    if packet_dir is not None:
        cand = Path(packet_dir) / f"{row['parent']}.npz"
        if cand.is_file():
            extracted = extract_packet_ptm(cand, row, ticks, clock)
    if extracted is None and src.suffix == ".npz":
        # Raw source itself may already be a pre-packed PTM packet (e.g., H200 packets/).
        extracted = extract_packet_ptm(src, row, ticks, clock)

    if extracted is not None:
        targets, local = extracted
        mode = "packet"
    else:
        y, loc = label_trajectory_ptm(md["positions"][sl], md["box"][sl], row["material"], row["side"])
        targets, local = y[keep], loc[keep]
        mode = "ovito"

    tmp = dest.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        targets=targets.astype(np.int32),
        local=local.astype(np.int32),
        columns=COLUMNS,
        **clock,
        **row,
        ticks=ticks,
        connectivity=26,
        label_source="ptm",
    )
    tmp.replace(dest)
    return row["parent"], mode


def prepare_ptm_labels(raw: Path, out: Path, *, packet_dir: Path | None = None, workers: int = 8):
    """Build out/labels_ptm/*.npz aligned to out/manifest.json in parallel across CPU workers."""
    from fibwm import timing
    from tools.liquid.local_70_30 import HISTORY, _manifest

    raw, out = Path(raw), Path(out)
    rows, forecast = _manifest(out)
    clock = timing(HISTORY, forecast)
    dest_dir = out / "labels_ptm"
    dest_dir.mkdir(exist_ok=True)
    tasks = []
    for row in rows:
        src = Path(row["raw_path"]) if row.get("extra_train") else raw / row["raw_path"]
        dest = dest_dir / f"{row['parent']}.npz"
        tasks.append((str(src), str(dest), row, clock, HISTORY, forecast,
                      str(packet_dir) if packet_dir is not None else None))

    counts = {"packet": 0, "ovito": 0, "skip": 0}
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            parent, mode = _label_one(t)
            counts[mode] += 1
            print(f"PTM {parent} ({mode})", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for parent, mode in pool.map(_label_one, tasks):
                counts[mode] += 1
                if mode != "skip":
                    print(f"PTM {parent} ({mode})", flush=True)
    print(f"PTM labels complete in {dest_dir}: {counts}", flush=True)
    return counts
