"""Event-level analysis. Distinguish PTM ID lineages from coarse voxel proxies."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from fibwm.data import check_clock
from tools.liquid import v3_suite as v3

from .events import EDGES, D
from .panel import panel
from .roll import details
from .score import ROOT, writer


def follow(frames, overlap=1):
    """Match by maximum overlap. Retain births, deaths and right censoring."""
    previous = {}
    tracks = []
    for step, groups in enumerate(frames):
        owner = {a: k for k, ids in previous.items() for a in ids}
        links = defaultdict(int)
        for j, (ids, _) in enumerate(groups):
            for a in ids:
                if a in owner:
                    links[owner[a], j] += 1
        used = set()
        match = {}
        for (k, j), n in sorted(links.items(), key=lambda z: -z[1]):
            if n < overlap or n * 2 < min(len(previous[k]), len(groups[j][0])):
                continue
            if k not in used and j not in match:
                match[j] = k
                used.add(k)
        active = {}
        for j, (ids, mass) in enumerate(groups):
            if j in match:
                k = match[j]
            else:
                k = len(tracks)
                tracks.append((step, []))
            tracks[k][1].append(mass)
            active[k] = ids
        previous = active
    return tracks


def coarse(node):
    for frame in node:
        idx = np.flatnonzero(frame[:, 2] > 0.5)
        if not len(idx):
            yield []
            continue
        n, l = connected_components(csr_matrix(D[np.ix_(idx, idx)] < 1.75), directed=False)
        yield [(idx[l == j], float(frame[idx[l == j], 0].sum())) for j in range(n)]


def atom_frames(r):
    from tools.paired_md.phase import Observation

    obs = Observation(r["material"], np.ones(2048, dtype=np.uint8), component_minimum=2)
    with np.load(v3.packet(r)) as a:
        check_clock(a["timesteps"], a["md_step_ps"])
        q, b = a["positions"][17:], a["box"][17:]
        k = r.get("hold_index", 200)
        labels = a["targets"][k + 17 : k + 977]
    for i, (frame, box) in enumerate(zip(q, b)):
        mass, _ = obs(frame, box)
        if mass != labels[i, 0]:
            raise ValueError(f"PTM changed {r['parent']} {i}")
        yield [(ids, len(ids)) for ids in obs.components]


def summarize(items, steps=960):
    # For each bin use the first entry of each lineage, ignoring left-censored births.
    edges = np.array([2, *EDGES])
    for start, mass in items:
        if start == 0:
            continue
        sizes = np.asarray(mass)
        idx = np.digitize(sizes, edges)
        for j in np.unique(idx):
            if not j:
                continue
            t = int(np.flatnonzero(idx == j)[0])
            k = start + t
            duration = len(mass) - t
            left = steps - k
            row = {
                "start": k + 1,
                "bin": int(edges[j - 1]),
                "peak": max(mass[t:]),
                "birth_step": start + 1,
                "time_ps": duration * 0.1,
                "censored": int(duration == left),
            }
            for lag in (1, 16, 80):
                if left <= lag:
                    continue
                end = idx[t + lag] if duration > lag else 0
                row[f"end{lag}"] = int(edges[end - 1]) if end else 0
                row[f"gone{lag}"] = int(duration <= lag)
                row[f"increase{lag}"] = int(end > j)
            yield row


def run(r):
    i = r["parent"]
    ref = ROOT / "MD" / f"{i}.npz"
    dest = Path("tracks") / str(i)
    dest.mkdir(exist_ok=True, parents=True)
    metadata = {
        "parent": i,
        "material": r["material"],
        "T": r["T"],
        "cool": r.get("cooling_ps", 20),
    }
    for label in ["PTM", "MD", *[x.name for x in sorted(ROOT.iterdir()) if x.name != "MD"]]:
        if (dest / f"{label}.done").exists():
            continue
        if label == "PTM":
            lineages = follow(atom_frames(r), overlap=2)
        else:
            file = ref if label == "MD" else ROOT / label / f"field-{i}.npz"
            if not file.exists():
                continue
            with np.load(file) as a:
                if "node" not in a:
                    continue
                lineages = follow(coarse(a["node"].astype("f4")))
        rows = [dict(**metadata, source=label, **v) for v in summarize(lineages)]
        if rows:
            writer(dest, {label: rows})
        (dest / f"{label}.done").write_text(str(len(rows)))
    return i


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    rows = panel()
    selected = details(rows)
    with ProcessPoolExecutor(12) as pool:
        for i in pool.map(run, [r for r in rows if r["parent"] in selected]):
            print(i, flush=True)
