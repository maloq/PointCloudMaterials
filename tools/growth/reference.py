"""Frame-aligned external PTM references. No PTM outputs enter a world model."""
from pathlib import Path
from collections import deque
import os
import multiprocessing as mp
import sys
import time
import numpy as np

from fibwm import timing
from fibwm.data import read_md, check_clock
from fibwm.fields import estimate_r0, grid

N = 2048
ROOT = Path("growth/reference")
RAW = Path("../../datasets")
COLUMNS = ("total", "tiny", "small", "large", "largest", "persistent", "core5")


def groups(components, recent, atoms=N):
    # PTM groups are disjoint. A core must share a component in each observed frame.
    labels = np.zeros(atoms, np.int32)
    tiny = small = large = biggest = 0
    for i, ids in enumerate(components, 1):
        n = len(ids)
        if n < 4:
            tiny += n
            continue
        biggest = max(biggest, n)
        labels[ids] = i
        if n < 30:
            small += n
        else:
            large += n
    recent.append(labels)
    persistent = core = 0
    if len(recent) == 5 and biggest:
        history = np.stack(recent, -1)
        same = history[(history > 0).all(1)]
        persistent = len(same)
        if persistent:
            _, counts = np.unique(same.view("V20").ravel(), return_counts=True)
            core = int(counts.max())
    return small + large, tiny, small, large, biggest, persistent, core


def tasks(group):
    if group == "train":
        result = []
        for p in sorted(Path("dense").glob("*/train/*/fields.npz")):
            material = p.parents[2].name
            d = "ni_ttt_2048_010ps" if material == "Ni" else "thermal_ttt_010ps/Al"
            result.append((material, RAW / d / (p.parent.name + ".npz"), p))
        assert len(result) == 18
        return result
    assert group in ("Ni", "Al")
    files = sorted((RAW / "thermal_ttt_slopes_010ps" / group).glob("*.npz"))
    assert len(files) == (56 if group == "Ni" else 48)
    return [(group, f, None) for f in files]


def create(spec):
    from tools.dynamics.panel import field
    from tools.paired_md.phase import Observation

    material, path, source = spec
    train = source is not None
    split = "train" if train else "test"
    rec = read_md(path)
    parent = rec["seed"]
    assert rec["split"] == split
    output = ROOT / split / f"{parent}.npz"
    if output.exists():
        return parent
    micro = rec["md_step_ps"]
    ticks = rec["timesteps"]
    check_clock(ticks, micro)
    if train:
        with np.load(source) as z:
            assert int(z["seed"]) == parent and str(z["split"]) == split
            t = z["md_steps"][0]
            horizon = len(t) - 17
            r0, pitch = float(z["r0_A"]), float(z["pitch_r0"])
        with np.load(Path("audit/train") / material / path.stem / "truth.npz") as z:
            assert z["seed"] == parent
            np.testing.assert_array_equal(z["ticks"], t[16:])
            truth = np.rint(z["fraction"] * N).astype(int)
    else:
        horizon = 960
        with np.load(Path("fate/audit") / output.name) as z:
            assert z["blind"] and str(z["source"]) == path.stem and z["parent"] == parent
            t = z["ticks"][:977]
        with np.load("motion/motion_truth.npz") as z:
            truth = z[str(parent)][17:]
    begin = int(np.searchsorted(ticks, t[0]))
    assert begin == 200 and len(t) == 17 + horizon
    sl = slice(begin, begin + len(t))
    np.testing.assert_array_equal(ticks[sl], t)
    q = rec["positions"][sl].astype(float)
    b = rec["box"][sl].astype(float)
    assert q.shape == (len(t), N, 3)
    if not train:
        r0 = estimate_r0(q[16], b[16])
        side, pitch = grid(b[16], r0)
        assert side == 8
        cache = output.with_suffix(".npy")
        tmp = output.with_suffix(".part.npy")
        x = np.lib.format.open_memmap(tmp, mode="w+", dtype="float16", shape=(len(t)-1,512,2,44))
        for j in range(len(x)):
            x[j] = field(q, b, r0, 8, j + 1)
        with np.load(Path("information/prefix") / output.name) as z:
            np.testing.assert_allclose(z["pitch"], pitch)
            np.testing.assert_array_equal(x[:16], z["start"])
        assert np.isfinite(x).all()
        x.flush()
        del x
        tmp.replace(cache)
    recent = deque(maxlen=5)
    obs = Observation(material, np.ones(N, np.uint8), component_minimum=2)
    values = []
    for pos, box in zip(q, b):
        count, _ = obs(pos, box)
        row = groups(obs.components, recent)
        assert count == row[0]
        values.append(row)
    data = np.asarray(values[1:], np.int16)
    np.testing.assert_array_equal(data[16:, 0], truth)
    temporary = output.with_suffix(".part.npz")
    np.savez_compressed(temporary, targets=data, columns=COLUMNS, material=material,
                        parent=parent, source=path.stem, pitch=pitch, split=split, ticks=t,
                        md_step_ps=micro, **timing(16, horizon))
    temporary.replace(output)
    return parent


if __name__ == "__main__":
    group = sys.argv[1]
    specs = tasks(group)
    (ROOT / ("train" if group=="train" else "test")).mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    print("START", group, len(specs), flush=True)
    with mp.get_context("fork").Pool(min(len(specs),int(os.environ["SLURM_CPUS_PER_TASK"]))) as pool:
        ids = []
        for parent in pool.imap_unordered(create, specs):
            ids.append(parent)
            print(group, len(ids), parent, round(time.monotonic()-t0, 1), flush=True)
        assert len(set(ids)) == len(specs)
    print("DONE", group, flush=True)
