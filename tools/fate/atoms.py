"""For evaluation only. Reconstruct connected PTM groups from held-out coordinates."""

from pathlib import Path
import json
import sys
import numpy as np
from fibwm import timing
from fibwm.data import check_clock
from tools.paired_md.lj import validate_clock, ORIGIN
from tools.rate.edges import RAW, CACHE

ROOT = Path("fate")
LJ_KEYS = (1, 20, 120, 240, 360, 475, 595, 840)
N = 2048


def paths(group):
    if group == "LJ":
        src = RAW.parent / "lj_spheres_010tau/test"
        files = [p for k in LJ_KEYS for p in sorted(src.glob(f"lj2048-T{k:03d}-p*.npz"))]
        assert len(files) == 24 * len(LJ_KEYS)
        return files
    assert group == "metals"
    files = [p for mat in ("Ni", "Al") for p in sorted((RAW / mat).glob("*.npz"))]
    assert len(files) == 160
    return files


def read(p):
    mat = p.parent.name if p.parent.name != "test" else "LJ"
    with np.load(p) as a:
        m = json.loads(str(a["metadata"]))
        np.testing.assert_array_equal(a["atom_id"], np.arange(1, N + 1))
        ticks = a["md_step"]
        if mat == "LJ":
            validate_clock(ticks, a["time_tau"])
            assert m["split"] == "test" and m["origin"] == ORIGIN
            q = a["positions_sigma"]
            b = np.broadcast_to(a["box_sigma"], (len(q), 3))
            start, length, temp = ORIGIN - 16, 600, m["T_star"]
            clock = {
                k: m[k]
                for k in (
                    "history_fields",
                    "history_raw_frames",
                    "history_tau",
                    "forecast_steps",
                    "forecast_tau",
                    "step_tau",
                )
            }
            ref = Path("lj_data/truth/test") / p.name
        else:
            assert mat in ("Ni", "Al")
            micro = m.get("md_step_ps", m.get("dt"))
            check_clock(ticks, micro)
            assert ticks[0] == 0 and m.get("hold_start_ps", m.get("cooling_ps")) == 20
            start, length, temp = (
                200,
                1984 if mat == "Ni" else 984,
                m.get("T", m.get("temperature_K")),
            )
            clock = timing(16, length)
            clock["md_step_ps"] = micro
            q, b = a["positions_A"], a["box_A"].astype(float)
            ref = CACHE / mat / p.name
    assert len(q) == len(ticks) == len(b) and q.shape[1:] == (N, 3) and b.shape[1:] == (3,)
    sl = slice(start, start + 17 + length)
    assert len(ticks[sl]) == 17 + length and np.isfinite(q[sl]).all()
    counts = None
    if ref.is_file():
        with np.load(ref) as r:
            if mat != "LJ":
                rm = json.loads(str(r["metadata"]))
                assert rm["split"] == "test" and rm["seed"] == m["seed"] and rm["T"] == temp
            else:
                assert r["split"] == "test" and r["seed"] == m["seed"]
            np.testing.assert_array_equal(ticks, r["md_step"])
            counts = r["tracked"][sl]
    elif mat != "LJ":
        raise FileNotFoundError(ref)
    return (
        q[sl],
        b[sl],
        counts,
        dict(
            material=mat,
            temperature=temp,
            parent=m["seed"],
            source=p.stem,
            ticks=ticks[sl],
            n_atoms=N,
            unit="tau_LJ" if mat == "LJ" else "ps",
            **clock,
        ),
    )


def save(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("xb") as f:
        np.savez_compressed(f, **values)
    path.with_suffix(".tmp").replace(path)


def observe(p):
    from tools.paired_md.phase import Observation

    dest = ROOT / "groups" / p.name
    if dest.exists():
        return
    q, b, ref, meta = read(p)
    obs = Observation(meta["material"], np.ones(N, np.uint8), component_minimum=2)
    obs.ptm.output_orientation = True
    # Keep identities until 8.4 time units after the onset of a confirmed 10% event.
    # Global phase masses are kept over the entire interval.
    offsets = [0]
    sizes, ids, xy, phase, quat = [], [], [], [], []
    age = np.zeros(N, np.int32)
    mass = np.zeros((len(q), 4), np.int32)
    streak = 0
    stop = len(q) - 1
    for t, (x, box) in enumerate(zip(q, b)):
        count, _ = obs(x, box)
        keep = [i for i in obs.components if len(i) >= 4]
        idx = np.concatenate(keep) if keep else np.empty(0, np.int32)
        assert count == len(idx)
        if ref is not None and count != ref[t]:
            raise ValueError((p, t, count, ref[t]))
        active = np.zeros(N, bool)
        active[idx] = True
        age = (age + 1) * active
        mass[t] = [
            sum(len(i) for i in obs.components if len(i) < 4),
            count,
            sum(len(i) for i in keep if len(i) >= 30),
            int((age >= 5).sum()),
        ]
        if t >= 17:
            streak = streak + 1 if count >= 0.1 * N else 0
            if streak == 5:
                stop = min(stop, t + 80)
        if t <= stop:
            sizes.extend(len(i) for i in keep)
            offsets.append(len(sizes))
            if len(idx):
                ids.append(idx)
                xy.append((x[idx] / box) % 1)
                phase.append(np.asarray(obs.data.particles["Structure Type"])[idx])
                quat.append(np.asarray(obs.data.particles["Orientation"])[idx])

    def pack(a, shape, dtype):
        return np.concatenate(a).astype(dtype) if a else np.empty(shape, dtype)

    save(
        dest,
        **meta,
        mass=mass,
        offsets=offsets,
        size=np.asarray(sizes, np.int16),
        ids=pack(ids, 0, np.uint16),
        xyz=pack(xy, (0, 3), np.float32),
        phase=pack(phase, 0, np.uint8),
        quat=pack(quat, (0, 4), np.float32),
        checked=ref is not None,
    )
    print("GROUPS", p.stem, len(sizes), sum(sizes), flush=True)


if __name__ == "__main__":
    files = paths(sys.argv[1])
    for arg in sys.argv[2:]:
        observe(files[int(arg)])
