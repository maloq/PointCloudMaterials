"""Separate reduced-time cohort. Split by entire temperatures and by melt."""

import sys
import os
from pathlib import Path
import numpy as np
from tools.paired_md.lj import validate_clock, START, ORIGIN, END, STRIDE, MELT
from tools.fate.atoms import save, N, LJ_KEYS
from tools.information.atoms import track, RAW, SIZES
from tools.dynamics.precursor import markers
from fibwm.fields import partition, weights

TEST = (10, 60, 180, 300, 415, 535, 640, 750)
TRAIN = (20, 120, 240, 360, 475, 595)
OUT = Path(os.environ.get("IB_OUT", "fate/lj_audit"))


def files():
    pool = RAW / "lj_spheres_010tau" / "test"
    assert not set(TEST) & set(LJ_KEYS)
    items = []
    for k in LJ_KEYS + TEST:
        x = sorted(pool.glob(f"lj2048-T{k:03d}-p*.npz"))
        assert len(x) == 24
        items.extend((p, k in TEST, i) for i, p in enumerate(x[: 16 if k in TEST else 24]))
    return items


def extract(path, blind, index):
    from tools.paired_md.phase import Observation
    import json

    with np.load(path) as a:
        m = json.loads(str(a["metadata"]))
        assert m["split"] == "test" and m["origin"] == ORIGIN
        dest = OUT / f"{m['seed']}.npz"
        if dest.exists():
            return
        validate_clock(a["md_step"], a["time_tau"])
        np.testing.assert_array_equal(a["atom_id"], np.arange(1, N + 1))
        q = a["positions_sigma"][START : END + 1]
        v = a["velocities_sigma_per_tau"][START : ORIGIN + 1]
        b = np.broadcast_to(a["box_sigma"], (len(q), 3))
        ticks = a["md_step"][START : END + 1]
        times = a["time_tau"][START : END + 1]
    with np.load(Path("lj_data/truth/test") / path.name) as z:
        assert z["seed"] == m["seed"]
        np.testing.assert_array_equal(ticks, z["md_step"][START:])
        sizes = z["largest"][START:].copy()
    assert len(q) == 617 and len(v) == 17 and np.isfinite(v).all() and np.isfinite(q).all()
    # A track >=8 cannot start outside a run of five windows with largest >=8.
    keep = (
        np.convolve(
            np.all(np.lib.stride_tricks.sliding_window_view(sizes, 5) >= 8, axis=1),
            np.ones(5),
            "full",
        )
        > 0
    )
    keep[16] = True
    events, max0 = track(q, b, "LJ", np.where(keep, sizes, 0))
    targets = {}
    for k in SIZES:
        t, ids = events.get(k, (-1, np.array([], dtype=int)))
        targets[f"event{k}"] = t
        targets[f"xyz{k}"] = (q[t, ids].astype(float) / b[t]) % 1.0
        targets[f"ids{k}"] = ids
    obs = Observation("LJ", np.ones(N, np.uint8))
    x = np.mod(q[16].astype(float), b[16])
    obs(x, b[16])
    st = np.asarray(obs.data.particles["Structure Type"])
    pre = markers(x, b[16], 1.4, st == 0)[0]["pre"]
    phase = np.stack([(st == 0) & ~pre, pre, np.isin(st, [1, 2, 3])], 1)
    w = partition(weights(x, b[16], 8))
    save(
        dest,
        positions=q[:17],
        velocities=v,
        box=b[:17],
        ticks=ticks,
        time_tau=times,
        material="LJ",
        parent=m["seed"],
        temperature=m["T_star"],
        source=path.stem,
        rep=m["rep"],
        blind=blind,
        phase=(w @ phase.astype(float)).astype(np.float32),
        max0=max0,
        origin_time_tau=ORIGIN * 0.1,
        check_q=q[17:97] if index < 4 else q[:0],
        check_b=b[17:97] if index < 4 else b[:0],
        history_fields=16,
        history_tau=1.6,
        forecast_steps=600,
        forecast_tau=60.0,
        step_tau=0.1,
        **targets,
    )
    print("READY", dest.name, events.get(30, (-1,))[0], flush=True)


def training():
    # Preserve the original separate train split. No held-out temperatures enter fitting.
    from shutil import copyfile

    dest = OUT.parent / "lj_sources"
    dest.mkdir(exist_ok=True, parents=True)
    for k in TRAIN:
        for i in [1, 3, 7]:
            p = Path("lj_data/inputs/train") / f"lj2048-T{k:03d}-p{i:02d}.npz"
            with np.load(p) as z:
                np.testing.assert_array_equal(
                    z["md_step"], MELT + np.arange(START, END + 1) * STRIDE
                )
                assert z["split"] == "train" and z["side"] == 8 and z["step_tau"] == 0.1
            if not (dest / p.name).exists():
                copyfile(p, dest / p.name)
    print("SOURCES", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "sources":
        training()
    else:
        items = files()
        for i in sys.argv[1:]:
            extract(*items[int(i)])
