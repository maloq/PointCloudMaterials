"""One additional MD endpoint per development melt. Use only for validation."""

import json
import os
from pathlib import Path

import numpy as np
from fibwm import timing
from fibwm.data import check_clock
from fibwm.fields import estimate_r0, grid
from tools.dynamics.panel import field
from tools.information.atoms import RAW
from tools.paired_md.lj import validate_clock, START


def endpoint(z):
    mat = str(z["material"])
    lj = mat == "LJ"
    folder = RAW / ("lj_spheres_010tau/test" if lj else "thermal_ttt_shape_010ps/" + mat)
    with np.load(folder / (str(z["source"]) + ".npz")) as a:
        meta = json.loads(str(a["metadata"]))
        assert meta["seed"] == int(z["parent"]) and meta.get("split", "test") == "test"
        start = START if lj else 200
        span = slice(start, start + 337)
        if lj:
            validate_clock(a["md_step"], a["time_tau"])
            q = a["positions_sigma"][span]
            b = np.broadcast_to(a["box_sigma"], (337, 3))
        else:
            check_clock(a["md_step"], z["md_step_ps"])
            q = a["positions_A"][span]
            b = a["box_A"][span].astype(float)
        ticks = a["md_step"][span]
        np.testing.assert_array_equal(ticks, z["ticks"][:337])
    assert len(q) == len(b) == len(ticks) == 337
    np.testing.assert_array_equal(q[16], z["positions"][16])
    r = estimate_r0(q[16], b[16])
    side, pitch = grid(b[16], r)
    assert side == 8
    return dict(
        parent=int(z["parent"]),
        pitch=pitch,
        ticks=ticks,
        check80=field(q, b, r, side, 96),
        endpoint=field(q, b, r, side, 336),
        **timing(16, 320, unit="tau" if lj else "ps"),
    )


if __name__ == "__main__":
    scratch = Path(os.environ["TRANSIT"])
    dest = scratch / "dev320"
    dest.mkdir(exist_ok=True)
    count = 0
    for folder in (Path("../flanks_v1/fate/audit"), scratch / "fate/lj_audit"):
        for p in sorted(folder.glob("*.npz")):
            with np.load(p) as z:
                if z["blind"] or len(z["check_q"]) != 80:
                    continue
                np.savez(dest / p.name, **endpoint(z))
                count += 1
                print(count, p.name, flush=True)
    assert count == 112
