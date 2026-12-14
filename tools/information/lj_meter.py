"""Train-only LJ mass labels, in the same spherical convention as both metal meters."""

import json
import sys
import numpy as np
from tools.information.lj import RAW, OUT, START, END, validate_clock
from tools.fate.atoms import save, N
from ttt.observations import masses, CATEGORIES


def run(p):
    from tools.paired_md.phase import Observation

    dest = OUT.parent / "lj_meter" / p.name
    if dest.exists():
        return
    with np.load(RAW / "lj_spheres_010tau/train" / p.name) as z, np.load(p) as data:
        validate_clock(z["md_step"], z["time_tau"])
        meta = json.loads(str(z["metadata"]))
        assert meta["split"] == "train" and meta["seed"] == data["seed"]
        np.testing.assert_array_equal(z["md_step"][START:], data["md_step"])
        q, b = z["positions_sigma"], z["box_sigma"]
        obs = Observation("LJ", np.ones(N, np.uint8), component_minimum=2)
        age = np.zeros(N, int)
        out = []
        for t in range(START - 3, END + 1):
            count, _ = obs(q[t], b)
            m = masses(q[t], b, obs.components, age, 8)
            np.testing.assert_allclose(m[:, 1].sum(dtype=float), count, atol=2.0e-5)
            if t > START:
                out.append(m)
        save(
            dest,
            mass=np.asarray(out),
            seed=meta["seed"],
            ticks=data["md_step"],
            categories=CATEGORIES,
        )
    print("METER", p, flush=True)


if __name__ == "__main__":
    files = sorted((OUT.parent / "lj_sources").glob("*.npz"))
    assert len(files) == 18
    for i in sys.argv[1:]:
        run(files[int(i)])
