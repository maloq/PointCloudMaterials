"""Audit only. Fractional phase weights never enter training or free simulation."""

import sys
import time
from pathlib import Path
import numpy as np
from fibwm.fields import partition, weights
from tools.fate.atoms import save, N
from tools.dynamics.precursor import markers
from tools.information.atoms import OUT


def initial(p):
    from tools.paired_md.phase import Observation

    with np.load(p) as z:
        mat = str(z["material"])
        x, b = z["positions"][-1].astype(float), z["box"][-1].astype(float)
        obs = Observation(mat, np.ones(N, np.uint8))
        obs(x, b)
        st = np.asarray(obs.data.particles["Structure Type"])
        x = np.mod(x, b)
        liquid = st == 0
        prop, _ = markers(x, b, 3.2 if mat == "Ni" else 3.70, liquid)
        pre = prop["pre"]
        phase = np.stack([liquid & ~pre, pre, np.isin(st, [1, 2, 3])], 1)
        w = partition(weights(x, b, 8))
        save(
            Path("fate/phase0") / p.name,
            parent=int(z["parent"]),
            phase=(w @ phase.astype(float)).astype(np.float32),
        )


if __name__ == "__main__":
    for i in range(120):
        files = sorted(OUT.glob("*.npz"))
        if len(files) == 264:
            break
        time.sleep(10)
    assert len(files) == 264
    for p in files[int(sys.argv[1]) :: int(sys.argv[2])]:
        initial(p)
