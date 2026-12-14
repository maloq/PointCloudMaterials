"""Independent PTM masks for scoring latent maps, never passed to the simulator."""

from pathlib import Path
import sys
import json
import numpy as np
from scipy.spatial import cKDTree
from tools.dynamics.precursor import OUT, markers
from tools.fate.atoms import ROOT, N, save
from fibwm.fields import partition, weights
from fibwm.data import check_clock


def process(p):
    from tools.paired_md.phase import Observation

    obs = None
    with np.load(p) as z:
        check_clock(z["ticks"], z["md_step_ps"])
        mat = str(z["material"])
        cut = {"Ni": 3.2, "Al": 3.70}[mat]
        out = {"parent": int(z["parent"])}
        for point in ("lead", "core"):
            if point not in json.loads(str(z["marks"])):
                continue
            if obs is None:
                obs = Observation(mat, np.ones(N, np.uint8))
            x, b, ids = (z[point + "_" + k] for k in ("q", "b", "core"))
            x = np.mod(x[-1].astype(float), b[-1])
            b = b[-1]
            obs(x, b)
            liq = np.asarray(obs.data.particles["Structure Type"]) == 0
            labels, _ = markers(x, b, cut, liq)
            w = partition(weights(x, b, int(z["side"])))
            np.testing.assert_allclose(w @ liq.astype(float), z[point + "_mass"][:, 0], atol=1.0e-5)
            if point == "lead":
                target = np.isin(np.arange(N), ids)
                masks = [liq & target, labels["remote"] & target]
            else:
                assert not liq[ids].any()
                rad = cKDTree(x[ids], boxsize=b).query(x)[0] / cut
                near, far = liq & (rad <= 1.0), liq & (rad > 3.0)
                masks = [near, far, near & labels["pre"], far & labels["pre"]]
            out[point] = (w @ np.stack(masks, 1).astype(float)).astype(np.float32)
    save(ROOT / "extra" / p.name, **out)


if __name__ == "__main__":
    files = sorted(Path(OUT).glob("*.npz"))
    assert len(files) == 160
    for i in sys.argv[1:]:
        process(files[int(i)])
