"""Cache only the past for the external order probes. Atomic masks stay separate."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from fibwm.data import load, check_clock
from tools.dynamics.precursor import OUT
from tools.dynamics.panel import field
from tools.fate.atoms import save


CACHE = Path("dynamics/prepared")


def prepare(path):
    with np.load(path) as z:
        parent = int(z["parent"])
        check_clock(z["ticks"], z["md_step_ps"])
        (prefix,) = Path("edge_data/prefix").glob(f"*/{parent}.npz")
        x, a, t = load(prefix)
        assert a["split"] == "test" and a["seed"] == parent and a["forecast_steps"] == 0
        np.testing.assert_array_equal(t[0], z["ticks"][:17])
        np.testing.assert_allclose([a["pitch_r0"], a["r0_A"]], [z["pitch"], z["r0"]], rtol=1.0e-5)
        dest = CACHE / path.name
        if dest.exists():
            return
        attrs = dict(
            start=x[0],
            pitch=z["pitch"],
            parent=parent,
            material=z["material"],
            temperature=z["temperature"],
        )
        marks = json.loads(str(z["marks"]))
        for key in ("lead", "core"):
            if key in marks:
                q, b = z[key + "_q"], z[key + "_b"]
                assert len(q) == len(b) == 17 and marks[key] >= 16
                attrs[key] = np.stack(
                    [field(q, b, float(z["r0"]), int(z["side"]), k) for k in range(1, 17)]
                )
        for k in ("start", "lead", "core"):
            if k in attrs:
                assert attrs[k].shape == (16, 512, 2, 44) and np.isfinite(attrs[k]).all()
        save(dest, **attrs)


if __name__ == "__main__":
    files = sorted(OUT.glob("*.npz"))
    assert len(files) == 160
    CACHE.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(prepare, files))
    print("END", flush=True)
