"""Reproject the same 18 training melts, now including every intermediate frame."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from fibwm.data import prepare, read_md, load


def build(path):
    part = next(Path("panel").glob(f"*/train/{path.stem}/fields.npz"))
    target = Path("dense") / part.relative_to("panel")
    if target.exists():
        return
    md = read_md(path)
    assert md["split"] == "train"
    tmp = target.with_suffix(".tmp")
    prepare(md, tmp, start=200, forecast=len(md["positions"]) - 217)
    x, a, t = load(tmp, training=True)
    y, b, u = load(part, training=True)
    assert all(
        a[k] == b[k] for k in ("side", "seed", "source", "pitch_r0", "r0_A", "history_fields")
    )
    np.testing.assert_array_equal(t[0, : u.shape[1]], u[0])
    np.testing.assert_array_equal(t[0, -u.shape[1] :], u[1])
    np.testing.assert_array_equal(x[0, : y.shape[1]], y[0])
    np.testing.assert_array_equal(x[0, -y.shape[1] :], y[1])
    tmp.replace(target)
    print(target, x.shape, flush=True)


if __name__ == "__main__":
    paths = sorted(Path("raw18").glob("*.npz"))
    assert len(paths) == 18
    with ProcessPoolExecutor(18) as pool:
        list(pool.map(build, paths))
