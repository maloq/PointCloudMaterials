"""Small, fixed, source-only Ni/Al training panel and tests at three volumes."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
from fibwm.data import prepare, read_md
from ttt.observations import observe


def panel():
    raw = Path("../../datasets")
    for mat in ("Ni", "Al"):
        for t in (750, 950, 1100) if mat == "Ni" else (360, 450, 600):
            for idx in (0, 1, 2, 3, 4) if mat == "Ni" else (0, 1, 2, 4, 5):
                name = (
                    raw / "ni_ttt_2048_010ps" / f"ni2048-T{t}-melt{idx:02d}.npz"
                    if mat == "Ni"
                    else raw / "thermal_ttt_010ps/Al" / f"Al-rho0.00-T{t}-p{idx:02d}.npz"
                )
                yield mat, name, (2, 80) if idx < 3 else (1, 160)
        for n in (6912, 16384):
            src = Path("../ttt_spatial_v1/memory/size")
            yield mat, sorted(src.glob(f"{mat}_*_{n}_*.npz"))[0], (1, 16)


def build(job):
    mat, path, (nw, steps) = job
    md = read_md(path)
    assert (md["split"] == "train") == bool(nw == 2)
    dest = Path("panel") / mat / md["split"] / path.stem
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete").exists():
        return
    for i, name in enumerate(("fields", "labels")):
        target = dest / (name + ".npz")
        if not target.exists():
            tmp = dest / (name + f".{os.getpid()}.tmp")
            if i == 0:
                prepare(md, tmp, start=200, windows=nw, forecast=steps)
            else:
                observe(md, dest / "fields.npz", mat, tmp)
            tmp.replace(target)
    (dest / "complete").touch()
    print(dest, steps, nw, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        list(pool.map(build, panel()))
    print("complete", len(list(panel())))
