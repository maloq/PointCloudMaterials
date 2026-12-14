"""Full holds, no event-dependent window selection, with a separate blind replicate."""

from pathlib import Path
import sys
import numpy as np
from fibwm.data import load, prepare, read_md
from fibwm import timing


def jobs():
    raw = Path("../../datasets")
    for mat, temps in [
        ("Ni", (750, 950, 1100, 500, 650, 850, 1000, 1050, 1200, 350)),
        ("Al", (360, 450, 600, 240, 520, 700, 850)),
    ]:
        for temp in temps:
            for i in range(6 if mat == "Ni" else 8):
                name = (
                    raw / "ni_ttt_2048_010ps" / f"ni2048-T{temp}-melt{i:02d}.npz"
                    if mat == "Ni"
                    else raw / "thermal_ttt_010ps/Al" / f"Al-rho0.00-T{temp}-p{i:02d}.npz"
                )
                group = (
                    "train"
                    if i < (3 if mat == "Ni" else 4)
                    else "dev"
                    if i < (5 if mat == "Ni" else 6)
                    else "blind"
                )
                pilot = temp in ((750, 950, 1100) if mat == "Ni" else (360, 450, 600)) and i < 3
                yield mat, temp, i, name, group, pilot


def run(job):
    mat, temp, idx, name, group, pilot = job
    md = read_md(name)
    assert (md["split"] == "train") == (group == "train")
    assert len(md["timesteps"]) == (2201 if mat == "Ni" else 1201)
    out = Path("continuous") / group / mat / name.stem
    out.mkdir(parents=True, exist_ok=True)
    file = out / "fields.npz"
    if not file.exists():
        tmp = out / "tmp"
        prepare(md, tmp, start=200, forecast=len(md["positions"]) - 217 if group == "train" else 0)
        tmp.replace(file)
    x, a, t = load(file, training=group == "train")
    if group == "train":
        # A compact bank of anonymous, local rotation invariants per time point.
        # Channels contain all six multiplet magnitudes, on both radii.
        v = x[0].astype(np.float32)
        powers = np.add.reduceat(v[..., 4:] ** 2, [0, 3, 8, 15, 24, 37], axis=-1) ** 0.5
        u = np.concatenate([v[..., :4], powers], -1).reshape(len(v), v.shape[1], 20)
        with (out / "stats.tmp").open("wb") as stream:
            np.savez(stream, **a, md_steps=t, mean=u.mean(1), std=u.std(1))
        (out / "stats.tmp").replace(out / "stats.npz")
        # The evaluation job gets only a prefix, kept separate from the targets.
        prefix = Path("prefix") / group / mat / name.stem / "fields.npz"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if not prefix.exists():
            tmp = prefix.with_suffix(".tmp")
            prepare(md, tmp, start=200, forecast=0)
            initial, _, _ = load(tmp)
            np.testing.assert_array_equal(initial, x[:, :16])
            tmp.replace(prefix)
    else:
        from tools.paired_md.phase import Observation

        n = a["n_atoms"]
        obs = Observation(mat, np.ones(n, np.uint8), component_minimum=2)
        frac = np.array([obs(q, b)[0] / n for q, b in zip(md["positions"][217:], md["box"][217:])])
        with (out / "truth.tmp").open("wb") as stream:
            np.savez(
                stream,
                **timing(16, len(frac)),
                seed=a["seed"],
                ticks=md["timesteps"][216:],
                md_step_ps=md["md_step_ps"],
                fraction=frac,
                material=mat,
                T_K=temp,
                source=a["source"],
            )
        (out / "truth.tmp").replace(out / "truth.npz")
    (out / "complete").touch()
    print(group, mat, temp, idx, a["seed"], flush=True)


if __name__ == "__main__":
    order = sorted(jobs(), key=lambda r: (not r[-1], r[4] != "train", r[4] == "blind", r[2], r[1]))
    run(order[int(sys.argv[1])])
