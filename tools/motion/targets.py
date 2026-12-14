"""Future PTM counts for evaluation only. Never consumed by training."""

from pathlib import Path
import numpy as np
import os
from fibwm.data import check_clock
from tools.paired_md.lj import validate_clock, START
from tools.information.atoms import RAW

scratch = Path(os.environ["TRANSIT"])


def counts(z, source, kind):
    ticks = z["ticks"]
    if kind == "LJ":
        with np.load(Path("lj_data/truth/test") / (source + ".npz")) as data:
            validate_clock(data["md_step"], data["time_tau"])
            np.testing.assert_array_equal(ticks, data["md_step"][START:])
            assert data["seed"] == z["parent"]
            return data["tracked"][START:]
    check_clock(ticks, z["md_step_ps"])
    if not z["blind"]:
        with np.load(Path("fate/groups") / (source + ".npz")) as data:
            assert data["parent"] == z["parent"]
            np.testing.assert_array_equal(ticks, data["ticks"])
            return data["mass"][:, 1]
    path = Path("edge_data/raw/slope_metal") / f"{int(z['parent'])}.npz"
    if path.exists():
        with np.load(path) as data:
            assert data["seed"] == z["parent"]
            np.testing.assert_array_equal(ticks, data["ticks"][: len(ticks)])
            return np.r_[data["history_tracked"], data["tracked"]]
    from tools.paired_md.phase import Observation

    print("Recovering from complete MD", source, flush=True)
    with np.load(RAW / "thermal_ttt_slopes_010ps" / kind / (source + ".npz")) as raw:
        check_clock(raw["md_step"], z["md_step_ps"])
        np.testing.assert_array_equal(raw["md_step"][200 : 200 + len(ticks)], ticks)
        obs = Observation(kind, np.ones(2048, dtype=np.uint8))
        return np.asarray(
            [obs(q, b)[0] for q, b in zip(raw["positions_A"][200:1177], raw["box_A"][200:1177])]
        )


def main():
    parents = {}
    for folder in (Path("fate/audit"), scratch / "fate/lj_audit"):
        for p in sorted(folder.glob("*.npz")):
            with np.load(p) as z:
                m = str(z["material"])
                a = counts(z, str(z["source"]), m)[: 617 if m == "LJ" else 977]
                assert (
                    len(a) == (617 if m == "LJ" else 977)
                    and np.isfinite(a).all()
                    and (a >= 0).all()
                    and (a <= 2048).all()
                )
                assert p.stem not in parents and p.stem == str(z["parent"])
                parents[p.stem] = a.astype(np.int16)
    assert len(parents) == 584
    path = scratch / "motion_truth.npz"
    with path.with_suffix(".tmp").open("xb") as f:
        np.savez_compressed(f, **parents)
    path.with_suffix(".tmp").replace(path)
    print("READY", len(parents))


if __name__ == "__main__":
    main()
