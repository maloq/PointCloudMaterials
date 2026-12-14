"""PTM is an external measurement. This module is never imported by fibwm."""

import argparse
from pathlib import Path
import numpy as np
from fibwm.data import load, read_md, check_clock
from fibwm.fields import partition, weights, SUPPORT

CATEGORIES = ("small", "four", "thirty", "persistent")


def masses(pos, box, components, age, side, support=SUPPORT):
    size = np.zeros(len(pos), dtype=int)
    for ids in components:
        size[ids] = len(ids)
    age[:] = (age + 1) * (size >= 4)
    mask = np.stack([(size >= 2) & (size < 4), size >= 4, size >= 30, age >= 5], axis=1)
    active = size >= 2
    p = partition(weights(pos[active], box, side, support=support))
    m = p @ mask[active].astype(float)
    np.testing.assert_allclose(m.sum(0), mask.sum(0), rtol=0, atol=1e-8)
    return m.astype(np.float32)


def observe(md, cache, material, output, support=SUPPORT):
    from tools.paired_md.phase import Observation

    _, a, steps = load(cache)
    if (md["seed"], md["split"], md["source"]) != (a["seed"], a["split"], a["source"]):
        raise ValueError("Wrong MD trajectory")
    check_clock(md["timesteps"], md["md_step_ps"])
    if md["md_step_ps"] != a["md_step_ps"]:
        raise ValueError("Mismatched MD clocks")
    if material not in ("Ni", "Al", "Fe"):
        raise ValueError("This readout uses monatomic metal PTM labels")
    n = a["n_atoms"]
    obs = Observation(material, np.ones(n, np.uint8), component_minimum=2)
    result = []
    for row in steps:
        begin = int(np.searchsorted(md["timesteps"], row[0]))
        np.testing.assert_array_equal(md["timesteps"][begin : begin + len(row)], row)
        # Reconstruct the four preceding observations to label the first field.
        age = np.zeros(n, np.int32)
        window = []
        for k in range(max(0, begin - 3), begin + len(row)):
            pos, box = md["positions"][k], md["box"][k]
            count, _ = obs(pos, box)
            m = masses(pos, box, obs.components, age, a["side"], support)
            if not np.isclose(m[:, 1].sum(dtype=float), count, atol=1e-5):
                raise ValueError("Inconsistent PTM mass")
            if k > begin:
                window.append(m)
        result.append(window)
    out = Path(output)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            mass=np.asarray(result),
            categories=CATEGORIES,
            material=material,
            support=support,
            md_steps=steps,
            **a,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("md")
    p.add_argument("cache")
    p.add_argument("material", choices=["Ni", "Al", "Fe"])
    p.add_argument("-o", required=True)
    args = p.parse_args()
    observe(read_md(args.md), args.cache, args.material, args.o)
