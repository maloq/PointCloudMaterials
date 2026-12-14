"""Build the pooled 70% training view without mutating source files or old experiments."""

import argparse
import json
from pathlib import Path

import numpy as np

from fibwm import data, timing
from tools.liquid import v3_suite as v3

from .split import DEST, split


def make_view(rows, root):
    original = [dict(r, split=r["source_split"]) for r in rows]
    if split(original) != rows:
        raise ValueError("Changed role or identity")
    train = [r for r in rows if r["split"] == "train"]
    root.mkdir(exist_ok=True, parents=True)
    for r in train:
        src = v3.field(r)
        target = root / src.relative_to(v3.P)
        target.parent.mkdir(parents=True, exist_ok=True)
        with np.load(src) as f:
            if (
                f["seed"] != r["parent"]
                or f["split"] != r["source_split"]
                or any(f[k] != v for k, v in timing(16, 960).items())
            ):
                raise ValueError(f"Bad source {src}")
            data.check_clock(f["md_steps"], f["md_step_ps"])
            if r["source_split"] == "train":
                if not target.exists():
                    target.symlink_to(src.resolve())
                if target.resolve() != src.resolve():
                    raise ValueError("Changed source")
            else:
                if target.is_symlink():
                    raise ValueError("Aliased source")
                if not target.exists():
                    tmp = target.with_suffix(".tmp")
                    with tmp.open("wb") as stream:
                        np.savez(
                            stream, **{k: f[k] for k in f.files if k != "split"}, split="train"
                        )
                    tmp.replace(target)
                with np.load(target) as copy:
                    if copy["split"] != "train" or set(copy.files) != set(f.files):
                        raise ValueError(target)
                    for k in f.files:
                        if k != "split":
                            np.testing.assert_array_equal(copy[k], f[k])
    packets = root / "packets"
    if not packets.exists():
        packets.symlink_to((v3.P / "packets").resolve(), target_is_directory=True)
    v3.publish(root / "train.json", train)
    v3.publish(root / "test.json", [r for r in rows if r["split"] == "test"])
    return train


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--arm", choices=[s for s in v3.ARMS if s != "v3_quench96"], default="v3_full96")
    args = p.parse_args()
    base = Path("pooled70")
    train = make_view(json.loads(DEST.read_text()), base)
    print("Train", len(train), "test", len(v3.read(base / "test.json")))
    if args.train:
        v3.P = base
        v3.fit(f"{args.arm}-pooled70-{args.seed}", v3.ARMS[args.arm], args.seed, train)
