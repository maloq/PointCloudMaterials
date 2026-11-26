"""Launch, autonomously sample, and independently audit the frozen spatial slow-state process."""

import argparse
import hashlib
import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from ..melt_latent_only import posterior
from ..melt_slow_field import RECIPE, SlowKinetics, load_fit, paths, simulate, slow
from ..melt_spatial_cache import source
from ..melt_spatial_readout import SpatialReadout
from ..melt_transition import invariants, load_parent, sha
from .melt_spatial_probe import evaluate_readout


@torch.no_grad()
def evaluate(cfg, shard):
    _, out = paths(cfg)
    ck, fit = load_fit(cfg)
    mdsource = source(shard)
    launch = mdsource.parent / "launch_state.npz"
    net = SlowKinetics(cfg).cuda().eval()
    net.load_state_dict(ck["ema"])
    directory = out / "readout"
    rec = load_config(directory / "fit.json")
    if (
        sha(directory / "readout.pt") != rec["sha256"]
        or rec["representation_sha256"] != fit["sha256"]
    ):
        raise ValueError("Slow field and readout checkpoints do not agree")
    head = SpatialReadout(cfg["width"], cfg["channels"]).cuda().eval()
    head.load_state_dict(
        torch.load(directory / "readout.pt", map_location="cuda", weights_only=True)
    )
    rep = ck["representation"]
    stats = ck["stats"]
    book = load_config(
        "configs/training/rmwm_lj3d_frozen_transition.yaml", resolve_tokens=True
    )
    if rep["axes"].shape[1] != cfg["channels"] or {r[2] for r in ck["sources"]} != {
        book["parent_sha256"]
    }:
        raise ValueError("Unexpected launch representation")
    enc = load_parent(book)
    density = load_config(launch.parent / "recipe.json")["generator"]["rho_star"]
    for offset, length in ((0, 300), (100, 33), (200, 33)):
        if offset:
            with h5py.File(mdsource) as f:
                xyz = f["positions"][offset]
        else:
            with np.load(launch) as f:
                xyz = f["positions"].astype(np.float16)
        box = float(np.float32((xyz.shape[1] / density) ** (1 / 3)))
        frozen = (
            invariants(posterior(enc, torch.as_tensor(xyz, device="cuda").float(), box))
            .transpose(-2, -1)
            .reshape(-1, 16, 8, 8, 8)
            .half()
        )
        initial = slow(frozen, rep)
        stem = shard + (f"-offset{offset}" if offset else "")
        target = out / "forecasts" / f"{stem}.h5"
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(".partial.h5")
        draws = cfg["draws"]
        with h5py.File(pending, "w") as dst:
            dst.attrs.update(
                arm="slow-field",
                shard=shard,
                model_sha256=fit["sha256"],
                encoder_sha256=book["parent_sha256"],
                readout_sha256=rec["sha256"],
                launch_restart_sha256=sha(launch),
                observation_frame=offset,
                input_pose_sha256=hashlib.sha256(xyz.tobytes()).hexdigest(),
            )
            dst["time"] = np.arange(length) * 0.4
            frames = np.unique(np.r_[np.arange(0, length, 16), length - 1])
            dst["saved_latent_frames"] = frames
            fields = dst.create_dataset(
                "fields",
                (len(xyz), draws, length, 3, 8, 8, 8),
                dtype="f2",
                chunks=(1, 1, 8, 3, 8, 8, 8),
                compression="gzip",
                compression_opts=1,
                shuffle=True,
            )
            zsave = dst.create_dataset(
                "sampled_slow",
                (len(xyz), draws, len(frames), cfg["channels"], 8, 8, 8),
                dtype="f2",
                chunks=(1, 1, 1, cfg["channels"], 8, 8, 8),
                compression="gzip",
                compression_opts=1,
                shuffle=True,
            )
            dst["initial_z"] = frozen.cpu().numpy()
            for p, x in enumerate(initial):
                torch.manual_seed(
                    cfg["seed"]
                    + 10000 * int(shard.rsplit("-", 1)[1])
                    + 1000000 * offset
                    + p
                    + 77
                )
                sequence = simulate(
                    net, x.expand(draws, -1, -1, -1, -1), length, stats, cfg
                )
                pred = torch.cat(
                    [head(v) for v in sequence.flatten(0, 1).split(128)]
                ).reshape(draws, length, 3, 8, 8, 8)
                if (
                    not torch.isfinite(sequence).all()
                    or not torch.isfinite(pred.half()).all()
                ):
                    raise ValueError(
                        f"Nonfinite slow forecast for {shard}/{offset}/{p}"
                    )
                fields[p] = pred.half().cpu().numpy()
                zsave[p] = sequence[:, frames].half().cpu().numpy()
        pending.replace(target)
        print(shard, offset, "complete", flush=True)
    evaluate_readout(shard, lambda z: head(slow(z, rep)), rec, directory / "heldout")


def report(cfg):
    _, out = paths(cfg)
    rows = [
        r
        for s in cfg["test"]
        for r in load_config(out / "readout/heldout" / f"{s}.json")["rows"]
    ]
    first = np.array([row["native_first"] for row in rows])
    pred = np.array([row["decoded_first"] for row in rows])
    hit = first >= 0
    result = {
        "train_parents": load_config(out / "fit.json")["parents"],
        "test_parents": len(rows),
    }
    for frame in (199, 299):
        y = hit & (first + 5 <= frame)
        p = (pred >= 0) & (pred + 5 <= frame)
        both = y & p
        result[f"{frame * 0.4:.1f}"] = dict(
            tp=int(both.sum()),
            fp=int((~y & p).sum()),
            fn=int((y & ~p).sum()),
            tn=int((~y & ~p).sum()),
            matched_onset_mae=float((abs(pred[both] - first[both]) * 0.4).mean())
            if both.any()
            else None,
        )
    for key in ("connected_mass_mae", "connected_mass_r", "spatial_r"):
        result[key] = np.mean([r[key] for r in rows], axis=0).tolist()
    windows = [r["at_native_birth"] for r in rows if "at_native_birth" in r]
    result["observed_birth_geometry"] = {
        k: float(np.mean([r[k] for r in windows if r[k] is not None]))
        for k in windows[0]
    }
    save_json(out / "readout/heldout-summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    cfg = load_config(RECIPE, resolve_tokens=True)
    if args.report:
        report(cfg)
    else:
        evaluate(cfg, args.shard)
