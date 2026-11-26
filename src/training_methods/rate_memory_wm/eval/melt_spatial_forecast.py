"""Generate an entire spatial chronology from the independent launch restart alone."""

import argparse
import hashlib

import h5py
import numpy as np
import torch

from src.runtime.config import load_config
from ..melt_latent_only import posterior
from ..melt_spatial_cache import source
from ..melt_spatial_diffusion import (
    Denoiser,
    model_config,
    generate,
    encode,
    decode,
    draw,
)
from ..melt_spatial_readout import load_readout
from ..melt_transition import invariants, load_parent, sha


@torch.no_grad()
def forecast(cfg, arm, shard, offset=0, forward=encode, inverse=decode, sampler=draw):
    spec, root, tech, levels = model_config(cfg, arm)
    model_path = tech / "final.pt"
    if sha(model_path) != load_config(tech / "fit.json")["sha256"]:
        raise ValueError("Spatial transition checkpoint fingerprint mismatch")
    ck = torch.load(model_path, map_location="cuda", weights_only=False)
    net = (
        Denoiser(cfg["width"], levels)
        .cuda()
        .eval()
        .to(memory_format=torch.channels_last_3d)
    )
    net.load_state_dict(ck["ema"])
    book = load_config(
        "configs/training/rmwm_lj3d_frozen_transition.yaml", resolve_tokens=True
    )
    if {r[2] for r in ck["sources"]} != {book["parent_sha256"]}:
        raise ValueError("Forecast representation differs from training")
    encoder = load_parent(book)
    head = load_readout(root / "technical")
    # Load only the initial restart. Its native positions are quantized exactly as the encoder training inputs.
    launch = source(shard).parent / "launch_state.npz"
    if offset:
        with h5py.File(source(shard)) as observations:
            # Exactly one observed pose for this separate conditional trajectory.
            raw = observations["positions"][offset]
    else:
        with np.load(launch) as init:
            raw = init["positions"].astype(np.float16)
    xyz = torch.as_tensor(raw, device="cuda").float()
    density = load_config(launch.parent / "recipe.json")["generator"]["rho_star"]
    box = float(np.float32((xyz.shape[1] / density) ** (1 / 3)))
    initial = (
        invariants(posterior(encoder, xyz, box))
        .transpose(1, 2)
        .reshape(len(xyz), 16, 8, 8, 8)
        .half()
    )
    stem = shard + (f"-offset{offset}" if offset else "")
    dst = tech / "forecasts" / (stem + ".h5")
    dst.parent.mkdir(exist_ok=True, parents=True)
    tmp = dst.with_suffix(".partial.h5")
    with h5py.File(tmp, "w") as f:
        n = cfg["draws"]
        t = 33 if offset else 300
        save_frames = np.unique(np.r_[np.arange(0, t, 16), t - 1])
        f.attrs.update(
            launch_restart_sha256=sha(launch),
            input_pose_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
            observation_frame=offset,
            encoder_sha256=book["parent_sha256"],
            model_sha256=sha(model_path),
            readout_sha256=sha(root / "technical/readout/readout.pt"),
            arm=arm,
            shard=shard,
        )
        f["initial_z"] = initial.cpu().numpy()
        f["time"] = np.arange(t) * 0.4
        f["saved_latent_frames"] = save_frames
        fields = f.create_dataset(
            "fields",
            (len(xyz), n, t, 3, 8, 8, 8),
            dtype="f2",
            chunks=(1, 1, 8, 3, 8, 8, 8),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )
        zsave = f.create_dataset(
            "sampled_z",
            (len(xyz), n, len(save_frames), 16, 8, 8, 8),
            dtype="f2",
            chunks=(1, 1, 1, 16, 8, 8, 8),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )
        for p, frame in enumerate(initial):
            torch.manual_seed(
                spec["seed"]
                + 10000
                + 1000 * int(shard.rsplit("-", 1)[1])
                + p
                + 100000 * offset
            )
            start = forward(frame.expand(n, -1, -1, -1, -1), ck["transform"])
            local, global_ = generate(
                net, start, levels, t, cfg["sampling_steps"], sampler
            )
            z = inverse(local.flatten(0, 1), global_.flatten(0, 1), ck["transform"])
            torch.testing.assert_close(
                z.reshape(n, t, 16, 8, 8, 8)[:, 0],
                frame.expand(n, -1, -1, -1, -1).float(),
                atol=2e-4,
                rtol=0.003,
            )
            pred = torch.cat([head(v) for v in z.split(64)]).reshape(n, t, 3, 8, 8, 8)
            if not torch.isfinite(z).all() or not torch.isfinite(pred.half()).all():
                raise ValueError(f"Nonfinite {arm} forecast in {shard}/{p}")
            fields[p] = pred.half().cpu().numpy()
            zsave[p] = z.reshape(n, t, 16, 8, 8, 8)[:, save_frames].half().cpu().numpy()
            f.flush()
            print(arm, shard, p, flush=True)
    tmp.replace(dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--offset", type=int, choices=(0, 100, 200), default=0)
    ap.add_argument(
        "--config", default="configs/training/rmwm_lj3d_spatial_diffusion.yaml"
    )
    a = ap.parse_args()
    forecast(load_config(a.config, resolve_tokens=True), a.arm, a.shard, a.offset)
