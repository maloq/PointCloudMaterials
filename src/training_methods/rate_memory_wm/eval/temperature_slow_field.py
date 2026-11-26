"""Apply the fixed spatial slow-state process to real post-switch structures."""

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import REPO
from ..melt_latent_only import posterior
from ..melt_slow_field import RECIPE, SlowKinetics, load_fit, paths, simulate, slow
from ..melt_spatial_readout import SpatialReadout
from ..melt_transition import invariants, load_parent, sha
from .melt_component_fields import first_passage, grid_overlap
from .melt_voxel_component import connected_fields

PROTOCOL = REPO / "configs/analysis/lj_temperature_slow_field_20261126.yaml"
ENCODER = REPO / "configs/training/rmwm_lj3d_frozen_transition.yaml"


def setup():
    study = load_config(PROTOCOL, resolve_tokens=True)
    bundle = REPO / study["output"]
    if sha(bundle / "technical/frozen.yaml") != sha(PROTOCOL):
        raise ValueError("Slow-field temperature intervention protocol changed")
    return study, bundle


def pose_hash(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def launch_positions(study, temperature, shard):
    if temperature == "t055":
        file = Path(study["base_md"]) / shard / "history.h5"
        with h5py.File(file) as h:
            xyz = h["positions"][100]
    else:
        folder = Path(study["native"][temperature]) / shard / "draw-00"
        file = folder / "context_state.npz"
        with np.load(file) as f:
            np.testing.assert_array_equal(f["frame"], [100, 200])
            xyz = f["positions"][0].astype(np.float16)
        with h5py.File(folder / "history.h5") as h:
            np.testing.assert_array_equal(xyz, h["positions"][100])
    return file, xyz


@torch.inference_mode()
def forecast(temperature, shard):
    study, bundle = setup()
    spec = load_config(RECIPE, resolve_tokens=True)
    _, original = paths(spec)
    ck, fit = load_fit(spec)
    book = load_config(ENCODER, resolve_tokens=True)
    readout = original / "readout/readout.pt"
    if (fit["sha256"], sha(readout), book["parent_sha256"]) != tuple(
        study[f"{k}_sha256"] for k in ("model", "readout", "encoder")
    ):
        raise ValueError("Frozen checkpoint identity changed")
    net = SlowKinetics(spec).cuda().eval()
    net.load_state_dict(ck["ema"])
    head = SpatialReadout(spec["width"], spec["channels"]).cuda().eval()
    head.load_state_dict(torch.load(readout, map_location="cuda", weights_only=True))
    enc = load_parent(book)
    file, xyz = launch_positions(study, temperature, shard)
    base = Path(study["base_md"]) / shard
    density = load_config(base / "recipe.json")["generator"]["rho_star"]
    side = float(np.float32((xyz.shape[1] / density) ** (1 / 3)))
    z = (
        invariants(posterior(enc, torch.as_tensor(xyz, device="cuda").float(), side))
        .transpose(-2, -1)
        .reshape(-1, 16, 8, 8, 8)
        .half()
    )
    start = slow(z, ck["representation"])
    n = study["frames"] - 100
    draws = study["draws"]
    onset = np.empty((len(xyz), draws), "i2")
    masses = np.empty((*onset.shape, n), "f4")
    for p, x in enumerate(start):
        torch.manual_seed(spec["seed"] + 10000 * int(shard[-2:]) + 100000000 + p + 77)
        states = simulate(net, x.expand(draws, -1, -1, -1, -1), n, ck["stats"], spec)
        decoded = torch.cat([head(block) for block in states.flatten(0, 1).split(128)])
        if not torch.isfinite(decoded.half()).all():
            raise ValueError(f"Nonfinite field at {shard}/{p}")
        for j, pred in enumerate(
            decoded.half().cpu().numpy().reshape(draws, n, 3, 8, 8, 8)
        ):
            field = connected_fields(pred)
            masses[p, j] = field[:, 0].sum((1, 2, 3))
            onset[p, j] = first_passage(
                masses[p, j], grid_overlap(field[:, 2].reshape(n, 512))
            )
    path = bundle / "technical/forecasts" / f"{temperature}-{shard}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp,
        first=onset,
        mass=masses,
        initial_z=z.cpu().numpy(),
        time=np.arange(n) * 0.4,
    )
    tmp.replace(path)
    receipt = dict(
        sha256=sha(path),
        input=str(file),
        input_pose_sha256=pose_hash(xyz),
        primary_frame=100,
        input_file_sha256=sha(file),
        base_launch_sha256=sha(base / "launch_state.npz"),
        recipe_sha256=sha(PROTOCOL),
        implementation_sha256=sha(__file__),
        cuda_device=torch.cuda.get_device_name(),
        model_sha256=fit["sha256"],
    )
    if temperature == "t055":
        stem = f"prospect-{shard[-2:]}-offset100.h5"
        with h5py.File(original / "forecasts" / stem) as h:
            if h.attrs["input_pose_sha256"] != pose_hash(xyz):
                raise ValueError("Historical t=40 launch pose changed")
            dz = abs(h["initial_z"][:].astype("f4") - z.float().cpu().numpy())
            receipt["archived_encoding_mean_absolute_difference"] = float(dz.mean())
            receipt["archived_encoding_max_absolute_difference"] = float(dz.max())
    save_json(path.with_suffix(".json"), receipt)
    print(f"{temperature}/{shard} complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--temperature", choices=("t050", "t055", "t060"), required=True
    )
    parser.add_argument("--shard", required=True)
    args = parser.parse_args()
    forecast(args.temperature, args.shard)
