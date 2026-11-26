"""Encoder loading and batched latent extraction from .npz caches or src.md Trajectories."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.models import EncoderAdapter, build_encoder
from src.runtime.paths import resolve_path
from src.training_methods.data import load_dataset_arrays


def load_encoder_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    encoder_cfg: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    """Load an encoder from either a Lightning `.ckpt` or a Pure-PyTorch `.pt` checkpoint."""
    ckpt = torch.load(resolve_path(checkpoint_path), map_location="cpu", weights_only=False)
    if encoder_cfg is None:
        hp = ckpt.get("hyper_parameters") or {}
        if "encoder" in hp:
            encoder_cfg = hp["encoder"]
        else:
            raise ValueError("Provide `encoder_cfg` when checkpoint does not store `hyper_parameters.encoder`.")
    encoder = build_encoder(encoder_cfg)
    raw_sd = ckpt.get("state_dict") or ckpt.get("model") or ckpt
    enc_sd = {}
    for k, v in raw_sd.items():
        if k.startswith("encoder."):
            enc_sd[k[len("encoder.") :]] = v
        elif not any(k.startswith(p) for p in ("vicreg.", "swav.", "factor_vae.", "head.", "decoder.")):
            enc_sd[k] = v
    encoder.load_state_dict(enc_sd, strict=False)
    return encoder.to(device).eval()


@torch.no_grad()
def extract_latents(
    encoder: torch.nn.Module,
    points: np.ndarray,
    *,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Run an encoder over (N, P, 3) or (N, T, P, 3) clouds and collect invariant/equivariant latents."""
    dev = torch.device(device or next(encoder.parameters()).device)
    adapter = EncoderAdapter(encoder.to(dev).eval())
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[:, arr.shape[1] // 2]

    inv_parts: list[np.ndarray] = []
    eq_parts: list[np.ndarray] = []
    for start in range(0, len(arr), int(batch_size)):
        x = torch.as_tensor(arr[start : start + int(batch_size)], device=dev)
        out = adapter.encode(x)
        inv_parts.append(out.invariant.detach().cpu().numpy())
        if out.equivariant is not None:
            eq_parts.append(out.equivariant.detach().cpu().numpy())

    result = {"latents": np.concatenate(inv_parts, axis=0)}
    if eq_parts:
        result["equivariant"] = np.concatenate(eq_parts, axis=0)
    return result


def extract_dataset_latents(
    cfg: dict[str, Any],
    *,
    encoder: torch.nn.Module | None = None,
    arrays: dict[str, np.ndarray] | None = None,
    cache_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load data, run encoder (or reuse cache), and return dict containing `latents` + metadata."""
    if cache_path is not None and Path(cache_path).exists() and not cfg.get("overwrite_cache", False):
        with np.load(cache_path, allow_pickle=False) as cached:
            return {k: np.asarray(cached[k]) for k in cached.files}

    data = dict(arrays) if arrays is not None else load_dataset_arrays(cfg["data"])
    if "latents" in data and encoder is None and not cfg.get("checkpoint") and not cfg.get("encoder"):
        out = data
    else:
        dev = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        if encoder is None:
            if cfg.get("checkpoint"):
                encoder = load_encoder_from_checkpoint(cfg["checkpoint"], encoder_cfg=cfg.get("encoder"), device=dev)
            else:
                encoder = build_encoder(cfg["encoder"]).to(dev).eval()
        extracted = extract_latents(encoder, data["points"], batch_size=int(cfg.get("batch_size", 256)), device=dev)
        out = {**data, **extracted}

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **out)
    return out
