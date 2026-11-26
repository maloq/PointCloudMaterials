"""Unified encoder factory supporting both plain dicts and Hydra DictConfigs."""
from __future__ import annotations

from typing import Any

from .registry import ENCODERS

_REGISTRY_INITIALIZED = False


def _ensure_registry_loaded() -> None:
    global _REGISTRY_INITIALIZED
    if _REGISTRY_INITIALIZED:
        return
    from . import (  # noqa: F401
        mace_encoder,
        mlp,
        pretrained_mace,
        smooth_density,
        spatial_esen,
        spatial_mace,
    )

    _REGISTRY_INITIALIZED = True


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(obj, resolve=True)
    except Exception:
        return dict(obj)


def build_encoder(cfg: Any):
    """Build an encoder from a dict/DictConfig with `encoder: {name, kwargs}` or `{name, kwargs}`."""
    _ensure_registry_loaded()
    data = _as_dict(cfg)
    enc = data["encoder"] if "encoder" in data else data
    name = enc["name"]
    if name not in ENCODERS:
        raise KeyError(f"Unknown encoder {name!r}. Available: {sorted(ENCODERS)}")
    kwargs = enc.get("kwargs") or {}
    return ENCODERS[name](**kwargs)


def available_encoder_names() -> tuple[str, ...]:
    _ensure_registry_loaded()
    return tuple(sorted(ENCODERS))
