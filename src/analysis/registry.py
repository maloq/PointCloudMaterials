"""Extensible analysis task registry and config-driven pipeline runner."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path

from .clustering import cluster_profiles, clustering_metrics, fit_clustering, representative_samples
from .extract import extract_dataset_latents, load_encoder_from_checkpoint
from .plots import compute_projection, plot_embedding, plot_latent_diagnostics
from .probing import (
    block_regression_metrics,
    evaluate_equivariance,
    latent_statistics,
    linear_classification_probe,
    ridge_probe,
)

AnalysisFn = Callable[[dict[str, Any], dict[str, Any], Path], dict[str, Any]]
ANALYSES: dict[str, AnalysisFn] = {}


def register_analysis(name: str):
    def wrap(fn: AnalysisFn) -> AnalysisFn:
        ANALYSES[name] = fn
        return fn

    return wrap


@register_analysis("latent_stats")
def _run_latent_stats(state: dict[str, Any], cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    stats = latent_statistics(
        state["latents"],
        labels=state.get("labels"),
        max_distance_samples=int(cfg.get("max_distance_samples", 2000)),
        seed=int(cfg.get("seed", 0)),
    )
    if cfg.get("plot", True):
        plot_latent_diagnostics(state["latents"], stats, out_dir / "latent_diagnostics.png")
    return stats


@register_analysis("equivariance")
def _run_equivariance(state: dict[str, Any], cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    return evaluate_equivariance(
        state["encoder"],
        state["points"],
        num_rotations=int(cfg.get("num_rotations", 8)),
        max_samples=int(cfg.get("max_samples", 128)),
        seed=int(cfg.get("seed", 0)),
    )


@register_analysis("clustering")
def _run_clustering(state: dict[str, Any], cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    latents = state["latents"]
    k_values = cfg.get("k_values", [6])
    method = str(cfg.get("method", "kmeans"))
    results: dict[str, Any] = {}
    for k in k_values:
        assignments, _ = fit_clustering(
            latents,
            method=method,
            k=int(k),
            l2_normalize=bool(cfg.get("l2_normalize", False)),
            standardize=bool(cfg.get("standardize", False)),
            pca_components=cfg.get("pca_components"),
            min_cluster_size=int(cfg.get("min_cluster_size", 25)),
            seed=int(cfg.get("seed", 0)),
        )
        state[f"clusters_k{k}"] = assignments
        entry = clustering_metrics(latents, assignments, labels=state.get("labels"), seed=int(cfg.get("seed", 0)))
        entry["representatives"] = representative_samples(latents, assignments, per_cluster=int(cfg.get("per_cluster", 5)))
        if cfg.get("profile_keys"):
            obs = {key: state[key] for key in cfg["profile_keys"] if key in state}
            if obs:
                entry["profiles"] = cluster_profiles(assignments, obs)
        results[f"k{k}"] = entry
    return results


@register_analysis("probing")
def _run_probing(state: dict[str, Any], cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    latents = state["latents"]
    out: dict[str, Any] = {}
    if "labels" in state:
        out["classification"] = linear_classification_probe(
            latents, state["labels"], cv=int(cfg.get("cv", 5)), seed=int(cfg.get("seed", 0))
        )
    if "targets" in state:
        n = len(latents)
        perm = np.random.default_rng(int(cfg.get("seed", 0))).permutation(n)
        cut = int(round(n * float(cfg.get("train_fraction", 0.8))))
        pred, scores = ridge_probe(latents, state["targets"], perm[:cut], perm[cut:], alpha=float(cfg.get("alpha", 1.0)))
        out["regression"] = scores
        if cfg.get("blocks"):
            out["block_regression"] = block_regression_metrics(
                pred,
                state["targets"][perm[cut:]],
                cfg["blocks"],
                contexts=state["contexts"][perm[cut:]] if "contexts" in state else None,
            )
    return out


@register_analysis("projections")
def _run_projections(state: dict[str, Any], cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    latents = state["latents"]
    methods = cfg.get("methods", ["pca"])
    saved: dict[str, list[str]] = {}
    for method in methods:
        coords, idx = compute_projection(
            latents,
            method=method,
            max_samples=cfg.get("max_samples", 5000),
            seed=int(cfg.get("seed", 0)),
        )
        paths = []
        if "labels" in state:
            p = plot_embedding(coords, state["labels"][idx], out_dir / f"{method}_labels.png", title=f"{method.upper()} (labels)", legend_title="label")
            paths.append(str(p))
        for k in list(state):
            if k.startswith("clusters_"):
                p = plot_embedding(coords, state[k][idx], out_dir / f"{method}_{k}.png", title=f"{method.upper()} ({k})", legend_title="cluster")
                paths.append(str(p))
        if not paths:
            p = plot_embedding(coords, np.zeros(len(coords), dtype=int), out_dir / f"{method}.png", title=method.upper())
            paths.append(str(p))
        saved[method] = paths
    return {"figures": saved}


def run_analysis(
    cfg: dict[str, Any] | str | Path,
    *,
    encoder=None,
    arrays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run configured analysis steps and save `metrics.json` in `output_dir`."""
    c = load_config(cfg) if isinstance(cfg, (str, Path)) else dict(cfg)
    out_dir = resolve_path(c.get("output_dir", "outputs/analysis"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = out_dir / "latents_cache.npz" if c.get("cache_latents", False) else None
    state: dict[str, Any] = extract_dataset_latents(c, encoder=encoder, arrays=arrays, cache_path=cache_path)
    if encoder is not None:
        state["encoder"] = encoder
    elif c.get("checkpoint") and any((s if isinstance(s, str) else s.get("name")) == "equivariance" for s in c.get("steps", [])):
        state["encoder"] = load_encoder_from_checkpoint(c["checkpoint"], encoder_cfg=c.get("encoder"), device=c.get("device", "cpu"))

    steps = c.get("steps", ["latent_stats", "clustering", "probing", "projections"])
    results: dict[str, Any] = {}
    for step in steps:
        if isinstance(step, str):
            name, step_cfg = step, c.get(step, {})
        else:
            name, step_cfg = step["name"], step
        if name not in ANALYSES:
            raise KeyError(f"Unknown analysis step {name!r}. Available: {sorted(ANALYSES)}")
        results[name] = ANALYSES[name](state, step_cfg, out_dir)

    save_json(out_dir / "metrics.json", results)
    return results
