"""Unified 2D projections (PCA/t-SNE/UMAP), latent diagnostics, and experiment summary plots."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def build_color_map(labels: np.ndarray) -> dict[Any, Any]:
    unique = sorted(np.unique(labels), key=lambda v: (v == -1, str(v)))
    cmap = plt.cm.tab20(np.linspace(0, 1, max(10, len(unique))))
    colors: dict[Any, Any] = {}
    idx = 0
    for val in unique:
        if val == -1:
            colors[val] = "lightgray"
        else:
            colors[val] = cmap[idx % len(cmap)]
            idx += 1
    return colors


def compute_projection(
    latents: np.ndarray,
    *,
    method: str = "pca",
    max_samples: int | None = 5000,
    seed: int = 0,
    perplexity: int | None = None,
    n_neighbors: int = 30,
    min_dist: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (coords_2d, sample_indices) via PCA, t-SNE, or UMAP."""
    z = np.asarray(latents, dtype=np.float32)
    n = len(z)
    if max_samples is not None and n > int(max_samples):
        idx = np.random.default_rng(seed).choice(n, size=int(max_samples), replace=False)
        z = z[idx]
    else:
        idx = np.arange(n)

    m = method.lower()
    if m == "pca":
        coords = PCA(n_components=2, random_state=int(seed)).fit_transform(z)
    elif m == "tsne":
        perp = int(perplexity) if perplexity is not None else max(2, min(30, (len(z) - 1) // 3))
        coords = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=perp, random_state=int(seed)).fit_transform(z)
    elif m == "umap":
        import umap

        coords = umap.UMAP(
            n_components=2,
            n_neighbors=min(int(n_neighbors), len(z) - 1),
            min_dist=float(min_dist),
            random_state=int(seed),
        ).fit_transform(z)
    else:
        raise ValueError(f"Unknown projection method: {method!r}")
    return np.asarray(coords, dtype=np.float32), idx


def _scatter(ax, coords: np.ndarray, labels: np.ndarray, *, title: str | None, legend_title: str, class_names: dict[Any, str] | None = None, show_legend: bool = True) -> None:
    colors = build_color_map(labels)
    for val in colors:
        mask = labels == val
        name = class_names.get(val, str(val)) if class_names else str(val)
        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.85, c=[colors[val]], label=name, linewidths=0)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if show_legend and len(colors) <= 20:
        ax.legend(title=legend_title, markerscale=2.0, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))


def plot_embedding(
    coords: np.ndarray,
    labels: np.ndarray,
    out_path: str | Path,
    *,
    title: str | None = None,
    legend_title: str = "cluster",
    class_names: dict[Any, str] | None = None,
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 5.8), dpi=180)
    _scatter(ax, coords, labels, title=title, legend_title=legend_title, class_names=class_names)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_comparison(
    left_coords: np.ndarray,
    right_coords: np.ndarray,
    left_labels: np.ndarray,
    right_labels: np.ndarray,
    out_path: str | Path,
    *,
    left_title: str = "Left",
    right_title: str = "Right",
    legend_title: str = "cluster",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), dpi=180)
    _scatter(axes[0], left_coords, left_labels, title=left_title, legend_title=legend_title, show_legend=False)
    _scatter(axes[1], right_coords, right_labels, title=right_title, legend_title=legend_title, show_legend=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_latent_diagnostics(latents: np.ndarray, stats: dict[str, Any], out_path: str | Path) -> Path:
    """Two-panel diagnostic figure: covariance eigenspectrum + norm distribution."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    eigs = np.asarray(stats["eigenvalues"], dtype=np.float64)
    norms = np.linalg.norm(np.asarray(latents, dtype=np.float64), axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=180)
    axes[0].semilogy(np.arange(1, len(eigs) + 1), np.maximum(eigs, 1e-12), lw=1.8)
    axes[0].set_title(f"Covariance Spectrum (eff_rank={stats['effective_rank']:.1f})")
    axes[0].set_xlabel("Component")
    axes[0].set_ylabel("Eigenvalue")
    axes[0].grid(alpha=0.3)

    axes[1].hist(norms, bins=40, color="#3b75af", alpha=0.85, edgecolor="white")
    axes[1].set_title(f"Latent Norms (mean={stats['norm_mean']:.2f}, std={stats['norm_std']:.2f})")
    axes[1].set_xlabel("L2 norm")
    axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_experiment_summary(summary_path: str | Path, out_path: str | Path, *, metric: str = "loss") -> Path:
    """Plot bar chart of a numeric metric across runs in a summary JSON (dict or list of dicts)."""
    raw = json.loads(Path(summary_path).read_text())
    if isinstance(raw, dict):
        items = [(k, v[metric] if isinstance(v, dict) else v) for k, v in raw.items() if isinstance(v, (int, float)) or (isinstance(v, dict) and metric in v)]
    else:
        items = [(str(r.get("name", i)), r[metric]) for i, r in enumerate(raw) if metric in r]
    names = [k for k, _ in items]
    vals = [float(v) for _, v in items]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.7 * len(names)), 4.5), dpi=180)
    ax.bar(range(len(names)), vals, color="#3b75af")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"Experiment Summary: {metric}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_grouped_csv(
    csv_path: str | Path,
    out_path: str | Path,
    *,
    group_col: str,
    metric_col: str,
    hue_col: str | None = None,
) -> Path:
    """Plot grouped metric bars (mean +/- std) from a CSV table."""
    with Path(csv_path).open() as f:
        rows = list(csv.DictReader(f))
    groups = list(dict.fromkeys(r[group_col] for r in rows))
    hues = [None] if hue_col is None else list(dict.fromkeys(r[hue_col] for r in rows))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6.5, 0.9 * len(groups)), 4.5), dpi=180)
    x = np.arange(len(groups))
    width = 0.8 / max(1, len(hues))
    for i, hue in enumerate(hues):
        means, stds = [], []
        for g in groups:
            vals = [float(r[metric_col]) for r in rows if r[group_col] == g and (hue is None or r[hue_col] == hue)]
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
        offset = (i - 0.5 * (len(hues) - 1)) * width
        ax.bar(x + offset, means, width=width, yerr=stds, capsize=3, label=str(hue) if hue is not None else metric_col)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_ylabel(metric_col)
    ax.set_title(f"{metric_col} by {group_col}")
    if hue_col is not None:
        ax.legend(title=hue_col, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
