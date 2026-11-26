"""Probing, latent geometry statistics, and SO(3) equivariance audit."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import torch

from src.models import EncoderAdapter


def ridge_probe(
    features: np.ndarray,
    targets: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alpha: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit standardized Ridge regression on `train_idx` and score on `eval_idx`."""
    scaler = StandardScaler().fit(features[train_idx])
    model = Ridge(alpha=float(alpha)).fit(scaler.transform(features[train_idx]), targets[train_idx])
    pred = model.predict(scaler.transform(features[eval_idx]))
    truth = np.asarray(targets[eval_idx], dtype=np.float64)
    err = np.asarray(pred, dtype=np.float64) - truth
    mse = float(np.mean(err**2))
    var = float(np.mean((truth - truth.mean(0)) ** 2))
    r2 = float(1.0 - mse / max(var, 1e-12))
    return pred, {"mse": mse, "rmse": float(np.sqrt(mse)), "r2": r2}


def block_regression_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    blocks: dict[str, tuple[int, int]],
    *,
    contexts: np.ndarray | None = None,
) -> dict[str, Any]:
    """Block-wise MSE, R^2, and optional within-context R^2."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    err = p - t
    ctx_mean = None
    if contexts is not None:
        ctx_mean = np.empty_like(t)
        for c in np.unique(contexts):
            m = contexts == c
            ctx_mean[m] = t[m].mean(0)

    out_blocks: dict[str, dict[str, float]] = {}
    for name, (a, b) in blocks.items():
        mse = float(np.mean(err[:, a:b] ** 2))
        var = float(np.mean((t[:, a:b] - t[:, a:b].mean(0)) ** 2))
        entry = {"mse": mse, "r2": float(1.0 - mse / max(var, 1e-12))}
        if ctx_mean is not None:
            lvar = float(np.mean((t[:, a:b] - ctx_mean[:, a:b]) ** 2))
            entry["within_context_r2"] = float(1.0 - mse / max(lvar, 1e-12))
        out_blocks[name] = entry

    summary: dict[str, Any] = {
        "raw_mse": float(np.mean(err**2)),
        "mean_block_r2": float(np.mean([v["r2"] for v in out_blocks.values()])),
        "blocks": out_blocks,
    }
    if ctx_mean is not None:
        summary["mean_within_context_r2"] = float(np.mean([v["within_context_r2"] for v in out_blocks.values()]))
    return summary


def linear_classification_probe(
    latents: np.ndarray,
    labels: np.ndarray,
    *,
    cv: int = 5,
    max_iter: int = 1000,
    seed: int = 0,
    min_class_count: int = 2,
) -> dict[str, float]:
    """Cross-validated standardized logistic regression accuracy (dropping ultra-rare classes)."""
    x = np.asarray(latents, dtype=np.float64)
    y = np.asarray(labels)
    vals, counts = np.unique(y, return_counts=True)
    keep_classes = vals[counts >= int(min_class_count)]
    mask = np.isin(y, keep_classes)
    x, y = x[mask], y[mask]
    _, kept_counts = np.unique(y, return_counts=True)
    folds = min(int(cv), int(kept_counts.min())) if len(kept_counts) >= 2 else 0
    if len(kept_counts) < 2 or folds < 2:
        return {"accuracy_mean": float("nan"), "accuracy_std": float("nan"), "folds": 0}
    x = StandardScaler().fit_transform(x)
    clf = LogisticRegression(max_iter=int(max_iter), random_state=int(seed))
    scores = cross_val_score(clf, x, y, cv=folds)
    return {
        "accuracy_mean": float(scores.mean()),
        "accuracy_std": float(scores.std()),
        "folds": folds,
        "num_classes": int(len(kept_counts)),
    }


def latent_statistics(
    latents: np.ndarray,
    *,
    labels: np.ndarray | None = None,
    max_distance_samples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Spectrum, effective rank (participation ratio), norms, and optional class separation."""
    z = np.asarray(latents, dtype=np.float64)
    centered = z - z.mean(0, keepdims=True)
    cov = (centered.T @ centered) / max(1, len(z) - 1)
    eigvals = np.linalg.eigvalsh(cov)[::-1].clip(0.0)
    eig_sum = float(eigvals.sum())
    eff_rank = float((eig_sum**2) / max(float((eigvals**2).sum()), 1e-30))
    norms = np.linalg.norm(z, axis=1)
    dims_std = z.std(axis=0)

    stats: dict[str, Any] = {
        "n_samples": int(len(z)),
        "dim": int(z.shape[1]),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "dim_std_mean": float(dims_std.mean()),
        "dim_std_min": float(dims_std.min()),
        "dead_dims": int(np.sum(dims_std < 1e-5)),
        "effective_rank": eff_rank,
        "top1_variance_ratio": float(eigvals[0] / max(eig_sum, 1e-30)),
        "top5_variance_ratio": float(eigvals[:5].sum() / max(eig_sum, 1e-30)),
        "eigenvalues": eigvals.tolist(),
    }

    if labels is not None:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(z), size=min(len(z), int(max_distance_samples)), replace=False)
        zs, ys = z[idx], np.asarray(labels)[idx]
        intra, inter = [], []
        for cls in np.unique(ys):
            c = zs[ys == cls]
            o = zs[ys != cls]
            if len(c) > 1:
                intra.append(pdist(c).mean())
            if len(o) > 0:
                inter.append(cdist(c, o).mean())
        if intra:
            stats["intra_distance_mean"] = float(np.mean(intra))
        if inter:
            stats["inter_distance_mean"] = float(np.mean(inter))
        if intra and inter:
            stats["separation_ratio"] = float(np.mean(inter) / max(np.mean(intra), 1e-12))

    return stats


@torch.no_grad()
def evaluate_equivariance(
    encoder: torch.nn.Module,
    points: np.ndarray,
    *,
    num_rotations: int = 8,
    max_samples: int = 128,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Measure SO(3) invariance error of invariant embeddings (and equivariance error if present)."""
    dev = torch.device(device or next(encoder.parameters()).device)
    adapter = EncoderAdapter(encoder.to(dev).eval())
    rng = np.random.default_rng(seed)
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[:, arr.shape[1] // 2]
    idx = rng.choice(len(arr), size=min(len(arr), int(max_samples)), replace=False)
    x = torch.as_tensor(arr[idx], device=dev)
    base = adapter.encode(x)
    base_norm = base.invariant.norm(dim=-1).mean().clamp_min(1e-8)

    inv_abs, inv_rel, eq_rel = [], [], []
    for _ in range(int(num_rotations)):
        rot = torch.as_tensor(Rotation.random(random_state=rng).as_matrix(), dtype=x.dtype, device=dev)
        out = adapter.encode(x @ rot.T)
        diff = (out.invariant - base.invariant).norm(dim=-1)
        inv_abs.append(float(diff.mean()))
        inv_rel.append(float((diff / base_norm).mean()))
        if base.equivariant is not None and out.equivariant is not None:
            rotated = base.equivariant @ rot.T
            eq_norm = base.equivariant.norm(dim=-1).mean().clamp_min(1e-8)
            eq_rel.append(float(((out.equivariant - rotated).norm(dim=-1) / eq_norm).mean()))

    res = {
        "invariance_abs_error": float(np.mean(inv_abs)),
        "invariance_rel_error": float(np.mean(inv_rel)),
        "num_rotations": int(num_rotations),
    }
    if eq_rel:
        res["equivariant_rel_error"] = float(np.mean(eq_rel))
    return res
