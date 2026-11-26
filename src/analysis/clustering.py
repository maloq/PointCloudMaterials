"""Latent clustering (KMeans, MiniBatch, HDBSCAN), alignment metrics, and cluster profiles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import HDBSCAN, KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


@dataclass
class ClusteringModel:
    method: str
    scaler: StandardScaler | None
    pca: PCA | None
    l2_normalize: bool
    estimator: Any
    centers: np.ndarray | None

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = np.asarray(x, dtype=np.float32)
        if self.l2_normalize:
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        if self.scaler is not None:
            z = self.scaler.transform(z)
        if self.pca is not None:
            z = self.pca.transform(z)
        return np.asarray(z, dtype=np.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = self.transform(x)
        if hasattr(self.estimator, "predict"):
            return self.estimator.predict(z)
        if self.centers is not None:
            d2 = ((z[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1)
            return np.argmin(d2, axis=1)
        raise RuntimeError(f"Estimator {self.method!r} does not support out-of-sample predict.")


def prepare_features(
    latents: np.ndarray,
    *,
    l2_normalize: bool = False,
    standardize: bool = False,
    pca_components: int | float | None = None,
) -> tuple[np.ndarray, StandardScaler | None, PCA | None]:
    z = np.asarray(latents, dtype=np.float32)
    if l2_normalize:
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    scaler = None
    if standardize:
        scaler = StandardScaler().fit(z)
        z = scaler.transform(z)
    pca = None
    if pca_components is not None:
        if isinstance(pca_components, int):
            n_comp = min(pca_components, z.shape[0], z.shape[1])
        else:
            n_comp = float(pca_components)
        pca = PCA(n_components=n_comp, random_state=0).fit(z)
        z = pca.transform(z)
    return np.asarray(z, dtype=np.float32), scaler, pca


def fit_clustering(
    latents: np.ndarray,
    *,
    method: str = "kmeans",
    k: int = 6,
    l2_normalize: bool = False,
    standardize: bool = False,
    pca_components: int | float | None = None,
    min_cluster_size: int = 25,
    seed: int = 0,
) -> tuple[np.ndarray, ClusteringModel]:
    z, scaler, pca = prepare_features(
        latents, l2_normalize=l2_normalize, standardize=standardize, pca_components=pca_components
    )
    m = method.lower()
    if m in ("kmeans", "kmeans++"):
        est = KMeans(n_clusters=int(k), init="k-means++", n_init=10, random_state=int(seed))
        labels = est.fit_predict(z)
        centers = est.cluster_centers_
    elif m in ("minibatch", "minibatch_kmeans"):
        est = MiniBatchKMeans(n_clusters=int(k), n_init=10, random_state=int(seed))
        labels = est.fit_predict(z)
        centers = est.cluster_centers_
    elif m == "hdbscan":
        est = HDBSCAN(min_cluster_size=int(min_cluster_size))
        labels = est.fit_predict(z)
        valid = [c for c in np.unique(labels) if c >= 0]
        centers = np.stack([z[labels == c].mean(0) for c in valid], axis=0) if valid else None
    else:
        raise ValueError(f"Unknown clustering method: {method!r}")

    return labels, ClusteringModel(m, scaler, pca, l2_normalize, est, centers)


def hungarian_accuracy(labels: np.ndarray, assignments: np.ndarray) -> float:
    y = np.asarray(labels)
    a = np.asarray(assignments)
    y_vals, y_idx = np.unique(y, return_inverse=True)
    a_vals, a_idx = np.unique(a, return_inverse=True)
    contingency = np.zeros((y_vals.size, a_vals.size), dtype=np.int64)
    np.add.at(contingency, (y_idx, a_idx), 1)
    rows, cols = linear_sum_assignment(contingency.max() - contingency)
    return float(contingency[rows, cols].sum() / max(1, y.size))


def clustering_metrics(
    latents: np.ndarray,
    assignments: np.ndarray,
    *,
    labels: np.ndarray | None = None,
    max_internal_samples: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute internal (Silhouette, Davies-Bouldin) and external (ARI, NMI, Hungarian ACC) metrics."""
    z = np.asarray(latents, dtype=np.float32)
    a = np.asarray(assignments)
    valid = a >= 0
    unique_c = np.unique(a[valid])
    metrics: dict[str, Any] = {
        "n_clusters": int(len(unique_c)),
        "noise_fraction": float(np.mean(~valid)),
        "sizes": {int(c): int(np.sum(a == c)) for c in unique_c},
    }

    if len(unique_c) >= 2 and valid.sum() > len(unique_c):
        idx = np.flatnonzero(valid)
        if len(idx) > max_internal_samples:
            idx = np.random.default_rng(seed).choice(idx, size=int(max_internal_samples), replace=False)
        if len(np.unique(a[idx])) >= 2:
            metrics["silhouette"] = float(silhouette_score(z[idx], a[idx]))
            metrics["davies_bouldin"] = float(davies_bouldin_score(z[idx], a[idx]))

    if labels is not None:
        y = np.asarray(labels)
        metrics["ari"] = float(adjusted_rand_score(y, a))
        metrics["nmi"] = float(normalized_mutual_info_score(y, a))
        metrics["hungarian_acc"] = hungarian_accuracy(y, a)

    return metrics


def cluster_profiles(
    assignments: np.ndarray,
    observables: dict[str, np.ndarray],
) -> dict[int, dict[str, dict[str, float]]]:
    """Summarize physical observables (mean, std, q10, q50, q90) per cluster."""
    a = np.asarray(assignments)
    profiles: dict[int, dict[str, dict[str, float]]] = {}
    for cid in np.unique(a):
        mask = a == cid
        prof: dict[str, dict[str, float]] = {}
        for name, values in observables.items():
            v = np.asarray(values, dtype=np.float64)[mask]
            if v.ndim > 1:
                v = np.linalg.norm(v, axis=-1)
            q10, q50, q90 = np.quantile(v, [0.1, 0.5, 0.9])
            prof[name] = {
                "mean": float(v.mean()),
                "std": float(v.std()),
                "q10": float(q10),
                "q50": float(q50),
                "q90": float(q90),
            }
        profiles[int(cid)] = prof
    return profiles


def representative_samples(
    latents: np.ndarray,
    assignments: np.ndarray,
    *,
    per_cluster: int = 5,
) -> dict[int, list[int]]:
    """Select indices closest to each cluster centroid."""
    z = np.asarray(latents, dtype=np.float64)
    a = np.asarray(assignments)
    reps: dict[int, list[int]] = {}
    for cid in np.unique(a):
        if cid < 0:
            continue
        idx = np.flatnonzero(a == cid)
        center = z[idx].mean(0, keepdims=True)
        dists = np.linalg.norm(z[idx] - center, axis=1)
        order = np.argsort(dists)[: int(per_cluster)]
        reps[int(cid)] = idx[order].tolist()
    return reps
