"""Unified, extensible, config-driven analysis package."""
from .clustering import (
    ClusteringModel,
    cluster_profiles,
    clustering_metrics,
    fit_clustering,
    hungarian_accuracy,
    prepare_features,
    representative_samples,
)
from .extract import extract_dataset_latents, extract_latents, load_encoder_from_checkpoint
from .plots import (
    compute_projection,
    plot_comparison,
    plot_embedding,
    plot_experiment_summary,
    plot_grouped_csv,
    plot_latent_diagnostics,
)
from .probing import (
    block_regression_metrics,
    evaluate_equivariance,
    latent_statistics,
    linear_classification_probe,
    ridge_probe,
)
from .registry import ANALYSES, register_analysis, run_analysis

__all__ = [
    "ANALYSES",
    "ClusteringModel",
    "block_regression_metrics",
    "cluster_profiles",
    "clustering_metrics",
    "compute_projection",
    "evaluate_equivariance",
    "extract_dataset_latents",
    "extract_latents",
    "fit_clustering",
    "hungarian_accuracy",
    "latent_statistics",
    "linear_classification_probe",
    "load_encoder_from_checkpoint",
    "plot_comparison",
    "plot_embedding",
    "plot_experiment_summary",
    "plot_grouped_csv",
    "plot_latent_diagnostics",
    "prepare_features",
    "register_analysis",
    "representative_samples",
    "ridge_probe",
    "run_analysis",
]
