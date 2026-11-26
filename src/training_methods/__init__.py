"""Unified training methods: Lightning+Hydra SSL and extensible Pure-PyTorch core."""
from .core import METHODS, Trainer, TrainMethod, build_method, register_method, train_from_config
from .data import (
    LocalPatchDataset,
    PointCloudDataModule,
    augment_point_cloud,
    build_dataloaders,
    crop_to_num_points,
    extract_patches_from_trajectory,
    shift_to_neighbor,
)
from .rate_memory_wm import RateMemoryWorldModelMethod, run_rmwm_experiment, run_rmwm_sweep
from .ssl import BaseSSLModule, ContrastiveSSLModule, TemporalSSLModule, resolve_ssl_module, train_ssl

__all__ = [
    "BaseSSLModule",
    "ContrastiveSSLModule",
    "LocalPatchDataset",
    "METHODS",
    "PointCloudDataModule",
    "RateMemoryWorldModelMethod",
    "TemporalSSLModule",
    "TrainMethod",
    "Trainer",
    "augment_point_cloud",
    "build_dataloaders",
    "build_method",
    "crop_to_num_points",
    "extract_patches_from_trajectory",
    "register_method",
    "resolve_ssl_module",
    "run_rmwm_experiment",
    "run_rmwm_sweep",
    "shift_to_neighbor",
    "train_from_config",
    "train_ssl",
]
