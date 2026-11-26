"""Single-snapshot contrastive SSL (VICReg / VISReg / SwAV / FactorVAE) in Lightning."""
from __future__ import annotations

import torch

from src.training_methods.data import augment_point_cloud, crop_to_num_points
from .base import BaseSSLModule


class ContrastiveSSLModule(BaseSSLModule):
    """Generates two augmented geometric views of each (B, N, 3) neighborhood."""

    def _make_views(self, batch: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        pts = batch["points"].float()
        aug1 = self.cfg_dict.get("augment_view1", self.cfg_dict.get("augment", {}))
        aug2 = self.cfg_dict.get("augment_view2", self.cfg_dict.get("augment", {}))
        model_points = self.cfg_dict.get("model_points")
        v1 = augment_point_cloud(pts, aug1)
        v2 = augment_point_cloud(pts, aug2)
        if model_points is not None:
            v1 = crop_to_num_points(v1, int(model_points))
            v2 = crop_to_num_points(v2, int(model_points))
        return [v1, v2]
