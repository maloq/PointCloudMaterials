"""Temporal SSL on local-structure frame sequences (B, T, N, 3) in Lightning."""
from __future__ import annotations

import torch

from src.training_methods.data import augment_point_cloud, crop_to_num_points
from .base import BaseSSLModule


class TemporalSSLModule(BaseSSLModule):
    """Pairs center/adjacent frames from (B, T, N, 3) sequences for temporal VICReg/SwAV."""

    def _make_views(self, batch: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        seq = batch["points"].float()  # (B, T, N, 3)
        t_len = seq.shape[1]
        center_idx = t_len // 2
        mode = str(self.cfg_dict.get("temporal_view_mode", "center_adjacent")).lower()
        aug = self.cfg_dict.get("augment", {})
        view_points = self.cfg_dict.get("model_points")

        def prep(pc: torch.Tensor) -> torch.Tensor:
            pc = augment_point_cloud(pc, aug)
            return crop_to_num_points(pc, int(view_points)) if view_points else pc

        center = prep(seq[:, center_idx])
        if t_len < 3:
            return [center, prep(seq[:, -1])]
        prev_v = prep(seq[:, center_idx - 1])
        next_v = prep(seq[:, center_idx + 1])

        if mode == "center_prev_next":
            return [center, prev_v, next_v]
        if mode == "adjacent":
            return [prev_v, next_v]
        choose_next = torch.rand((len(center),), device=center.device) < 0.5
        adj = torch.where(choose_next.view(-1, 1, 1), next_v, prev_v)
        return [center, adj]
