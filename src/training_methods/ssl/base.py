"""Shared PyTorch Lightning base module for point-cloud SSL (VICReg/VISReg, SwAV, FactorVAE)."""
from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
import torch

from src.models import EncoderAdapter, build_encoder, resolve_encoder_output_dim
from src.training_methods.losses import FactorVAELoss, SwAVLoss, VICRegLoss


def _cfg_dict(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return cfg
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(cfg, resolve=True)
    except Exception:
        return dict(cfg)


class BaseSSLModule(pl.LightningModule):
    """Minimal, config-driven Lightning SSL backbone shared by contrastive and temporal SSL."""

    def __init__(self, cfg: Any):
        super().__init__()
        self.cfg_dict = _cfg_dict(cfg)
        self.save_hyperparameters(self.cfg_dict)

        self.encoder = build_encoder(self.cfg_dict)
        if self.cfg_dict.get("compile_encoder", False):
            self.encoder = torch.compile(
                self.encoder,
                mode=str(self.cfg_dict.get("encoder_compile_mode", "default")),
            )
        self.encoder_io = EncoderAdapter(self.encoder)
        self.latent_dim = resolve_encoder_output_dim(self.encoder)

        vic_cfg = self.cfg_dict.get("vicreg", {})
        self.vicreg: VICRegLoss | None = (
            VICRegLoss(
                self.latent_dim,
                embed_dim=int(vic_cfg.get("embed_dim", 512)),
                projector_mode=str(vic_cfg.get("projector_mode", "mlp")),
                objective=str(vic_cfg.get("objective", "vicreg")),
                sim_coeff=float(vic_cfg.get("sim_coeff", 25.0)),
                std_coeff=float(vic_cfg.get("std_coeff", 25.0)),
                cov_coeff=float(vic_cfg.get("cov_coeff", 1.0)),
                std_target=float(vic_cfg.get("std_target", 1.0)),
                std_eps=float(vic_cfg.get("std_eps", 1e-4)),
                visreg_lambda=float(vic_cfg.get("visreg_lambda", 0.4)),
                visreg_num_projections=int(vic_cfg.get("visreg_num_projections", 4096)),
                visreg_scale_coeff=float(vic_cfg.get("visreg_scale_coeff", 1.0)),
                visreg_shape_coeff=float(vic_cfg.get("visreg_shape_coeff", 0.5)),
                visreg_center_coeff=float(vic_cfg.get("visreg_center_coeff", 0.1)),
                visreg_std_eps=float(vic_cfg.get("visreg_std_eps", 1e-6)),
                weight=float(vic_cfg.get("weight", 1.0)),
            )
            if vic_cfg.get("enabled", True)
            else None
        )

        swav_cfg = self.cfg_dict.get("swav", {})
        self.swav: SwAVLoss | None = (
            SwAVLoss(
                self.latent_dim,
                projection_dim=int(swav_cfg.get("projection_dim", 128)),
                hidden_dim=int(swav_cfg.get("hidden_dim", 256)),
                num_prototypes=int(swav_cfg.get("num_prototypes", 64)),
                temperature=float(swav_cfg.get("temperature", 0.1)),
                epsilon=float(swav_cfg.get("epsilon", 0.05)),
                sinkhorn_iterations=int(swav_cfg.get("sinkhorn_iterations", 3)),
                prior_type=str(swav_cfg.get("prior_type", "uniform")),
                prior_exponent=float(swav_cfg.get("prior_exponent", 1.0)),
                prior_probs=swav_cfg.get("prior_probs"),
                weight=float(swav_cfg.get("weight", 1.0)),
            )
            if swav_cfg.get("enabled", False)
            else None
        )

        fvae_cfg = self.cfg_dict.get("factor_vae", {})
        self.factor_vae: FactorVAELoss | None = (
            FactorVAELoss(
                self.latent_dim,
                gamma=float(fvae_cfg.get("gamma", 10.0)),
                hidden_dim=int(fvae_cfg.get("hidden_dim", 256)),
                num_layers=int(fvae_cfg.get("num_layers", 3)),
            )
            if fvae_cfg.get("enabled", False)
            else None
        )
        if self.factor_vae is not None:
            self.automatic_optimization = False

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        return self.encoder_io.encode(points).invariant

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.encode(points)

    def _compute_ssl_loss(self, views: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        latents = [self.encode(v) for v in views]
        total = latents[0].new_zeros(())
        metrics: dict[str, torch.Tensor] = {}

        if self.vicreg is not None and len(latents) >= 2:
            v_loss, v_stats = self.vicreg(latents[0], latents[1])
            total = total + v_loss
            metrics.update({f"vicreg/{k}": v.detach() for k, v in v_stats.items()})

        if self.swav is not None and len(latents) >= 2:
            s_loss, s_stats = self.swav(latents)
            total = total + s_loss
            metrics.update({f"swav/{k}": v.detach() for k, v in s_stats.items()})

        with torch.no_grad():
            metrics["latent_std"] = latents[0].float().std(dim=0).mean()
        return total, metrics, latents[0]

    def _make_views(self, batch: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        raise NotImplementedError

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        views = self._make_views(batch)
        loss, metrics, z = self._compute_ssl_loss(views)

        if self.factor_vae is None:
            self.log("train/loss", loss, prog_bar=True, sync_dist=True)
            for k, v in metrics.items():
                self.log(f"train/{k}", v, sync_dist=True)
            return loss

        opt_main, opt_disc = self.optimizers()
        tc_loss = self.factor_vae.tc_penalty(z)
        total = loss + tc_loss
        opt_main.zero_grad(set_to_none=True)
        self.manual_backward(total)
        opt_main.step()

        disc_loss = self.factor_vae.discriminator_loss(z)
        opt_disc.zero_grad(set_to_none=True)
        self.manual_backward(disc_loss)
        opt_disc.step()

        self.log("train/loss", total.detach(), prog_bar=True, sync_dist=True)
        self.log("train/tc_loss", tc_loss.detach(), sync_dist=True)
        self.log("train/disc_loss", disc_loss.detach(), sync_dist=True)
        for k, v in metrics.items():
            self.log(f"train/{k}", v, sync_dist=True)
        return None

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        views = self._make_views(batch)
        loss, metrics, _ = self._compute_ssl_loss(views)
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        for k, v in metrics.items():
            self.log(f"val/{k}", v, sync_dist=True)
        return loss

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        views = self._make_views(batch)
        loss, metrics, _ = self._compute_ssl_loss(views)
        self.log("test/loss", loss, sync_dist=True)
        for k, v in metrics.items():
            self.log(f"test/{k}", v, sync_dist=True)
        return loss

    def configure_optimizers(self):
        opt_cfg = self.cfg_dict.get("optim", {})
        lr = float(opt_cfg.get("lr", self.cfg_dict.get("learning_rate", 1e-3)))
        wd = float(opt_cfg.get("weight_decay", self.cfg_dict.get("decay_rate", 1e-4)))
        min_lr = float(opt_cfg.get("min_lr", self.cfg_dict.get("scheduler_min_lr", 1e-6)))
        epochs = int(self.cfg_dict.get("epochs", 100))
        warmup = int(opt_cfg.get("warmup_epochs", self.cfg_dict.get("warmup_epochs", 0)))

        main_params = [
            p
            for n, p in self.named_parameters()
            if p.requires_grad and not n.startswith("factor_vae.discriminator")
        ]
        opt_main = torch.optim.AdamW(main_params, lr=lr, weight_decay=wd)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt_main, T_max=max(1, epochs - warmup), eta_min=min_lr)
        if warmup > 0:
            warm = torch.optim.lr_scheduler.LinearLR(
                opt_main, start_factor=float(opt_cfg.get("warmup_start_factor", 0.1)), total_iters=warmup
            )
            sched = torch.optim.lr_scheduler.SequentialLR(opt_main, [warm, cosine], milestones=[warmup])
        else:
            sched = cosine

        if self.factor_vae is None:
            return [opt_main], [{"scheduler": sched, "interval": "epoch"}]

        disc_lr = float(self.cfg_dict.get("factor_vae", {}).get("disc_lr", lr))
        opt_disc = torch.optim.AdamW(self.factor_vae.discriminator.parameters(), lr=disc_lr, betas=(0.5, 0.9))
        return [opt_main, opt_disc], [{"scheduler": sched, "interval": "epoch"}]
