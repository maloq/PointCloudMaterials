"""Clean Hydra + PyTorch Lightning entrypoint for Contrastive and Temporal SSL."""
from __future__ import annotations

from pathlib import Path
import os
from typing import Any

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.plugins.environments import LightningEnvironment
import torch

from src.training_methods.data import PointCloudDataModule
from .contrastive import ContrastiveSSLModule
from .temporal import TemporalSSLModule

SSL_MODULES: dict[str, type[pl.LightningModule]] = {
    "contrastive": ContrastiveSSLModule,
    "vicreg": ContrastiveSSLModule,
    "visreg": ContrastiveSSLModule,
    "temporal": TemporalSSLModule,
    "temporal_ssl": TemporalSSLModule,
}


def resolve_ssl_module(name: str) -> type[pl.LightningModule]:
    key = str(name).strip().lower()
    if key not in SSL_MODULES:
        raise KeyError(f"Unknown SSL module {name!r}. Available: {sorted(SSL_MODULES)}")
    return SSL_MODULES[key]


def train_ssl(
    cfg: DictConfig | dict[str, Any],
    *,
    arrays: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
):
    """Run Lightning training for a registered SSL module."""
    torch.set_float32_matmul_precision("high")
    cfg_dict = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)

    seed = cfg_dict.get("seed")
    if seed is not None:
        pl.seed_everything(int(seed), workers=True)

    method_name = cfg_dict.get("method", "contrastive")
    if isinstance(method_name, dict):
        method_name = method_name.get("name", "contrastive")
    module_cls = resolve_ssl_module(method_name)
    model = module_cls(cfg_dict)

    init_ckpt = cfg_dict.get("init_from_checkpoint")
    if init_ckpt:
        state = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        sd = state.get("state_dict", state)
        model.load_state_dict(sd, strict=False)

    dm = PointCloudDataModule(cfg_dict.get("data", {}), arrays=arrays)
    out = Path(output_dir or cfg_dict.get("output_dir", "outputs/ssl"))
    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(cfg_dict), out / "resolved_config.yaml")

    ckpt_cb = ModelCheckpoint(
        dirpath=str(out / "checkpoints"),
        filename="best-{epoch:03d}",
        monitor="val/loss",
        mode="min",
        save_last=True,
        save_top_k=1,
    )
    callbacks = [ckpt_cb, LearningRateMonitor(logging_interval="epoch")]

    tracking = cfg_dict.get("tracking", {})
    if tracking.get("kind") == "wandb":
        logger = WandbLogger(
            project=tracking.get("project", "pointcloud-materials"),
            name=tracking.get("name"),
            save_dir=str(out),
            offline=bool(tracking.get("offline", False)),
        )
    else:
        logger = CSVLogger(save_dir=str(out), name="logs")

    use_gpu = bool(cfg_dict.get("gpu", torch.cuda.is_available())) and torch.cuda.is_available()
    plugins = None if ("SLURM_JOB_ID" in os.environ and int(cfg_dict.get("num_nodes", 1)) > 1) else [LightningEnvironment()]
    trainer = pl.Trainer(
        max_epochs=int(cfg_dict.get("epochs", 10)),
        accelerator="gpu" if use_gpu else "cpu",
        devices=cfg_dict.get("devices", 1),
        precision=cfg_dict.get("precision", "32-true"),
        callbacks=callbacks,
        logger=logger,
        plugins=plugins,
        default_root_dir=str(out),
        log_every_n_steps=int(cfg_dict.get("log_every_n_steps", 10)),
        enable_progress_bar=bool(cfg_dict.get("progress_bar", True)),
        limit_train_batches=cfg_dict.get("limit_train_batches", 1.0),
        limit_val_batches=cfg_dict.get("limit_val_batches", 1.0),
    )

    trainer.fit(model, datamodule=dm, ckpt_path=cfg_dict.get("resume_from_checkpoint"))
    if cfg_dict.get("run_test", False):
        trainer.test(model, datamodule=dm)

    if cfg_dict.get("analysis"):
        from src.analysis import run_analysis

        analysis_cfg = dict(cfg_dict["analysis"])
        analysis_cfg.setdefault("checkpoint", ckpt_cb.best_model_path or ckpt_cb.last_model_path)
        analysis_cfg.setdefault("output_dir", str(out / "analysis"))
        run_analysis(analysis_cfg)

    return trainer, model, dm


@hydra.main(version_base=None, config_path="../../../configs/training", config_name="ssl_contrastive")
def main(cfg: DictConfig) -> None:
    train_ssl(cfg)


if __name__ == "__main__":
    main()
