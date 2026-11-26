"""Extensible Pure-PyTorch training framework for non-SSL methods (supervised, forecast, bcr, reconstruction)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models import EmbeddingForecaster, EncoderAdapter, build_encoder, resolve_encoder_output_dim
from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.runtime.tracking import NullTracker, Tracker, make_tracker
from src.training_methods.data import build_dataloaders
from src.training_methods.losses import (
    bcr_denoising_loss,
    chamfer_distance,
    low_rank_gaussian_nll,
    physical_block_mse,
    physical_correlation_loss,
)

METHODS: dict[str, type[TrainMethod]] = {}


def register_method(name: str):
    def wrap(cls: type[TrainMethod]):
        METHODS[name] = cls
        return cls

    return wrap


class TrainMethod(ABC, nn.Module):
    """Base interface for all Pure-PyTorch training methods."""

    @abstractmethod
    def step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute (loss, metrics_dict) for one batch."""


def _mlp(in_dim: int, out_dim: int, hidden: int = 128) -> nn.Module:
    return (
        nn.Linear(in_dim, out_dim)
        if hidden <= 0
        else nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))
    )


@register_method("supervised")
class SupervisedMethod(TrainMethod):
    """Encoder + prediction head with MSE / physical-block MSE + optional correlation loss."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.encoder = build_encoder(cfg)
        self.io = EncoderAdapter(self.encoder)
        dim = resolve_encoder_output_dim(self.encoder)
        head_cfg = cfg.get("head", {})
        self.head = _mlp(dim, int(head_cfg["out_dim"]), int(head_cfg.get("hidden", 128)))
        self.blocks: dict[str, tuple[int, int]] | None = head_cfg.get("blocks")
        self.corr_weight = float(head_cfg.get("correlation_weight", 0.0))

    def step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        z = self.io.encode(batch["points"].float()).invariant
        pred = self.head(z)
        target = batch["targets"].float()
        metrics: dict[str, float] = {}
        if self.blocks:
            loss, per_block = physical_block_mse(pred, target, self.blocks)
            metrics.update({f"block_{k}": float(v.detach()) for k, v in per_block.items()})
        else:
            loss = (pred - target).square().mean()
        if self.corr_weight > 0.0:
            corr = physical_correlation_loss(pred, target)
            loss = loss + self.corr_weight * corr
            metrics["corr_loss"] = float(corr.detach())
        metrics["loss"] = float(loss.detach())
        return loss, metrics


@register_method("forecast")
class ForecastMethod(TrainMethod):
    """Embedding trajectory forecasting (deterministic MSE or low-rank Gaussian NLL)."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        fc = cfg["forecaster"]
        self.model = EmbeddingForecaster(**fc)

    def step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        history = batch["history"].float()
        future = batch["future"].float()
        out = self.model(history)
        mse = (out["mean"] - future).square().mean()
        if "std" in out:
            loss = low_rank_gaussian_nll(out["mean"], out["std"], out["factor"], future)
            return loss, {"loss": float(loss.detach()), "mse": float(mse.detach())}
        return mse, {"loss": float(mse.detach()), "mse": float(mse.detach())}


@register_method("bcr")
class BCRMethod(TrainMethod):
    """Boundary-tapered coordinate denoising objective."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        bc = cfg.get("bcr", {})
        self.encoder = build_encoder(cfg)
        self.io = EncoderAdapter(self.encoder)
        dim = resolve_encoder_output_dim(self.encoder)
        self.noise_std = float(bc.get("noise_std", 0.05))
        self.radius = float(bc.get("radius", 1.0))
        self.num_points = int(bc["num_points"])
        self.head = _mlp(dim, self.num_points * 3, int(bc.get("hidden", 256)))

    def step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        clean = batch["points"].float()
        eps = torch.randn_like(clean) * self.noise_std
        z = self.io.encode(clean + eps).invariant
        pred = self.head(z).reshape_as(clean)
        loss = bcr_denoising_loss(pred, eps, clean, self.radius)
        return loss, {"loss": float(loss.detach())}


@register_method("reconstruction")
class ReconstructionMethod(TrainMethod):
    """Point-cloud autoencoder using Chamfer distance."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        rc = cfg.get("reconstruction", {})
        self.encoder = build_encoder(cfg)
        self.io = EncoderAdapter(self.encoder)
        dim = resolve_encoder_output_dim(self.encoder)
        self.num_points = int(rc["num_points"])
        self.decoder = _mlp(dim, self.num_points * 3, int(rc.get("hidden", 256)))

    def step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        pts = batch["points"].float()
        z = self.io.encode(pts).invariant
        recon = self.decoder(z).reshape_as(pts)
        loss = chamfer_distance(recon, pts)
        return loss, {"loss": float(loss.detach())}


def build_method(cfg: dict[str, Any]) -> TrainMethod:
    name = str(cfg.get("method", "supervised")).strip().lower()
    if name in ("rate_memory_wm", "rmwm") and name not in METHODS:
        from src.training_methods.rate_memory_wm import RateMemoryWorldModelMethod  # noqa: F401

    if name not in METHODS:
        raise KeyError(f"Unknown method {name!r}. Registered: {sorted(METHODS)}")
    return METHODS[name](cfg)


class Trainer:
    """Minimal extensible Pure-PyTorch training loop with AMP, checkpointing, and Tracker."""

    def __init__(
        self,
        method: TrainMethod,
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        min_lr: float = 1e-6,
        epochs: int = 50,
        warmup_epochs: int = 0,
        grad_clip: float = 5.0,
        amp: bool = False,
        device: str | None = None,
        output_dir: str | Path = "outputs/train",
        tracker: Tracker | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.method = method.to(self.device)
        self.epochs = int(epochs)
        self.grad_clip = float(grad_clip)
        self.amp = bool(amp) and self.device.type == "cuda"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tracker = tracker or NullTracker()

        self.optimizer = torch.optim.AdamW(self.method.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, self.epochs - int(warmup_epochs)), eta_min=float(min_lr)
        )
        if int(warmup_epochs) > 0:
            warm = torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=0.1, total_iters=int(warmup_epochs))
            self.scheduler: Any = torch.optim.lr_scheduler.SequentialLR(
                self.optimizer, [warm, cosine], milestones=[int(warmup_epochs)]
            )
        else:
            self.scheduler = cosine

    def _run_epoch(self, loader: DataLoader, *, train: bool) -> dict[str, float]:
        self.method.train(train)
        totals: dict[str, float] = {}
        count = 0
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for batch in loader:
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                    loss, metrics = self.method.step(batch)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.grad_clip > 0:
                        nn.utils.clip_grad_norm_(self.method.parameters(), self.grad_clip, error_if_nonfinite=True)
                    self.optimizer.step()
                bs = len(next(iter(batch.values())))
                for k, v in metrics.items():
                    totals[k] = totals.get(k, 0.0) + float(v) * bs
                count += bs
        return {k: v / max(1, count) for k, v in totals.items()}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        *,
        resume: str | Path | None = None,
    ) -> dict[str, Any]:
        start_epoch = 0
        best_val = float("inf")
        if resume is not None and Path(resume).exists():
            ckpt = torch.load(resume, map_location=self.device, weights_only=False)
            self.method.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                self.scheduler.load_state_dict(ckpt["scheduler"])
                torch.set_rng_state(ckpt["rng_cpu"].cpu())
                if self.device.type == "cuda":
                    torch.cuda.set_rng_state(ckpt["rng_device"].cpu(), self.device)
            start_epoch = int(ckpt["epoch"]) + 1
            best_val = float(ckpt.get("best_val", best_val))

        history: list[dict[str, Any]] = []
        for epoch in range(start_epoch, self.epochs):
            tr = self._run_epoch(train_loader, train=True)
            va = self._run_epoch(val_loader, train=False) if val_loader is not None else {}
            self.scheduler.step()

            row = {"epoch": epoch, "lr": float(self.optimizer.param_groups[0]["lr"])}
            row.update({f"train/{k}": v for k, v in tr.items()})
            row.update({f"val/{k}": v for k, v in va.items()})
            history.append(row)
            self.tracker.log(row, step=epoch)

            payload = {
                "epoch": epoch,
                "model": self.method.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "rng_cpu": torch.get_rng_state(),
                "rng_device": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                "best_val": best_val,
            }
            save_torch(self.output_dir / "last.pt", payload)
            score = va.get("loss", tr["loss"])
            if score < best_val:
                best_val = score
                payload["best_val"] = best_val
                save_torch(self.output_dir / "best.pt", payload)

        summary = {"best_val": best_val, "epochs": self.epochs, "last": history[-1] if history else {}}
        save_json(self.output_dir / "history.json", history)
        save_json(self.output_dir / "summary.json", summary)
        self.tracker.summary(summary)
        self.tracker.close()
        return summary


def train_from_config(cfg: dict[str, Any] | str | Path, *, arrays: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run a Pure-PyTorch training method from a config dict or JSON/YAML path."""
    c = load_config(cfg, resolve_tokens=True) if isinstance(cfg, (str, Path)) else dict(cfg)
    if str(c.get("method", "")).strip().lower() in ("rate_memory_wm", "rmwm"):
        from src.training_methods.rate_memory_wm import run_rmwm_experiment, run_rmwm_sweep

        if c.get("grid") and arrays is None:
            runs = run_rmwm_sweep(c)
            return {"completed_runs": len(runs), "rows": [r["summary_row"] for r in runs]}
        return run_rmwm_experiment(c, arrays=arrays)

    if c.get("seed") is not None:
        torch.manual_seed(int(c["seed"]))
    out = resolve_path(c.get("output_dir") or c.get("output") or "outputs/train")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "resolved_config.json", c)

    train_loader, val_loader, _ = build_dataloaders(c.get("data", {}), arrays=arrays)
    method = build_method(c)
    tracker = make_tracker(c, output_dir=out)
    opt = c.get("optim", {})
    trainer = Trainer(
        method,
        lr=float(opt.get("lr", 1e-3)),
        weight_decay=float(opt.get("weight_decay", 1e-4)),
        min_lr=float(opt.get("min_lr", 1e-6)),
        epochs=int(c.get("epochs", 50)),
        warmup_epochs=int(opt.get("warmup_epochs", 0)),
        grad_clip=float(opt.get("grad_clip", 5.0)),
        amp=bool(c.get("amp", False)),
        device=c.get("device"),
        output_dir=out,
        tracker=tracker,
    )
    return trainer.fit(train_loader, val_loader, resume=c.get("resume"))
