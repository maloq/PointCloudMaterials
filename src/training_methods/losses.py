"""Modular loss library for SSL, supervised geometry, forecasting, and denoising."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# VICReg & VISReg
# ---------------------------------------------------------------------------


def vicreg_terms(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
    std_target: float = 1.0,
    std_eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Standard VICReg (invariance + variance + covariance) with diagnostics."""
    z1, z2 = z1.float(), z2.float()
    sim = (z1 - z2).square().mean()
    var_terms, cov_terms = [], []
    for z in (z1, z2):
        c = z - z.mean(0)
        std = torch.sqrt(c.var(dim=0, unbiased=True) + std_eps)
        var_terms.append(F.relu(std_target - std).mean())
        cov = (c.T @ c) / max(1, len(z) - 1)
        off = cov - torch.diag(cov.diagonal())
        cov_terms.append(off.square().sum() / z.shape[1])
    var = 0.5 * (var_terms[0] + var_terms[1])
    cov = 0.5 * (cov_terms[0] + cov_terms[1])
    total = sim_coeff * sim + std_coeff * var + cov_coeff * cov
    return total, {"invariance": sim, "variance": var, "covariance": cov}


def visreg_terms(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    visreg_lambda: float = 0.4,
    scale_coeff: float = 1.0,
    shape_coeff: float = 0.5,
    center_coeff: float = 0.1,
    num_projections: int = 4096,
    std_eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sliced Wasserstein-2 isotropic Gaussianization (VISReg)."""
    z_views = torch.stack((z1.float(), z2.float()), dim=0)  # (2, B, D)
    _, n, d = z_views.shape
    global_mean = z_views.mean(dim=0, keepdim=True)
    pred_loss = (z_views - global_mean).square().mean()

    mu = z_views.mean(dim=1, keepdim=True)
    center_loss = mu.square().mean()

    z_centered = z_views - mu
    std = z_centered.norm(dim=1).div(math.sqrt(float(n))) + std_eps
    scale_loss = (std - 1.0).square().mean()

    z_norm = z_centered / std.detach().unsqueeze(1)
    slices = F.normalize(torch.randn((d, int(num_projections)), device=z_views.device, dtype=torch.float32), dim=0)
    p_sorted = torch.matmul(z_norm, slices).sort(dim=1).values
    q = torch.arange(1, n + 1, device=z_views.device, dtype=torch.float32) / float(n + 1)
    target = (torch.erfinv(2.0 * q - 1.0) * math.sqrt(2.0)).view(1, n, 1)
    shape_loss = (p_sorted - target).square().mean()

    reg_loss = scale_coeff * scale_loss + shape_coeff * shape_loss + center_coeff * center_loss
    total = (1.0 - visreg_lambda) * pred_loss + visreg_lambda * reg_loss
    return total, {
        "visreg_pred": pred_loss,
        "visreg_reg": reg_loss,
        "visreg_scale": scale_loss,
        "visreg_shape": shape_loss,
        "visreg_center": center_loss,
    }


class VICRegLoss(nn.Module):
    """Configurable VICReg / VISReg projector and loss module."""

    def __init__(
        self,
        input_dim: int,
        *,
        embed_dim: int = 512,
        projector_mode: str = "mlp",
        objective: str = "vicreg",
        sim_coeff: float = 25.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        std_target: float = 1.0,
        std_eps: float = 1e-4,
        visreg_lambda: float = 0.4,
        visreg_num_projections: int = 4096,
        visreg_scale_coeff: float = 1.0,
        visreg_shape_coeff: float = 0.5,
        visreg_center_coeff: float = 0.1,
        visreg_std_eps: float = 1e-6,
        weight: float = 1.0,
    ):
        super().__init__()
        self.objective = objective.lower()
        self.weight = float(weight)
        self.sim_coeff = float(sim_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.std_target = float(std_target)
        self.std_eps = float(std_eps)
        self.visreg_lambda = float(visreg_lambda)
        self.visreg_num_projections = int(visreg_num_projections)
        self.visreg_scale_coeff = float(visreg_scale_coeff)
        self.visreg_shape_coeff = float(visreg_shape_coeff)
        self.visreg_center_coeff = float(visreg_center_coeff)
        self.visreg_std_eps = float(visreg_std_eps)

        if projector_mode == "identity":
            self.projector: nn.Module = nn.Identity()
        elif projector_mode == "linear":
            self.projector = nn.Linear(input_dim, embed_dim)
        else:
            self.projector = nn.Sequential(
                nn.Linear(input_dim, embed_dim),
                nn.BatchNorm1d(embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dim, embed_dim),
                nn.BatchNorm1d(embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dim, embed_dim, bias=False),
            )

    def forward(self, h1: torch.Tensor, h2: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        z1, z2 = self.projector(h1), self.projector(h2)
        if self.objective == "visreg":
            loss, stats = visreg_terms(
                z1,
                z2,
                visreg_lambda=self.visreg_lambda,
                scale_coeff=self.visreg_scale_coeff,
                shape_coeff=self.visreg_shape_coeff,
                center_coeff=self.visreg_center_coeff,
                num_projections=self.visreg_num_projections,
                std_eps=self.visreg_std_eps,
            )
        else:
            loss, stats = vicreg_terms(
                z1,
                z2,
                sim_coeff=self.sim_coeff,
                std_coeff=self.std_coeff,
                cov_coeff=self.cov_coeff,
                std_target=self.std_target,
                std_eps=self.std_eps,
            )
        return self.weight * loss, stats


# ---------------------------------------------------------------------------
# SwAV (Sinkhorn-Knopp prototypes)
# ---------------------------------------------------------------------------


class SwAVLoss(nn.Module):
    """Swapped assignment prediction over normalized prototypes."""

    def __init__(
        self,
        input_dim: int,
        *,
        projection_dim: int = 128,
        hidden_dim: int = 256,
        num_prototypes: int = 64,
        temperature: float = 0.1,
        epsilon: float = 0.05,
        sinkhorn_iterations: int = 3,
        prior_type: str = "uniform",
        prior_exponent: float = 1.0,
        prior_probs: list[float] | None = None,
        weight: float = 1.0,
    ):
        super().__init__()
        self.weight = float(weight)
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.projector = (
            nn.Linear(input_dim, projection_dim)
            if hidden_dim == 0
            else nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, projection_dim),
            )
        )
        self.prototypes = nn.Linear(projection_dim, num_prototypes, bias=False)
        if prior_type == "custom" and prior_probs is not None:
            prior = torch.tensor(prior_probs, dtype=torch.float32)
        elif prior_type == "powerlaw":
            prior = torch.arange(1, num_prototypes + 1, dtype=torch.float32).pow(-float(prior_exponent))
        else:
            prior = torch.ones(num_prototypes, dtype=torch.float32)
        self.register_buffer("prior", prior / prior.sum())

    @torch.no_grad()
    def _sinkhorn(self, scores: torch.Tensor) -> torch.Tensor:
        q = torch.exp((scores.float() - scores.float().max(dim=-1, keepdim=True).values) / self.epsilon).T  # (K, B)
        q = q / q.sum().clamp_min(1e-12)
        k, b = q.shape
        target_r = self.prior.to(q).unsqueeze(1)
        for _ in range(self.sinkhorn_iterations):
            q = q * (target_r / q.sum(dim=1, keepdim=True).clamp_min(1e-12))
            q = q / (q.sum(dim=0, keepdim=True).clamp_min(1e-12) * b)
        return (q * b).T  # (B, K)

    def forward(self, views: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w = F.normalize(self.prototypes.weight, dim=-1)
        logits = [F.normalize(self.projector(v).float(), dim=-1) @ w.T for v in views]
        codes = [self._sinkhorn(s) for s in logits]
        losses = []
        for i, q_i in enumerate(codes):
            for j, s_j in enumerate(logits):
                if i != j:
                    losses.append(-(q_i * F.log_softmax(s_j / self.temperature, dim=-1)).sum(-1).mean())
        loss = torch.stack(losses).mean()
        entropy = -(codes[0].mean(0) * codes[0].mean(0).clamp_min(1e-8).log()).sum()
        return self.weight * loss, {"swav": loss, "swav_entropy": entropy}


# ---------------------------------------------------------------------------
# FactorVAE total-correlation regularizer
# ---------------------------------------------------------------------------


class FactorVAELoss(nn.Module):
    """Adversarial total-correlation penalty (FactorVAE)."""

    def __init__(
        self,
        input_dim: int,
        *,
        gamma: float = 10.0,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()
        self.gamma = float(gamma)
        layers: list[nn.Module] = []
        width = input_dim
        for _ in range(num_layers):
            layers.extend([nn.Linear(width, hidden_dim), nn.LeakyReLU(0.2, inplace=True)])
            width = hidden_dim
        layers.append(nn.Linear(width, 2))
        self.discriminator = nn.Sequential(*layers)

    @staticmethod
    def permute_dims(z: torch.Tensor) -> torch.Tensor:
        b, d = z.shape
        idx = torch.stack([torch.randperm(b, device=z.device) for _ in range(d)], dim=1)
        return z.gather(0, idx)

    def discriminator_loss(self, z: torch.Tensor) -> torch.Tensor:
        z_det = z.detach().float()
        z_perm = self.permute_dims(z_det)
        logits_real = self.discriminator(z_det)
        logits_perm = self.discriminator(z_perm)
        return 0.5 * (
            F.cross_entropy(logits_real, torch.zeros(len(z_det), dtype=torch.long, device=z.device))
            + F.cross_entropy(logits_perm, torch.ones(len(z_perm), dtype=torch.long, device=z.device))
        )

    def tc_penalty(self, z: torch.Tensor) -> torch.Tensor:
        for p in self.discriminator.parameters():
            p.requires_grad_(False)
        logits = self.discriminator(z.float())
        for p in self.discriminator.parameters():
            p.requires_grad_(True)
        return self.gamma * (logits[:, 0] - logits[:, 1]).mean()


# ---------------------------------------------------------------------------
# LeJEPA / SIGReg & Epiplexity
# ---------------------------------------------------------------------------


def sigreg_loss(z: torch.Tensor, *, num_slices: int = 256, t_max: float = 3.0, n_points: int = 17) -> torch.Tensor:
    """Epps-Pulley sliced univariate normality test (SIGReg / LeJEPA)."""
    z = z.float()
    dirs = torch.randn((z.shape[1], int(num_slices)), device=z.device)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = z @ dirs  # (B, S)
    t = torch.linspace(0.0, float(t_max), int(n_points), device=z.device)  # (P,)
    angles = proj.unsqueeze(-1) * t  # (B, S, P)
    ecf_real = angles.cos().mean(0)
    ecf_imag = angles.sin().mean(0)
    target = torch.exp(-0.5 * t.square())
    diff = (ecf_real - target).square() + ecf_imag.square()
    weight = torch.exp(-0.5 * t.square())
    return torch.trapz(diff * weight, t, dim=-1).mean()


def ridge_map(h: torch.Tensor, rho: float = 3.0) -> torch.Tensor:
    with torch.no_grad():
        h = h.double()
        h = (h - h.mean(0)) / h.std(0, unbiased=False).clamp_min(1e-6) / math.sqrt(h.shape[1])
        eye = torch.eye(h.shape[1], device=h.device, dtype=h.dtype)
        q, r = torch.linalg.qr(torch.cat((h, math.sqrt(rho) * eye)), mode="reduced")
        return torch.linalg.solve_triangular(r, q[: len(h)].T, upper=True)


def epiplexity(z: torch.Tensor, h: torch.Tensor, *, rho: float = 3.0, gain: float = 30.0, normalize: bool = True) -> torch.Tensor:
    """Scale-controlled ridge/logdet epiplexity score against a reservoir `h`."""
    centered = z.double() - z.double().mean(0)
    if normalize:
        centered = centered / torch.sqrt(centered.square().mean() + 1e-4)
    w = ridge_map(h, rho=rho) @ centered
    matrix = torch.eye(w.shape[0], device=w.device, dtype=w.dtype) + gain * (w @ w.T)
    factor = torch.linalg.cholesky(matrix)
    return (torch.log(torch.diagonal(factor)).sum() / math.log(2.0)).float()


# ---------------------------------------------------------------------------
# Point-cloud reconstruction (Chamfer & Sinkhorn)
# ---------------------------------------------------------------------------


def chamfer_distance(pred: torch.Tensor, target: torch.Tensor, *, reduction: str = "mean") -> torch.Tensor:
    pred_sq = pred.square().sum(-1, keepdim=True)
    targ_sq = target.square().sum(-1).unsqueeze(1)
    d = torch.sqrt((pred_sq + targ_sq - 2.0 * torch.bmm(pred, target.transpose(1, 2))).clamp_min(0.0) + 1e-8)
    dist = (d.min(dim=2)[0].sum(1) + d.min(dim=1)[0].sum(1)) if reduction == "sum" else (d.min(dim=2)[0].mean(1) + d.min(dim=1)[0].mean(1))
    return dist.mean()


def sinkhorn_distance(pred: torch.Tensor, target: torch.Tensor, *, blur: float = 0.02, p: int = 2, scaling: float = 0.5) -> torch.Tensor:
    import geomloss

    mins = torch.minimum(pred.amin(dim=1), target.amin(dim=1))
    maxs = torch.maximum(pred.amax(dim=1), target.amax(dim=1))
    diameter = max(float(torch.linalg.norm(maxs - mins, dim=-1).max().item()), float(blur), 1e-6)
    loss = geomloss.SamplesLoss(loss="sinkhorn", p=int(p), blur=float(blur), scaling=float(scaling), diameter=diameter, backend="tensorized")
    return loss(pred, target).mean()


# ---------------------------------------------------------------------------
# Boundary-tapered denoising (BCR) & physical supervision
# ---------------------------------------------------------------------------


def boundary_taper(r: torch.Tensor, radius: float, *, inner_frac: float = 0.75) -> torch.Tensor:
    u = ((r / float(radius) - inner_frac) / max(1e-6, 1.0 - inner_frac)).clamp(0.0, 1.0)
    return 0.5 * (1.0 + torch.cos(math.pi * u))


def bcr_denoising_loss(
    pred_noise: torch.Tensor,
    noise: torch.Tensor,
    positions: torch.Tensor,
    radius: float,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    r = positions.norm(dim=-1)
    w = boundary_taper(r, radius)
    if mask is not None:
        w = w * mask.to(w.dtype)
    w = w * (r > 1e-8).to(w.dtype)
    err = ((pred_noise - noise).square().sum(-1) * w).sum(-1) / (3.0 * w.sum(-1).clamp_min(1e-12))
    return err.mean()


def physical_block_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    blocks: dict[str, tuple[int, int]],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    per_block = {name: (pred[..., a:b] - target[..., a:b]).square().mean() for name, (a, b) in blocks.items()}
    return torch.stack(list(per_block.values())).mean(), per_block


def physical_correlation_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    x = pred.float() - pred.float().mean(0)
    y = target.float() - target.float().mean(0)
    vx, vy = x.square().mean(0), y.square().mean(0)
    active = vy > 1e-6
    corr = (x * y).mean(0) / torch.sqrt((vx + 1e-8) * (vy + 1e-8))
    return ((1.0 - corr) * active).sum() / active.sum().clamp_min(1)


# ---------------------------------------------------------------------------
# Low-rank Gaussian & path mixture
# ---------------------------------------------------------------------------


def low_rank_gaussian_nll(mean: torch.Tensor, std: torch.Tensor, factor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dist = torch.distributions.LowRankMultivariateNormal(mean, factor, std.square())
    return -dist.log_prob(target).mean() / target.shape[-1]


class PathMixtureHead(nn.Module):
    """Low-rank Gaussian mixture head over multi-lag future trajectories."""

    def __init__(self, state_dim: int, out_dim: int, *, components: int = 4, rank: int = 2, hidden: int = 128, min_std: float = 0.05):
        super().__init__()
        self.components = int(components)
        self.rank = int(rank)
        self.out_dim = int(out_dim)
        self.min_std = float(min_std)
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.components * (1 + self.out_dim * (2 + self.rank))),
        )

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.net(state).reshape(len(state), self.components, -1)
        logits = raw[..., 0]
        mean, scale, factor = torch.split(raw[..., 1:], [self.out_dim, self.out_dim, self.out_dim * self.rank], -1)
        diag = (F.softplus(scale) + self.min_std).square()
        factor = 0.1 * factor.reshape(len(state), self.components, self.out_dim, self.rank)
        return {"logits": logits, "mean": mean, "diagonal": diag, "factor": factor}


def joint_mixture_nll(pred: dict[str, torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    truth = target.flatten(1)
    dist = torch.distributions.LowRankMultivariateNormal(pred["mean"], pred["factor"], pred["diagonal"])
    comp_lp = dist.log_prob(truth[:, None])
    return -torch.logsumexp(F.log_softmax(pred["logits"], -1) + comp_lp, -1) / truth.shape[-1]


def mixture_mean(pred: dict[str, torch.Tensor]) -> torch.Tensor:
    return (pred["logits"].softmax(-1)[..., None] * pred["mean"]).sum(1)
