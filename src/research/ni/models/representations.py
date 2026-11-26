"""Representations: LinearVAMP, MLP encoder/decoder, VAE/VAMP/SelfTICA/FMRC objectives."""
from itertools import chain

import numpy as np
import torch
from torch import nn


def mlp(in_dim, width, out_dim, *, depth=2):
    layers = [nn.Linear(in_dim, width), nn.SiLU()]
    for _ in range(depth - 1):
        layers.extend((nn.Linear(width, width), nn.SiLU()))
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


def vamp_score(present, future, ridge):
    """Regularized nonreversible VAMP-2 divided by latent dimension."""
    a = present.double() - present.double().mean(0)
    b = future.double() - future.double().mean(0)
    c00 = a.T @ a / len(a)
    c11 = b.T @ b / len(b)
    c01 = a.T @ b / len(a)
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    left = torch.linalg.cholesky(c00 + ridge * eye)
    right = torch.linalg.cholesky(c11 + ridge * eye)
    white = torch.linalg.solve_triangular(left, c01, upper=False)
    white = torch.linalg.solve_triangular(right, white.T, upper=False).T
    return white.square().sum() / a.shape[-1]


class LinearVAMP:
    """Two-sided float64 linear VAMP estimator with relative-eigenvalue cutoff."""

    def __init__(self, regularization=1e-6, eigenvalue_cutoff=1e-10, covariance_batch_size=65536):
        self.regularization = float(regularization)
        self.eigenvalue_cutoff = float(eigenvalue_cutoff)
        self.covariance_batch_size = int(covariance_batch_size)
        self.mean0_ = self.mean1_ = None
        self.whitening0_ = self.whitening1_ = None
        self.left_singular_vectors_ = self.right_singular_vectors_ = None
        self.singular_values_ = None
        self.ridge0_ = self.ridge1_ = None

    def _whitener(self, cov):
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        largest = float(eigvals[0])
        retained = eigvals > self.eigenvalue_cutoff * largest
        ridge = self.regularization * largest
        scales = 1.0 / np.sqrt(eigvals[retained] + ridge)
        return eigvecs[:, retained] * scales[None, :], ridge

    def fit(self, z0, z1):
        x0, x1 = np.asarray(z0), np.asarray(z1)
        n, d = x0.shape
        bs = self.covariance_batch_size
        sum0 = np.zeros(d, dtype=np.float64)
        sum1 = np.zeros(d, dtype=np.float64)
        for s in range(0, n, bs):
            sum0 += np.asarray(x0[s:s + bs], dtype=np.float64).sum(0)
            sum1 += np.asarray(x1[s:s + bs], dtype=np.float64).sum(0)
        mean0, mean1 = sum0 / n, sum1 / n
        c00 = np.zeros((d, d), dtype=np.float64)
        c11 = np.zeros_like(c00)
        c01 = np.zeros_like(c00)
        for s in range(0, n, bs):
            a = np.asarray(x0[s:s + bs], dtype=np.float64) - mean0
            b = np.asarray(x1[s:s + bs], dtype=np.float64) - mean1
            c00 += a.T @ a
            c11 += b.T @ b
            c01 += a.T @ b
        c00 = 0.5 * (c00 + c00.T) / n
        c11 = 0.5 * (c11 + c11.T) / n
        c01 /= n
        w0, r0 = self._whitener(c00)
        w1, r1 = self._whitener(c11)
        left, svals, right_t = np.linalg.svd(w0.T @ c01 @ w1, full_matrices=False)
        self.mean0_, self.mean1_ = mean0, mean1
        self.whitening0_, self.whitening1_ = w0, w1
        self.left_singular_vectors_, self.right_singular_vectors_ = left, right_t.T
        self.singular_values_ = svals
        self.ridge0_, self.ridge1_ = r0, r1
        return self

    @property
    def rank(self):
        return int(self.singular_values_.size)

    def left_singular_functions(self, values, dimension=None):
        dim = self.rank if dimension is None else int(dimension)
        return (np.asarray(values, dtype=np.float64) - self.mean0_) @ self.whitening0_ @ self.left_singular_vectors_[:, :dim]

    def right_singular_functions(self, values, dimension=None):
        dim = self.rank if dimension is None else int(dimension)
        return (np.asarray(values, dtype=np.float64) - self.mean1_) @ self.whitening1_ @ self.right_singular_vectors_[:, :dim]


class ConditionalMeasurementFlow(nn.Module):
    """FMRC conditional vector field conditioned on encoded state and flow coordinate s."""

    def __init__(self, target_dim, latent_dim, width, *, depth=3):
        super().__init__()
        layers = [nn.Linear(target_dim + latent_dim + 1, width), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend((nn.Linear(width, width), nn.ReLU()))
        layers.append(nn.Linear(width, target_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, interpolated, s, latent):
        return self.network(torch.cat((interpolated, s, latent), -1))


class Representation(nn.Module):
    """Encoder/decoder module decoupled from any trajectory predictor."""

    def __init__(
        self,
        kind,
        input_dim,
        target_dim,
        width,
        latent_dim,
        *,
        mlp_depth=2,
        vae_logvar_clamp=(-12.0, 8.0),
    ):
        super().__init__()
        self.kind = kind
        self.input_dimension = int(input_dim)
        self.target_dimension = int(target_dim)
        self.dimension = int(latent_dim)
        self.width = int(width)
        self.mlp_depth = int(mlp_depth)
        self.vae_logvar_clamp = (float(vae_logvar_clamp[0]), float(vae_logvar_clamp[1]))

        if kind in ('pca', 'linear_vamp'):
            self.register_buffer('linear_mean', torch.zeros(self.input_dimension))
            self.register_buffer('linear_matrix', torch.zeros(self.input_dimension, self.dimension))
        else:
            layers = [nn.Linear(self.input_dimension, self.width), nn.SiLU()]
            for _ in range(self.mlp_depth - 1):
                layers.extend((nn.Linear(self.width, self.width), nn.SiLU()))
            self.encoder = nn.Sequential(*layers)
            self.location = nn.Linear(self.width, self.dimension)
            if kind == 'vae':
                self.log_variance = nn.Linear(self.width, self.dimension)
        self.decoder = mlp(self.dimension, self.width, self.target_dimension, depth=self.mlp_depth)

    def posterior(self, x):
        hidden = self.encoder(x)
        lo, hi = self.vae_logvar_clamp
        return self.location(hidden), self.log_variance(hidden).clamp(lo, hi)

    def encode(self, x):
        if self.kind in ('pca', 'linear_vamp'):
            return (x - self.linear_mean) @ self.linear_matrix
        return self.location(self.encoder(x))

    def decode(self, z):
        return self.decoder(z)

    def reset_decoder(self, seed):
        device = next(self.parameters()).device
        devices = [device.index] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            self.decoder = mlp(
                self.dimension, self.width, self.target_dimension, depth=self.mlp_depth,
            ).to(device)

    def representation_parameters(self):
        params = [self.encoder.parameters(), self.location.parameters()]
        if self.kind == 'vae':
            params.extend((self.log_variance.parameters(), self.decoder.parameters()))
        elif self.kind == 'hybrid':
            params.append(self.decoder.parameters())
        if hasattr(self, 'representation_heads'):
            params.append(self.representation_heads.parameters())
        return list(chain(*params))


def attach_temporal_heads(rep, settings):
    """Attach SelfTICA or FMRC lag-indexed auxiliary heads onto a Representation."""
    keys = [f'lag{lag}' for lag in settings['lags']]
    if rep.kind == 'selftica':
        heads = {
            'predictor': nn.ModuleDict({
                key: nn.Linear(rep.dimension, rep.dimension, bias=False) for key in keys
            })
        }
    else:
        directions = ('future', 'past') if rep.kind == 'fmrc_bidirectional' else ('future',)
        flow_width = int(settings['flow_width'])
        flow_depth = int(settings['flow_depth'])
        heads = {
            direction: nn.ModuleDict({
                key: ConditionalMeasurementFlow(rep.target_dimension, rep.dimension, flow_width, depth=flow_depth)
                for key in keys
            })
            for direction in directions
        }
        rep.register_buffer('flow_prior_mean', torch.zeros(rep.target_dimension))
        rep.register_buffer('flow_prior_scale', torch.ones(rep.target_dimension))
        rep.register_buffer('flow_prior_fitted', torch.tensor(False))
    rep.representation_heads = nn.ModuleDict(heads)
    return rep


@torch.no_grad()
def fit_flow_prior(rep, training_targets):
    """Fit diagonal Gaussian prior on supplied training target measurements."""
    values = training_targets.reshape(-1, rep.target_dimension).double()
    scale, mean = torch.std_mean(values, dim=0, unbiased=False)
    rep.flow_prior_mean.copy_(mean)
    rep.flow_prior_scale.copy_(scale)
    rep.flow_prior_fitted.fill_(True)


def _selftica_loss(rep, present_latent, future_latent, key):
    with torch.autocast(device_type=present_latent.device.type, enabled=False):
        predicted = rep.representation_heads['predictor'][key](present_latent.float())
        sim = predicted @ future_latent.float().T
        positive = sim.diagonal().mean()
        off_diag = sim.square()
        off_diag.fill_diagonal_(0.0)
        n = len(present_latent)
        negative = off_diag.sum() / (n * (n - 1))
        loss = negative - 2.0 * positive
    return loss, dict(selftica_positive=positive, selftica_negative=negative)


def _fmrc_direction_loss(rep, head, latent, target, s, sigma):
    target = target.float()
    noise = rep.flow_prior_mean + rep.flow_prior_scale * torch.randn_like(target)
    interpolated = (1.0 - s) * noise + s * target
    if sigma:
        interpolated = interpolated + sigma * torch.randn_like(target)
    velocity = target - noise
    predicted = head(interpolated, s, latent)
    loss = (predicted.float() - velocity).square().sum(-1).mean()
    zero_mse = velocity.square().sum(-1).mean()
    return loss, zero_mse


def representation_loss(rep, present_in, future_in, present_target, *, weights, lag, settings):
    """Unified representation objective for VAE, VAMP, Hybrid, Shuffle, SelfTICA, and FMRC."""
    if rep.kind == 'vae':
        mean, logvar = rep.posterior(present_in)
        latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        recon = ((rep.decode(latent) - present_target).square() * weights).sum(-1).mean()
        kl = 0.5 * (mean.square() + logvar.exp() - 1.0 - logvar).mean()
        loss = recon + float(settings['beta']) * kl
        return loss, dict(
            reconstruction=recon.detach(),
            kl=kl.detach(),
            latent_variance=latent.float().var(0, unbiased=False).mean().detach(),
        )

    latent = rep.encode(present_in)
    if rep.kind in ('vamp', 'hybrid', 'shuffle'):
        future_latent = rep.encode(future_in)
        score = vamp_score(latent, future_latent, float(settings['ridge']))
        loss = -score
        metrics = dict(vamp_score=score.detach())
        if rep.kind == 'hybrid':
            recon = ((rep.decode(latent) - present_target).square() * weights).sum(-1).mean()
            loss = loss + float(settings['hybrid_recon_weight']) * recon
            metrics['reconstruction'] = recon.detach()
        metrics['latent_variance'] = latent.float().var(0, unbiased=False).mean().detach()
        return loss, metrics

    key = f'lag{lag}'
    if rep.kind == 'selftica':
        loss, metrics = _selftica_loss(rep, latent, rep.encode(future_in), key)
    else:
        sigma = float(settings['flow_path_sigma'])
        s = torch.rand((len(present_in), 1), device=present_in.device, dtype=torch.float32)
        tdim = rep.target_dimension
        loss, zero_mse = _fmrc_direction_loss(
            rep, rep.representation_heads['future'][key], latent, future_in[:, :tdim], s, sigma,
        )
        metrics = dict(flow_forward_squared_error=loss, flow_forward_zero_squared_error=zero_mse)
        if rep.kind == 'fmrc_bidirectional':
            rev, rev_zero = _fmrc_direction_loss(
                rep, rep.representation_heads['past'][key],
                rep.encode(future_in), present_in[:, :tdim], s, sigma,
            )
            loss = loss + rev
            metrics.update(flow_reverse_squared_error=rev, flow_reverse_zero_squared_error=rev_zero)

    metrics.update(
        representation_loss=loss,
        latent_variance=latent.float().var(0, unbiased=False).mean(),
        latent_mean_square=latent.float().square().mean(),
    )
    return loss, {k: v.detach() for k, v in metrics.items()}
