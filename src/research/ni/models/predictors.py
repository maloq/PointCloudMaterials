"""Trajectory predictors: BlockFlow (GVP interpolant), HistoryEncoder, and MemoryMDN."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .representations import mlp


def _noise_like(value, generator=None):
    return torch.randn(value.shape, device=value.device, dtype=value.dtype, generator=generator)


class AttentionBlock(nn.Module):
    """LaM-SLidE parallel attention/MLP block with RoPE and Q/K RMSNorm."""

    def __init__(self, width, heads, *, rope_base=10000.0, eps=1e-6):
        super().__init__()
        self.width = int(width)
        self.heads = int(heads)
        self.eps = float(eps)
        head_dim = self.width // self.heads
        self.linear1 = nn.Linear(self.width, 5 * self.width)
        self.linear2 = nn.Linear(3 * self.width, self.width)
        self.query_scale = nn.Parameter(torch.ones(head_dim))
        self.key_scale = nn.Parameter(torch.ones(head_dim))
        self.register_buffer(
            'frequency',
            torch.exp(-math.log(rope_base) * torch.arange(0, head_dim, 2) / head_dim),
        )

    def _rope(self, value):
        angles = torch.arange(value.shape[-2], device=value.device)[:, None] * self.frequency
        even, odd = value.float()[..., 0::2], value.float()[..., 1::2]
        rotated = torch.stack(
            (even * angles.cos() - odd * angles.sin(), even * angles.sin() + odd * angles.cos()),
            -1,
        )
        return rotated.flatten(-2).to(value.dtype)

    def forward(self, tokens):
        qkv, hidden = self.linear1(tokens).split((3 * self.width, 2 * self.width), -1)
        q, k, v = qkv.reshape(len(tokens), tokens.shape[1], 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q = (q.float() * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + self.eps) * self.query_scale).to(v.dtype)
        k = (k.float() * torch.rsqrt(k.float().square().mean(-1, keepdim=True) + self.eps) * self.key_scale).to(v.dtype)
        attn = F.scaled_dot_product_attention(self._rope(q), self._rope(k), v)
        attn = attn.transpose(1, 2).reshape(*tokens.shape)
        return self.linear2(torch.cat((attn, F.gelu(hidden, approximate='tanh')), -1))


class LatentLayer(nn.Module):
    """Alternating spatial/temporal DiT-modulated layer for single-token latent sequences."""

    def __init__(self, width, heads, *, rope_base=10000.0, eps=1e-6, singleton_spatial_attention=True):
        super().__init__()
        self.singleton_spatial_attention = bool(singleton_spatial_attention)
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=eps)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        if self.singleton_spatial_attention:
            self.spatial = AttentionBlock(width, heads, rope_base=rope_base, eps=eps)
        else:
            self.spatial = nn.Sequential(
                nn.Linear(width, 2 * width),
                nn.GELU(approximate='tanh'),
                nn.Linear(2 * width, width),
            )
        self.temporal = AttentionBlock(width, heads, rope_base=rope_base, eps=eps)

    def forward(self, tokens, embedding):
        s_shift, s_scale, s_gate, t_shift, t_scale, t_gate = self.modulation(embedding)[:, None].chunk(6, -1)
        hidden = self.norm(tokens) * (1.0 + s_scale) + s_shift
        if self.singleton_spatial_attention:
            hidden = self.spatial(hidden.reshape(-1, 1, tokens.shape[-1])).reshape_as(tokens)
        else:
            hidden = self.spatial(hidden)
        tokens = tokens + s_gate * hidden
        hidden = self.norm(tokens) * (1.0 + t_scale) + t_shift
        return tokens + t_gate * self.temporal(hidden)


class HistoryEncoder(nn.Module):
    """Observed-history attention encoder for arbitrary history length and input width."""

    def __init__(self, input_dim, width, heads, *, layers=2, bottleneck=False,
                 rope_base=10000.0, eps=1e-6):
        super().__init__()
        self.bottleneck = bool(bottleneck)
        self.projection = nn.Linear(input_dim, width)
        self.norms = nn.ModuleList([nn.LayerNorm(width, eps=eps) for _ in range(layers)])
        self.layers = nn.ModuleList([
            AttentionBlock(width, heads, rope_base=rope_base, eps=eps) for _ in range(layers)
        ])
        self.final = nn.LayerNorm(width, eps=eps)

    def forward(self, x):
        z = self.projection(x)
        for norm, layer in zip(self.norms, self.layers):
            z = z + layer(norm(z))
        z = self.final(z)
        if self.bottleneck:
            z = z.mean(1, keepdim=True).expand_as(z)
        return z


class BlockFlow(nn.Module):
    """GVP data-prediction interpolant for a complete conditioned block.

    Supports arbitrary history length, optional external context dimension (e.g.
    from HistoryEncoder), and per-call flow_steps override without mutating state.
    """

    def __init__(self, dimension, flow_cfg, *, history=None, horizon=None,
                 cond_dim=None, history_noise=None):
        super().__init__()
        self.dimension = int(dimension)
        self.history = int(flow_cfg['history'] if history is None else history)
        self.horizon = int(flow_cfg['horizon'] if horizon is None else horizon)
        self.flow_steps = int(flow_cfg['flow_steps'])
        self.history_noise = float(flow_cfg['history_noise'] if history_noise is None else history_noise)
        self.t_min = float(flow_cfg['t_min'])
        self.t_max = float(flow_cfg['t_max'])
        self.fourier_scale = float(flow_cfg['fourier_scale'])
        width = int(flow_cfg['width'])
        heads = int(flow_cfg['heads'])
        freqs = int(flow_cfg['fourier_freqs'])
        rope_base = float(flow_cfg['rope_base'])
        eps = float(flow_cfg['eps'])
        cond_width = self.dimension if cond_dim is None else int(cond_dim)

        self.register_buffer('location', torch.zeros(self.dimension))
        self.register_buffer('scale', torch.ones(self.dimension))
        self.register_buffer(
            'flow_frequencies',
            torch.exp(-math.log(rope_base) * torch.arange(freqs) / freqs),
        )
        self.register_buffer(
            'conditioning_mask',
            torch.cat((torch.ones(self.history), torch.zeros(self.horizon))).long(),
        )
        self.input_projection = nn.Linear(self.dimension, width)
        self.condition_projection = nn.Linear(cond_width, width)
        self.flow_embedding = nn.Sequential(nn.Linear(2 * freqs, width), nn.SiLU(), nn.Linear(width, width))
        self.token_kind = nn.Embedding(2, width)
        self.layers = nn.ModuleList([
            LatentLayer(
                width, heads, rope_base=rope_base, eps=eps,
                singleton_spatial_attention=flow_cfg['singleton_spatial_attention'],
            )
            for _ in range(int(flow_cfg['layers']))
        ])
        self.output_norm = nn.LayerNorm(width, elementwise_affine=False, eps=eps)
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.output = nn.Linear(width, self.dimension)

    def make_context(self, history, *, generator=None, corrupt=True):
        context = (history.float() - self.location) / self.scale
        if corrupt and self.history_noise:
            context = context + self.history_noise * _noise_like(context, generator)
        future_context = context.mean(1, keepdim=True).expand(-1, self.horizon, -1)
        return torch.cat((context, future_context), 1)

    def _prediction(self, interpolated, flow_time, context):
        phase = self.fourier_scale * flow_time.float()[:, None] * self.flow_frequencies[None]
        embedding = self.flow_embedding(torch.cat((phase.cos(), phase.sin()), -1))
        tokens = (
            self.input_projection(interpolated)
            + self.condition_projection(context)
            + self.token_kind(self.conditioning_mask)[None]
        )
        for layer in self.layers:
            tokens = layer(tokens, embedding)
        shift, scale = self.output_modulation(embedding)[:, None].chunk(2, -1)
        return self.output(self.output_norm(tokens) * (1.0 + scale) + shift).float()

    def _velocity(self, interpolated, flow_time, context):
        angle = 0.5 * math.pi * flow_time[:, None, None]
        prediction = self._prediction(interpolated, flow_time, context)
        return 0.5 * math.pi * (prediction - angle.sin() * interpolated) / angle.cos()

    def training_prediction(self, history_state, target, *, weights=None, context=None):
        clean = (torch.cat((history_state, target), 1).float() - self.location) / self.scale
        source = torch.randn_like(clean)
        span = self.t_max - self.t_min
        flow_time = self.t_min + span * torch.rand(len(history_state), device=history_state.device)
        angle = 0.5 * math.pi * flow_time[:, None, None]
        interpolated = angle.sin() * clean + angle.cos() * source
        cond = self.make_context(history_state) if context is None else context
        estimated = self._prediction(interpolated, flow_time, cond)
        squared = (estimated - clean).square()
        error = squared.mean(-1) if weights is None else (squared * weights).sum(-1)
        loss = error.mean()
        prediction = self.location + self.scale * estimated[:, self.history:]
        return prediction, loss, dict(
            data_prediction_mse=loss,
            clean_prediction_mse=(prediction - target).square().mean(),
        )

    def _integrate(self, generated, context, *, flow_steps=None):
        n_points = self.flow_steps if flow_steps is None else int(flow_steps)
        step = (self.t_max - self.t_min) / (n_points - 1)
        for index in range(n_points - 1):
            flow_time = torch.full(
                (len(generated),), self.t_min + index * step, device=generated.device,
            )
            generated = generated + step * self._velocity(generated, flow_time, context)
        return generated

    @torch.no_grad()
    def sample(self, history, particles, seed, *, deterministic=False, flow_steps=None, context_fn=None):
        batch = len(history)
        expanded = history[:, None].expand(-1, particles, -1, -1).flatten(0, 1)
        generator = torch.Generator(device=history.device).manual_seed(int(seed))
        if context_fn is not None:
            context = context_fn(expanded)
        else:
            context = self.make_context(expanded, generator=generator, corrupt=not deterministic)
        shape = (len(expanded), self.history + self.horizon, self.dimension)
        generated = torch.zeros(shape, device=history.device, dtype=torch.float32)
        if not deterministic:
            generated = _noise_like(generated, generator)
        generated = self._integrate(generated, context, flow_steps=flow_steps)
        future = self.location + self.scale * generated[:, self.history:]
        return future.reshape(batch, particles, self.horizon, self.dimension)


class MemoryMDN(nn.Module):
    """Gaussian mixture density over standardized latent increments with configurable memory."""

    def __init__(
        self,
        dimension,
        width,
        mixtures,
        *,
        mode='four_frame',
        history_frames=4,
        mlp_depth=2,
        scale_floor=0.02,
        history_noise=0.0,
        filter_decays=(0.5, 0.8, 0.95),
    ):
        super().__init__()
        self.dimension = int(dimension)
        self.mixtures = int(mixtures)
        self.mode = mode
        self.history_frames = int(history_frames)
        self.scale_floor = float(scale_floor)
        self.history_noise = float(history_noise)
        outputs = self.mixtures * (1 + 2 * self.dimension)
        self.register_buffer('location', torch.zeros(self.dimension))
        self.register_buffer('scale', torch.ones(self.dimension))

        if mode == 'current':
            self.network = mlp(self.dimension, width, outputs, depth=mlp_depth)
        elif mode == 'four_frame':
            self.network = mlp(self.history_frames * self.dimension, width, outputs, depth=mlp_depth)
        elif mode == 'gru':
            self.memory = nn.GRU(self.dimension, width, batch_first=True)
            self.network = mlp(self.dimension + width, width, outputs, depth=mlp_depth)
        else:  # 'filters'
            decays = torch.tensor(filter_decays, dtype=torch.float32)
            n_inc = self.history_frames - 1
            weights = decays[:, None] ** torch.arange(n_inc - 1, -1, -1)
            self.register_buffer('filter_weights', weights / weights.sum(-1, keepdim=True))
            self.network = mlp((1 + len(decays)) * self.dimension, width, outputs, depth=mlp_depth)

    def distribution(self, history, *, generator=None, corrupt=True):
        normalized = (history.float() - self.location) / self.scale
        if corrupt and self.history_noise:
            normalized = normalized + self.history_noise * _noise_like(normalized, generator)
        current = normalized[..., -1, :]
        if self.mode == 'current':
            features = current
        elif self.mode == 'four_frame':
            features = normalized.flatten(-2)
        else:
            increments = normalized[..., 1:, :] - normalized[..., :-1, :]
            if self.mode == 'gru':
                _, memory = self.memory(increments.reshape(-1, increments.shape[-2], self.dimension))
                memory = memory[-1].reshape(*current.shape[:-1], -1)
            else:
                memory = torch.einsum('kt,...td->...kd', self.filter_weights, increments).flatten(-2)
            features = torch.cat((current, memory), -1)
        values = self.network(features).float()
        logits = values[..., :self.mixtures]
        means, scales = values[..., self.mixtures:].reshape(
            *values.shape[:-1], self.mixtures, 2 * self.dimension,
        ).chunk(2, -1)
        return logits, means, F.softplus(scales) + self.scale_floor

    def log_prob(self, history, following):
        logits, means, scales = self.distribution(history)
        delta = (following.float() - history[..., -1, :].float()) / self.scale
        gaussian = -0.5 * (
            ((delta[..., None, :] - means) / scales).square()
            + 2.0 * scales.log()
            + math.log(2.0 * math.pi)
        ).sum(-1)
        return torch.logsumexp(logits.log_softmax(-1) + gaussian, -1)

    def sample(self, history, generator):
        logits, means, scales = self.distribution(history, generator=generator)
        comp = torch.multinomial(
            logits.softmax(-1).reshape(-1, self.mixtures), 1, generator=generator,
        ).flatten()
        idx = torch.arange(len(comp), device=history.device)
        mean = means.reshape(-1, self.mixtures, self.dimension)[idx, comp]
        scale = scales.reshape(-1, self.mixtures, self.dimension)[idx, comp]
        delta = (mean + scale * _noise_like(mean, generator)).reshape(*history.shape[:-2], self.dimension)
        return history[..., -1, :] + self.scale * delta

    def mean(self, history):
        logits, means, _ = self.distribution(history, corrupt=False)
        delta = (logits.softmax(-1)[..., None] * means).sum(-2)
        return history[..., -1, :] + self.scale * delta
