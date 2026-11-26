"""Unified ForecastModel composition and factory across all Ni experiments."""
import torch
from torch import nn

from ..config import measurement_spec, window_spec
from .predictors import BlockFlow, HistoryEncoder, MemoryMDN
from .representations import Representation, attach_temporal_heads
from .support import MeasurementSupport


class ForecastModel(nn.Module):
    """Composed representation + optional support/context encoder + trajectory predictor.

    Public contract:
      - encode(x) -> latent/support/direct state
      - decode(z) -> central target_dim measurements
      - rollout(historyx, steps, particles, seed, deterministic=False, flow_steps=None) -> (z, decoded)
      - dense(current) -> smooth-observable short-time trajectory (when teacher head exists)
    """

    def __init__(
        self,
        *,
        arm,
        dimension,
        target_dim,
        structural_dim,
        smooth_dim,
        regional_dim,
        teacher_steps,
        representation=None,
        support=None,
        context_encoder=None,
        predictor=None,
        dense_head=None,
    ):
        super().__init__()
        self.arm = arm
        self.dimension = int(dimension)
        self.target_dim = int(target_dim)
        self.structural_dim = int(structural_dim)
        self.smooth_dim = int(smooth_dim)
        self.regional_dim = int(regional_dim)
        self.teacher_steps = int(teacher_steps)
        self.representation = representation
        self.support = support
        self.context_encoder = context_encoder
        self.predictor = predictor
        self.dense_head = dense_head

    def encode(self, x):
        if self.support is not None:
            return self.support.encode(x)
        if self.representation is not None:
            return self.representation.encode(x)
        return x[..., :self.target_dim]

    def decode(self, z):
        if self.support is not None:
            return self.support.decode(z)
        if self.representation is not None:
            return self.representation.decode(z)
        return z

    def make_context(self, history):
        z = self.context_encoder(history)
        return torch.cat((z, z.mean(1, keepdim=True).expand(-1, self.predictor.horizon, -1)), 1)

    def features(self, history):
        return self.context_encoder(history).mean(1)

    def dense(self, current):
        sm = slice(self.structural_dim, self.target_dim)
        z = torch.cat((
            torch.zeros_like(current[..., :self.structural_dim]),
            current[..., sm],
            current.new_zeros(len(current), self.regional_dim),
        ), -1)[:, None]
        delta = self.dense_head(self.context_encoder(z)[:, 0]).reshape(-1, self.teacher_steps, self.smooth_dim)
        return current[:, None, sm] + delta

    @torch.no_grad()
    def rollout(self, historyx, steps, particles, seed, *, deterministic=False, flow_steps=None):
        if isinstance(self.predictor, BlockFlow):
            if self.context_encoder is not None:
                z = self.predictor.sample(
                    historyx, particles, seed,
                    deterministic=deterministic, flow_steps=flow_steps,
                    context_fn=self.make_context,
                )[:, :, :steps]
            else:
                h = self.encode(historyx)
                z = self.predictor.sample(
                    h, particles, seed,
                    deterministic=deterministic, flow_steps=flow_steps,
                )[:, :, :steps]
            return z, self.decode(z)

        h = self.encode(historyx)
        h = h[:, None].expand(-1, particles, -1, -1).flatten(0, 1)
        rng = torch.Generator(device=h.device).manual_seed(int(seed))
        future = []
        for _ in range(steps):
            nxt = self.predictor.mean(h) if deterministic else self.predictor.sample(h, rng)
            future.append(nxt)
            h = torch.cat((h[:, 1:], nxt[:, None]), 1)
        z = torch.stack(future, 1).reshape(len(historyx), particles, steps, -1)
        return z, self.decode(z)


def build_model(c, arm, bank=None):
    """Construct the exact composed ForecastModel declared by config + arm."""
    wspec, mspec = window_spec(c), measurement_spec(c)
    mcfg, fcfg = c['model'], c['flow']
    tcfg = c['training']

    is_ordering = 'history_frames' in arm
    rep_kind = arm.get('representation', arm.get('kind', 'direct'))
    pred_kind = arm.get('predictor', 'block' if is_ordering else 'mdn')

    support = None
    representation = None
    context_encoder = None
    dense_head = None

    if is_ordering:
        dim = mspec.target_dim
        width = int(fcfg['width'])
        context_encoder = HistoryEncoder(
            mspec.combined_dim, width, int(fcfg['heads']),
            layers=int(mcfg['history_encoder_layers']),
            bottleneck=bool(arm.get('bottleneck', False)),
            rope_base=float(fcfg['rope_base']),
            eps=float(fcfg['eps']),
        )
        predictor = BlockFlow(
            dim, fcfg,
            history=int(arm['history_frames']),
            horizon=wspec.horizon,
            cond_dim=width,
            history_noise=float(arm.get('history_noise', 0.0)),
        )
        if arm.get('teacher', 'none') != 'none':
            dense_head = nn.Sequential(
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, int(tcfg['teacher_steps']) * mspec.smooth_dim),
            )
    else:
        if arm.get('measurement_support', False):
            scfg = c['support']
            support = MeasurementSupport(
                bank,
                epsilon=scfg['epsilon'],
                tolerance=scfg['tolerance'],
                scale_floor=scfg['scale_floor'],
                bounds_version=c['measurements']['bounds_version'],
            )
        if rep_kind == 'direct':
            dim = mspec.target_dim
        else:
            dim = int(mcfg['latent'])
            in_dim = int(arm.get('input_dimension',
                                 mspec.combined_dim if arm.get('scale') in ('local', 'r8', 'r12', 'r20') and 'base_run' in c and 'spatial_run' not in c else mspec.target_dim))
            representation = Representation(
                rep_kind,
                in_dim,
                mspec.target_dim,
                int(mcfg['width']),
                dim,
                mlp_depth=int(mcfg['mlp_depth']),
                vae_logvar_clamp=tuple(mcfg['vae_logvar_clamp']),
            )
            if rep_kind in ('selftica', 'fmrc_forward', 'fmrc_bidirectional') and arm.get('source_arm') is None:
                attach_temporal_heads(representation, c['representation'])

        if pred_kind == 'block':
            predictor = BlockFlow(
                dim, fcfg,
                history=wspec.history,
                horizon=wspec.horizon,
                history_noise=float(arm.get('history_noise', fcfg['history_noise'])),
            )
        else:
            predictor = MemoryMDN(
                dim, int(mcfg['width']), int(mcfg['mixtures']),
                mode=arm.get('memory', 'four_frame'),
                history_frames=wspec.history,
                mlp_depth=int(mcfg['mlp_depth']),
                scale_floor=float(mcfg['mdn_scale_floor']),
                history_noise=float(arm.get('history_noise', 0.0)),
                filter_decays=tuple(mcfg['filter_decays']),
            )

    return ForecastModel(
        arm=arm,
        dimension=dim,
        target_dim=mspec.target_dim,
        structural_dim=mspec.structural_dim,
        smooth_dim=mspec.smooth_dim,
        regional_dim=mspec.regional_dim,
        teacher_steps=int(tcfg['teacher_steps']),
        representation=representation,
        support=support,
        context_encoder=context_encoder,
        predictor=predictor,
        dense_head=dense_head,
    )
