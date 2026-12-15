"""State and environment are sampled once from the observed history."""

import torch
from torch import nn
from .motion import LAGS, MotionHistory
from .codes import ANGULAR, GROUPS, Irreps, gaussian, network

# Two sphere scales, with four scalar channels per scale.
OBS = 8 + 3 * GROUPS


class HistoryEncoder(Irreps):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        layers = 2 if cfg.memory else 1
        self.combine_scales = network(OBS, cfg.width, 2 * GROUPS)
        self.initial = network(OBS * 3, cfg.width, 2 * cfg.scalars + layers * GROUPS)
        self.environment = network(OBS * 2, cfg.width, 2 * cfg.environment)
        self.register_buffer(
            "delta_scale", torch.ones(len(LAGS), 2, 4 + ANGULAR), persistent=bool(cfg.motion_size)
        )
        with torch.random.fork_rng(devices=[]):
            self.motion = MotionHistory(cfg) if cfg.motion_size else None

    def forward(self, x, sample):
        short, wide = x[..., 4:].unbind(-2)
        scalars = x[..., :4].flatten(-2)
        features = torch.cat((scalars, self.invariants((short, wide))), -1)
        # Env-IB is one global sample per melt. No material labels or thermostat values.
        stats = torch.cat(
            (features.mean((1, 2)), features.var((1, 2), unbiased=False).add(1e-6).sqrt()), -1
        )
        mu, log = self.environment(stats).chunk(2, -1)
        env, bits = gaussian(mu, -1.5 + 2.5 * log.tanh(), sample)
        # A slow field is encoded jointly with the instantaneous state. There
        # is no saved prefix, recurrent buffer or skip from the input to the decoder.
        w = 0.5 + 0.5 * self.combine_scales(features).tanh()
        e = self.combine(w, (short, wide))
        pooled = torch.cat(
            (features[:, -1], features.mean(1), features[:, -1] - features[:, 0]), -1
        )
        d = self.cfg.scalars
        s, ls, le = self.initial(pooled).split([d, d, GROUPS * (1 + int(self.cfg.memory))], -1)
        # The observed residual has eight scalar channels, independent of latent width.
        s = s + torch.nn.functional.pad(scalars[:, -1], (0, d - 8))
        parts = [s, e[:, -1]]
        if self.cfg.memory:
            parts.append(e.mean(1))
        mu = torch.cat(parts, -1)
        log = torch.cat((ls, self.expand(le.unflatten(-1, (-1, GROUPS))).flatten(-2)), -1)
        if self.motion is not None:
            v, lv = self.motion(x, self.delta_scale)
            mu = torch.cat((mu, v), -1)
            log = torch.cat((log, lv), -1)
        z, rate = gaussian(
            mu, -2.0 + 3.0 * log.tanh(), sample, n_scalar=d, motion_size=self.cfg.motion_size
        )
        return z, env, rate, bits


class Decoder(Irreps):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        n = 3 * (1 + int(cfg.memory)) if cfg.spatial_decode else 2 + int(cfg.memory)
        scalar_terms = 3 if cfg.spatial_decode else 2
        self.net = network(
            scalar_terms * cfg.scalars + GROUPS * n * (n + 1) // 2, cfg.width, 8 + 2 * n * GROUPS
        )

    def forward(self, z, geo):
        z = z[..., : sum(self.cfg.core_layout)]
        s, e, *rest = z.split(self.cfg.core_layout, -1)
        if self.cfg.spatial_decode:
            near_s, near_e, *near_m = geo.neighbors(z).split(self.cfg.core_layout, -1)
            inner_s, inner_e, *inner_m = geo.inner_neighbors(z).split(self.cfg.core_layout, -1)
            terms = (e, near_e, *rest, *near_m, inner_e, *inner_m)
            scalars = (s, near_s, inner_s)
        else:
            near_s, near_e = geo.neighbors(z[..., : self.cfg.scalars + ANGULAR]).split(
                [self.cfg.scalars, ANGULAR], -1
            )
            terms = (e, near_e, *rest)
            scalars = (s, near_s)
        h = torch.cat((*scalars, self.invariants(terms)), -1)
        out = self.net(h)
        scalars = out[..., :8] + torch.nn.functional.pad(s, (0, 8 - self.cfg.scalars))
        short, wide = out[..., 8:].chunk(2, -1)
        a = e + self.combine(short, terms)
        b = 0.5 * (e + near_e) + self.combine(wide, terms)
        return torch.cat((scalars.unflatten(-1, (2, 4)), torch.stack((a, b), -2)), -1)
