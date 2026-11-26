"""Direct and autoregressive residual forecasters for embedding trajectories."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def frame_steps(duration_ps: float, cadence_ps: float) -> int:
    return max(1, int(round(float(duration_ps) / float(cadence_ps))))


def bin_edges(horizons_ps: list[float] | tuple[float, ...], cadence_ps: float) -> list[int]:
    return [0] + [frame_steps(h, cadence_ps) for h in horizons_ps]


def bin_means(path: torch.Tensor, edges: list[int]) -> torch.Tensor:
    return torch.stack([path[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class EmbeddingForecaster(nn.Module):
    """Forecast future embedding bins or full trajectories from a history window."""

    def __init__(
        self,
        dim: int,
        history_steps: int,
        cadence_ps: float,
        horizons_ps: list[float] | tuple[float, ...],
        *,
        architecture: str = "gru",
        target: str = "bin_means",
        distribution: str = "deterministic",
        history_mode: str = "real",
        width: int = 256,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        covariance_rank: int = 4,
        minimum_std: float = 0.05,
        ar_initial_state: str = "anchor",
    ):
        super().__init__()
        self.dim = int(dim)
        self.history_steps = int(history_steps)
        self.edges = bin_edges(horizons_ps, cadence_ps)
        self.target = target
        self.output_steps = len(horizons_ps) if target == "bin_means" else self.edges[-1]
        self.distribution = distribution
        self.history_mode = history_mode
        self.kind = architecture
        self.ar_initial_state = ar_initial_state
        self.rank = int(covariance_rank)
        self.minimum_std = float(minimum_std)

        self.input = nn.Linear(2 * self.dim + 1, width)
        if architecture == "mlp":
            self.history = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(self.history_steps * width, width),
                nn.GELU(),
                ResidualBlock(width, dropout),
            )
        elif architecture in ("gru", "mean_residual_gru", "autoregressive_gru"):
            self.history = nn.GRU(
                width, width, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0
            )
        elif architecture == "transformer":
            layer = nn.TransformerEncoderLayer(
                width, heads, 4 * width, dropout, batch_first=True, norm_first=True, activation="gelu"
            )
            self.history = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

        times = torch.arange(1, self.edges[-1] + 1, dtype=torch.float32) * float(cadence_ps)
        if target == "bin_means":
            times = torch.stack([times[a:b].mean() for a, b in zip(self.edges[:-1], self.edges[1:])])
        t = times / float(horizons_ps[-1])
        self.register_buffer("future_time", torch.stack((t, t**2, torch.sin(math.pi * t), torch.cos(math.pi * t)), -1))
        self.register_buffer(
            "past_time",
            (torch.arange(self.history_steps, dtype=torch.float32) - self.history_steps + 1)
            * float(cadence_ps)
            / float(horizons_ps[-1]),
        )

        self.decoder = nn.Sequential(nn.Linear(width + 4, width), nn.GELU(), ResidualBlock(width, dropout))
        self.mean_head = nn.Linear(width, self.dim)
        nn.init.normal_(self.mean_head.weight, std=0.001)
        nn.init.zeros_(self.mean_head.bias)

        if architecture == "autoregressive_gru":
            self.step_cell = nn.GRUCell(self.dim + width + 4, width)
        if distribution == "low_rank_gaussian":
            self.std_head = nn.Linear(width, self.dim)
            self.factor_head = nn.Linear(width, self.dim * self.rank)
            nn.init.normal_(self.factor_head.weight, std=0.001)
            nn.init.zeros_(self.factor_head.bias)

    def forward(self, history: torch.Tensor, *, teacher_future: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        anchor = history[:, -1:]
        if self.history_mode == "anchor":
            history = anchor.expand_as(history)
        elif self.history_mode == "mean":
            history = history.mean(1, keepdim=True).expand_as(history)
        delta = torch.cat((torch.zeros_like(history[:, :1]), history[:, 1:] - history[:, :-1]), 1)
        t_past = self.past_time[None, :, None].expand(len(history), -1, 1).to(history)
        encoded_in = self.input(torch.cat((history, delta, t_past), -1))

        if self.kind == "mlp":
            context = self.history(encoded_in)
        elif self.kind == "transformer":
            context = self.history(encoded_in)[:, -1]
        else:
            _, h = self.history(encoded_in)
            context = h[-1]

        base = history.mean(1, keepdim=True) if self.kind == "mean_residual_gru" else anchor
        ft = self.future_time[None].expand(len(history), -1, -1).to(history)

        if self.kind == "autoregressive_gru":
            state = history.mean(1) if self.ar_initial_state == "history_mean" else anchor[:, 0]
            hidden = context
            steps = []
            for s in range(self.output_steps):
                hidden = self.step_cell(torch.cat((state, context, ft[:, s]), -1), hidden)
                state = state + self.mean_head(hidden)
                steps.append(state)
                if teacher_future is not None:
                    state = teacher_future[:, s]
            mean = torch.stack(steps, 1)
            return {"mean": mean}

        dec = self.decoder(torch.cat((context[:, None].expand(-1, self.output_steps, -1), ft), -1))
        mean = base + self.mean_head(dec)
        out = {"mean": mean}
        if self.distribution == "low_rank_gaussian":
            out["std"] = F.softplus(self.std_head(dec)) + self.minimum_std
            out["factor"] = self.factor_head(dec).reshape(len(history), self.output_steps, self.dim, self.rank)
        return out
