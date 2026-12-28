"""Serializable architecture and training settings."""
import math
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class LagConfig:
    scalar_mem: int = 40
    vector_mem: int = 8
    context_dim: int = 5
    substeps: int = 2
    graph_capacity: int = 64
    fast_kernels: bool = True
    tau_min_ps: float = 0.1
    tau_max_ps: float = 96.0
    gate_mod_max: float = 1.5
    ib_beta: float = 1.e-3
    ib_init_weight: float = 1.
    ib_cauchy_tau: float = 0.5
    ib_balance_freq: bool = True
    ib_balance_dof: bool = True
    kl_floor: float = 0.5
    stochastic_mode: str = "correlated_mixture"
    noise_vectors: int = 4
    jump_scalars: int = 1
    psr_weight: float = 0.15
    psr_rff_pairs: int = 32
    psr_lags: tuple[int, ...] = (1, 4, 16)
    psr_mmd_weight: float = 0.25
    psr_max_anchors: int = 16
    eps_net_cells: int = 32
    local_codebook_cells: int = 32
    spatial_weight_floor: float = 0.35
    spatial_decay_steps: float = 64.
    spatial_weight_cap: float = 8.
    relational_species: bool = True
    species_sig_dim: int = 4
    replay_segment: int = 16
    grad_h_clip: float = 1.
    use_philox_seeds: bool = True

    def __post_init__(self):
        for f in fields(self):
            x = getattr(self, f.name)
            if f.type in (bool, int) and type(x) is not f.type:
                raise ValueError(f.name)
            if f.type is float and not math.isfinite(x):
                raise ValueError(f.name)
        if (self.scalar_mem, self.vector_mem, self.context_dim, self.species_sig_dim,
                self.noise_vectors, self.jump_scalars) != (40, 8, 5, 4, 4, 1):
            raise ValueError("Incompatible kernel or packed state widths")
        if self.graph_capacity not in (32, 64) or self.stochastic_mode not in (
                "correlated_mixture", "rk2_flow"):
            raise ValueError("Invalid graph capacity or stochastic mode")
        if not 0 < self.tau_min_ps <= self.tau_max_ps <= 200:
            raise ValueError("Invalid memory times")
        if min(self.replay_segment, self.substeps, self.psr_rff_pairs, self.psr_max_anchors,
               self.local_codebook_cells, self.eps_net_cells, self.spatial_weight_cap) < 1:
            raise ValueError("Invalid counts or weight cap")
        if not 0 <= self.kl_floor <= 1 or not 0 <= self.spatial_weight_floor <= 1:
            raise ValueError("Floors must be in [0,1]")
        if self.spatial_decay_steps <= 0 or min(self.ib_beta, self.ib_init_weight,
                self.gate_mod_max, self.psr_weight, self.psr_mmd_weight, self.grad_h_clip) < 0:
            raise ValueError("Invalid loss or gate settings")
        if not self.psr_lags or tuple(sorted(set(self.psr_lags))) != self.psr_lags or any(
                type(k) is not int or k <= 0 for k in self.psr_lags):
            raise ValueError("Expected strictly increasing positive integer lags")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if "psr_lags" in data:
            data["psr_lags"] = tuple(data["psr_lags"])
        return cls(**data)
