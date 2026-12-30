from dataclasses import dataclass


@dataclass(frozen=True)
class HypoConfig:
    hidden: int = 96
    code_dim: int = 16
    rank: int = 4
    graph_capacity: int = 64
    fast_kernels: bool = True
    u_min: float = .02
    u_max: float = 2.5
    u_mix: float = .5
    coh_ck_tol: float = .15
    coh_div_max: float = .75

    def __post_init__(self):
        if not (0 < self.u_min <= self.u_max and self.u_mix > 0):
            raise ValueError("Invalid reduced clock")
        if min(self.hidden, self.code_dim, self.rank) < 1 or self.graph_capacity not in (32, 64):
            raise ValueError("Invalid layer or neighbor capacity")
