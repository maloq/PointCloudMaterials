from dataclasses import dataclass

STEP_PS = 0.1


@dataclass(frozen=True)
class CleanConfig:
    history_frames: int = 17
    hidden: int = 96
    cutoff: float = 1.45
    max_neighbors: int = 64
    substeps: int = 4
    use_memory: bool = True
    z_law_dim: int = 16
    z_env_dim: int = 16
    z_max: float = 2.
    code_step: float = .05
    rank: int = 4
    noise_width: int = 16
    fast_kernels: bool = True
    multi_law: bool = False

    def __post_init__(self):
        if self.history_frames not in (1, 17) or self.noise_width < 4*self.substeps or self.cutoff <= .25:
            raise ValueError("Expected 1 or 17 frames and at least four innovation channels per substep, cutoff > .25")
        if min(self.hidden, self.cutoff, self.max_neighbors, self.substeps, self.rank,
               self.z_law_dim, self.z_env_dim, self.z_max, self.code_step) <= 0:
            raise ValueError("Dimensions, radius and code scales must be positive")

    def timing(self, steps):
        return dict(step_ps=STEP_PS, operator_step_ps=STEP_PS, history_frames=self.history_frames,
                    history_steps=self.history_frames-1, history_ps=(self.history_frames-1)*STEP_PS,
                    forecast_steps=steps, forecast_frames=steps, forecast_ps=steps*STEP_PS,
                    substeps=self.substeps, substep_ps=STEP_PS/self.substeps)
