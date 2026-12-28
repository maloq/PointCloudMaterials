"""Atom-resolved Lagrangian dynamics at the archive clock."""
NAME = "LagWM"
VERSION = "7.0"
STEP_PS = 0.1
HISTORY = 16
HORIZON = 960


def timing(steps=HORIZON):
    return dict(step_ps=STEP_PS, operator_step_ps=STEP_PS, history_steps=HISTORY,
                history_frames=HISTORY + 1, history_ps=HISTORY * STEP_PS,
                forecast_steps=steps, forecast_ps=steps * STEP_PS)


from .config import LagConfig
from .state import ParticleState, physical, dimensionless_context
from .model import LagrangianWorldModel
from .simulate import LagrangianSimulator, chunked_rollout

__all__ = ["NAME", "VERSION", "STEP_PS", "HISTORY", "HORIZON", "timing", "LagConfig",
           "ParticleState", "physical", "dimensionless_context", "LagrangianWorldModel",
           "LagrangianSimulator", "chunked_rollout"]
