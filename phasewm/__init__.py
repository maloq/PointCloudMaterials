"""Standalone phase-space dynamics and short-restart supervision."""
from .config import STEP_PS, PhaseConfig, PhaseState, ProtocolControl, grid_cells, state_to_physical
from .mdl import BasisLinear, ModulatedLinear, bounded_code, hypothesis_mdl_bits, total_mdl_bits
from .model import InteractionField, LawEncoder, PhaseOperator
from .objectives import (ContinuationCritic, ContinuationValue, Path, calibrate_scales,
                         collective_energy_score, greybox_mechanics_loss, phase_loss,
                         physical_path, state_path)
from .oracle import Branches, FastEAMOracle, Pair
from .simulate import PhaseSimulator, chunked_rollout, load_model
from .hierarchy import (FieldRecord, HMZPhaseWM, HierarchicalSimulator, MZProjector, PlanBridge,
                        TemporalFieldOperator, deposit_cic, gather_cic, deposit_tsc, gather_tsc, stack_records)
from .scoring import multiscale_kernel_score

NAME = "PhaseWM"
VERSION = "8.3"
HISTORY = 16
HORIZON = 960


def timing(steps=HORIZON):
    return dict(step_ps=STEP_PS, operator_step_ps=STEP_PS, history_steps=HISTORY,
                history_frames=HISTORY + 1, history_ps=HISTORY * STEP_PS,
                forecast_steps=steps, forecast_ps=steps * STEP_PS)


__all__ = [
    "NAME", "VERSION", "HISTORY", "HORIZON", "timing",
    "HMZPhaseWM", "HierarchicalSimulator", "MZProjector", "PlanBridge", "FieldRecord",
    "TemporalFieldOperator", "deposit_cic", "gather_cic", "stack_records", "multiscale_kernel_score",
    "grid_cells", "deposit_tsc", "gather_tsc", "BasisLinear", "hypothesis_mdl_bits",
    "PhaseSimulator", "chunked_rollout", "load_model",
    "STEP_PS", "PhaseConfig", "PhaseState", "ProtocolControl", "state_to_physical",
    "ModulatedLinear", "bounded_code", "total_mdl_bits", "InteractionField",
    "LawEncoder", "PhaseOperator", "ContinuationCritic", "ContinuationValue", "Path",
    "calibrate_scales", "collective_energy_score", "greybox_mechanics_loss", "phase_loss",
    "physical_path", "state_path", "Branches", "FastEAMOracle", "Pair",
]
