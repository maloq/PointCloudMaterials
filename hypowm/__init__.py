"""HypoWM v8.0. Instantaneous phase-space hypothesis library."""
from .config import HypoConfig
from .model import CoherentPhaseOperator, Transition, calibrate_operator
from .state import PhaseState, dt_from_u, make_state, physical, tau_kin, u_from_dt
from .score import (OracleItem, adaptive_rollout, coherence_diagnostics, coherence_loss,
                    energy_score_loss, oracle_relative_error, semigroup_ck_loss, transition_distance)

VERSION = "8.0"
