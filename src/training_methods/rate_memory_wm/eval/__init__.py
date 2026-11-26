"""Autonomous rollout diagnostics: Wasserstein-2 pathways, Chapman-Kolmogorov, and memory norms."""
from .phase1_qc import run_phase1_lj3d_qc
from .rollout_metrics import evaluate_autonomous_rollouts, exact_empirical_wasserstein2_2d

__all__ = ["evaluate_autonomous_rollouts", "exact_empirical_wasserstein2_2d", "run_phase1_lj3d_qc"]
