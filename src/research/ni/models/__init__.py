"""Unified Ni model components: representations, supports, predictors, and composed ForecastModel."""
from .forecast import ForecastModel, build_model
from .predictors import AttentionBlock, BlockFlow, HistoryEncoder, LatentLayer, MemoryMDN
from .representations import (
    ConditionalMeasurementFlow,
    LinearVAMP,
    Representation,
    attach_temporal_heads,
    fit_flow_prior,
    mlp,
    representation_loss,
    vamp_score,
)
from .support import MeasurementSupport, bounds, validity_metrics

__all__ = [
    'AttentionBlock', 'BlockFlow', 'ConditionalMeasurementFlow', 'ForecastModel',
    'HistoryEncoder', 'LatentLayer', 'LinearVAMP', 'MeasurementSupport', 'MemoryMDN',
    'Representation', 'attach_temporal_heads', 'bounds', 'build_model', 'fit_flow_prior',
    'mlp', 'representation_loss', 'validity_metrics', 'vamp_score',
]
