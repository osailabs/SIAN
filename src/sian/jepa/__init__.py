"""LeJEPA + SIGReg self-supervised learning components for SIAN."""

from sian.jepa.masking import compute_tile_edge_energy, sample_ui_block_masks
from sian.jepa.predictors import ActionDynamicsPredictor, DynamicsPrediction, SpatialJepaPredictor
from sian.jepa.sigreg import SIGRegLoss, representation_diagnostics
from sian.jepa.trainer import JepaLossOutput, SianJepaPretrainer

__all__ = [
    "ActionDynamicsPredictor",
    "DynamicsPrediction",
    "JepaLossOutput",
    "SIGRegLoss",
    "SianJepaPretrainer",
    "SpatialJepaPredictor",
    "compute_tile_edge_energy",
    "representation_diagnostics",
    "sample_ui_block_masks",
]
