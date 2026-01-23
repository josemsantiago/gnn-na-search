"""
Training infrastructure for GNN-NAS.

This module provides a complete training pipeline including:
- Trainer: Main training loop with early stopping, checkpointing, logging
- Loss functions: Comprehensive collection for regression and ranking
- Loss registry: Factory pattern for loss creation and discovery
- Metrics: Comprehensive evaluation metrics including ranking correlations

Author: Jose Santiago Echevarria
"""

from gnn_nas.training.trainer import Trainer
from gnn_nas.training.metrics import compute_metrics, RankCorrelation
from gnn_nas.training.losses import (
    ListMLELoss,
    PairwiseRankingLoss,
    ApproxNDCGLoss,
    UnifiedNASLoss,
    WeightedMSELoss,
    HingeRankingLoss,
    TopKAccuracyLoss,
    CurriculumLoss,
)
from gnn_nas.training.loss_registry import (
    LossRegistry,
    LossOutput,
    BaseLoss,
    create_loss,
    list_available_losses,
    get_recommended_loss,
)

__all__ = [
    # Trainer
    "Trainer",
    # Metrics
    "compute_metrics",
    "RankCorrelation",
    # Loss Registry (Factory Pattern)
    "LossRegistry",
    "LossOutput",
    "BaseLoss",
    "create_loss",
    "list_available_losses",
    "get_recommended_loss",
    # Individual Loss Classes (for direct import)
    "ListMLELoss",
    "PairwiseRankingLoss",
    "ApproxNDCGLoss",
    "UnifiedNASLoss",
    "WeightedMSELoss",
    "HingeRankingLoss",
    "TopKAccuracyLoss",
    "CurriculumLoss",
]
