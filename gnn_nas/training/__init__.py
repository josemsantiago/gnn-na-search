"""
Training utilities for NAS performance prediction.

Provides loss functions and evaluation metrics.

Author: Jose Santiago Echevarria
"""

from gnn_nas.training.metrics import compute_metrics, RankCorrelation, top_k_accuracy, top_k_precision, mean_reciprocal_rank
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

__all__ = [
    "compute_metrics",
    "RankCorrelation",
    "top_k_accuracy",
    "top_k_precision",
    "mean_reciprocal_rank",
    "ListMLELoss",
    "PairwiseRankingLoss",
    "ApproxNDCGLoss",
    "UnifiedNASLoss",
    "WeightedMSELoss",
    "HingeRankingLoss",
    "TopKAccuracyLoss",
    "CurriculumLoss",
]
