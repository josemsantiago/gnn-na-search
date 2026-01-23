"""
Evaluation, visualization, and analysis tools for GNN-NAS.

This module provides comprehensive tools for:
- Training visualization and history plotting
- Prediction analysis and error examination
- Model explainability and feature attribution
- Uncertainty quantification and calibration
- Architecture search result analysis

Author: Jose Santiago Echevarria
"""

# Visualization
from gnn_nas.evaluation.visualize import (
    plot_training_history,
    plot_predictions_vs_truth,
    plot_search_history,
    plot_architecture_distribution,
)

# Explainability
from gnn_nas.evaluation.explainability import (
    GradientFeatureImportance,
    ErrorAnalyzer,
    ArchitectureSimilarity,
    PredictionExplainer,
    PredictionExplanation,
)

# Uncertainty Quantification
from gnn_nas.evaluation.uncertainty import (
    MCDropoutUncertainty,
    DeepEnsembleUncertainty,
    EvidentialHead,
    EvidentialLoss,
    CalibrationAnalyzer,
    DistanceBasedUncertainty,
    UnifiedUncertaintyEstimator,
    UncertaintyEstimate,
    CalibrationMetrics,
)

__all__ = [
    # Visualization
    "plot_training_history",
    "plot_predictions_vs_truth",
    "plot_search_history",
    "plot_architecture_distribution",
    # Explainability
    "GradientFeatureImportance",
    "ErrorAnalyzer",
    "ArchitectureSimilarity",
    "PredictionExplainer",
    "PredictionExplanation",
    # Uncertainty
    "MCDropoutUncertainty",
    "DeepEnsembleUncertainty",
    "EvidentialHead",
    "EvidentialLoss",
    "CalibrationAnalyzer",
    "DistanceBasedUncertainty",
    "UnifiedUncertaintyEstimator",
    "UncertaintyEstimate",
    "CalibrationMetrics",
]
