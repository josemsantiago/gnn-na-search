"""
Evaluation utilities for NAS performance prediction.

Provides baselines, publication figures, statistical tests, and uncertainty estimation.

Author: Jose Santiago Echevarria
"""

from gnn_nas.evaluation.baselines import (
    RandomForestBaseline,
    XGBoostBaseline,
    MLPBaseline,
    FlatFeatureExtractor,
)
from gnn_nas.evaluation.statistics import (
    bootstrap_ci,
    wilcoxon_test,
    bonferroni_correct,
    format_mean_std,
    format_mean_ci,
)
from gnn_nas.evaluation.figures import (
    plot_sample_efficiency,
    plot_prediction_scatter,
    plot_feature_importance,
    plot_search_convergence,
)
from gnn_nas.evaluation.uncertainty import (
    MCDropoutUncertainty,
    DeepEnsembleUncertainty,
    CalibrationAnalyzer,
    UncertaintyEstimate,
    CalibrationMetrics,
)

__all__ = [
    "RandomForestBaseline",
    "XGBoostBaseline",
    "MLPBaseline",
    "FlatFeatureExtractor",
    "bootstrap_ci",
    "wilcoxon_test",
    "bonferroni_correct",
    "format_mean_std",
    "format_mean_ci",
    "plot_sample_efficiency",
    "plot_prediction_scatter",
    "plot_feature_importance",
    "plot_search_convergence",
    "MCDropoutUncertainty",
    "DeepEnsembleUncertainty",
    "CalibrationAnalyzer",
    "UncertaintyEstimate",
    "CalibrationMetrics",
]
