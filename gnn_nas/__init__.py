"""
GNN-NAS: Neural Architecture Search using Graph Neural Networks

A research-grade implementation for predicting neural network performance
using Graph Neural Networks without training the candidate architectures.

Key Features:
- Multiple GNN architectures (GIN, GAT, GCN) with unified API
- Support for NAS-Bench-101 and NAS-Bench-201 benchmarks
- Comprehensive loss functions with registry pattern
- Uncertainty quantification (MC Dropout, ensembles, calibration)
- Model explainability and feature attribution
- Cross-benchmark transfer learning support

This framework implements state-of-the-art approaches for NAS predictor
training, achieving 0.9865 Spearman correlation on NAS-Bench-101.

Author: Jose Santiago Echevarria
"""

# Set environment variables FIRST before any imports that might load TensorFlow/protobuf
import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

__version__ = "0.3.0"
__author__ = "Jose Santiago Echevarria"

# Constants and configuration
from gnn_nas.constants import (
    NASBench101,
    NASBench201,
    NASBench301,
    ModelDefaults,
    TrainingDefaults,
    get_benchmark_constants,
    get_default_config,
)

# Custom exceptions
from gnn_nas.exceptions import (
    GNNNASException,
    DataError,
    DataNotFoundError,
    ModelError,
    ModelConfigurationError,
    TrainingError,
    SearchError,
    ErrorAggregator,
)

# Core data components - NAS-Bench-101
from gnn_nas.data import (
    NASBench101Dataset,
    ArchitectureGraph,
    architecture_to_graph,
    create_data_loaders,
)

# Core data components - NAS-Bench-201
from gnn_nas.data import (
    NASBench201Dataset,
    NASBench201API,
    create_nasbench201_loaders,
)

# Advanced feature extractors
from gnn_nas.data import (
    TopologicalFeatureExtractor,
    SpectralFeatureExtractor,
    InformationTheoreticFeatureExtractor,
    NTKFeatureExtractor,
    UnifiedFeatureExtractor,
)

# Model architectures (direct import)
from gnn_nas.models import (
    GINPredictor,
    GATPredictor,
    GCNPredictor,
    MultiScaleGIN,
    SpectralRegularizedGIN,
    VIBRegularizedGIN,
)

# Model registry (factory pattern)
from gnn_nas.models.registry import (
    ModelRegistry,
    create_model,
    list_available_models,
)

# Training infrastructure
from gnn_nas.training import (
    Trainer,
    compute_metrics,
    ListMLELoss,
    UnifiedNASLoss,
    WeightedMSELoss,
    CurriculumLoss,
)

# Loss registry (factory pattern)
from gnn_nas.training import (
    LossRegistry,
    create_loss,
    list_available_losses,
    get_recommended_loss,
)

# Search algorithms
from gnn_nas.search import EvolutionarySearch, RandomSearch

# Evaluation and analysis
from gnn_nas.evaluation import (
    # Visualization
    plot_training_history,
    plot_predictions_vs_truth,
    # Explainability
    GradientFeatureImportance,
    ErrorAnalyzer,
    PredictionExplainer,
    # Uncertainty
    MCDropoutUncertainty,
    DeepEnsembleUncertainty,
    UnifiedUncertaintyEstimator,
    CalibrationAnalyzer,
)

__all__ = [
    # Version info
    "__version__",
    "__author__",
    # Constants
    "NASBench101",
    "NASBench201",
    "NASBench301",
    "ModelDefaults",
    "TrainingDefaults",
    "get_benchmark_constants",
    "get_default_config",
    # Exceptions
    "GNNNASException",
    "DataError",
    "DataNotFoundError",
    "ModelError",
    "ModelConfigurationError",
    "TrainingError",
    "SearchError",
    "ErrorAggregator",
    # Data - NAS-Bench-101
    "NASBench101Dataset",
    "ArchitectureGraph",
    "architecture_to_graph",
    "create_data_loaders",
    # Data - NAS-Bench-201
    "NASBench201Dataset",
    "NASBench201API",
    "create_nasbench201_loaders",
    # Feature extractors
    "TopologicalFeatureExtractor",
    "SpectralFeatureExtractor",
    "InformationTheoreticFeatureExtractor",
    "NTKFeatureExtractor",
    "UnifiedFeatureExtractor",
    # Models (direct)
    "GINPredictor",
    "GATPredictor",
    "GCNPredictor",
    "MultiScaleGIN",
    "SpectralRegularizedGIN",
    "VIBRegularizedGIN",
    # Model registry
    "ModelRegistry",
    "create_model",
    "list_available_models",
    # Training
    "Trainer",
    "compute_metrics",
    "ListMLELoss",
    "UnifiedNASLoss",
    "WeightedMSELoss",
    "CurriculumLoss",
    # Loss registry
    "LossRegistry",
    "create_loss",
    "list_available_losses",
    "get_recommended_loss",
    # Search
    "EvolutionarySearch",
    "RandomSearch",
    # Evaluation - Visualization
    "plot_training_history",
    "plot_predictions_vs_truth",
    # Evaluation - Explainability
    "GradientFeatureImportance",
    "ErrorAnalyzer",
    "PredictionExplainer",
    # Evaluation - Uncertainty
    "MCDropoutUncertainty",
    "DeepEnsembleUncertainty",
    "UnifiedUncertaintyEstimator",
    "CalibrationAnalyzer",
]
