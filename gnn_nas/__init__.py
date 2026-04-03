"""
FORGE: Factorized Operation-aware Regime-adaptive Graph Encoding

A framework for predicting neural architecture performance using adaptive
pair-conditioned gating grounded in Wiener/Tikhonov shrinkage estimation.

Core model: AFOIPredictor — bidirectional GNN with data-adaptive
pair-conditioned operation gating for NAS performance prediction.

Also includes: FOIPredictor (FOI v1, non-adaptive reference), GATESPredictor
(faithful reimplementation for fair comparison), and standard GNN baselines.

Supports: NAS-Bench-101, NAS-Bench-201, and extensible to other benchmarks.

Author: Jose Santiago Echevarria
"""

import os
import warnings

os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')

# Suppress protobuf deprecation warnings from third-party nasbench library
# (Google's NAS-Bench-101 uses old protobuf API, cannot be fixed on our end)
warnings.filterwarnings('ignore', category=DeprecationWarning, module='nasbench')
warnings.filterwarnings('ignore', category=DeprecationWarning, module='google.protobuf')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

__version__ = "2.0.0"
__author__ = "Jose Santiago Echevarria"

# Constants
from gnn_nas.constants import (
    NASBench101,
    NASBench201,
    ModelDefaults,
    TrainingDefaults,
)

# Exceptions
from gnn_nas.exceptions import (
    GNNNASException,
    DataError,
    DataNotFoundError,
    ModelError,
    ModelConfigurationError,
    TrainingError,
    ErrorAggregator,
)

# Models — our framework
from gnn_nas.models import (
    AFOIPredictor,
    AFOILayer,
    GateMode,
    FOIPredictor,
    FOILayer,
    add_virtual_node,
)

# Models — fair comparison
from gnn_nas.models import GATESPredictor

# Models — baselines
from gnn_nas.models import (
    GINPredictor,
    GATPredictor,
    GCNPredictor,
)

# Data
from gnn_nas.data import (
    ArchitectureGraph,
    architecture_to_graph,
    NASBenchOfficial,
    UnifiedFeatureExtractor,
)

# Training
from gnn_nas.training import (
    compute_metrics,
    HingeRankingLoss,
    WeightedMSELoss,
    ListMLELoss,
)

# Evaluation
from gnn_nas.evaluation import (
    RandomForestBaseline,
    XGBoostBaseline,
    MLPBaseline,
    bootstrap_ci,
    wilcoxon_test,
    plot_sample_efficiency,
    plot_prediction_scatter,
    MCDropoutUncertainty,
    DeepEnsembleUncertainty,
    CalibrationAnalyzer,
)

# Utilities
from gnn_nas.utils import get_device, set_seed

__all__ = [
    "__version__",
    "__author__",
    # Our framework (FORGE)
    "AFOIPredictor",
    "AFOILayer",
    "GateMode",
    "add_virtual_node",
    # FOI v1 (non-adaptive reference)
    "FOIPredictor",
    "FOILayer",
    # Fair comparison
    "GATESPredictor",
    # Baselines
    "GINPredictor",
    "GATPredictor",
    "GCNPredictor",
    "RandomForestBaseline",
    "XGBoostBaseline",
    "MLPBaseline",
    # Data
    "ArchitectureGraph",
    "architecture_to_graph",
    "NASBenchOfficial",
    "UnifiedFeatureExtractor",
    # Training
    "compute_metrics",
    "HingeRankingLoss",
    "WeightedMSELoss",
    "ListMLELoss",
    # Evaluation
    "bootstrap_ci",
    "wilcoxon_test",
    "plot_sample_efficiency",
    "plot_prediction_scatter",
    "MCDropoutUncertainty",
    "DeepEnsembleUncertainty",
    "CalibrationAnalyzer",
    # Utilities
    "get_device",
    "set_seed",
    # Constants
    "NASBench101",
    "NASBench201",
    "ModelDefaults",
    "TrainingDefaults",
    # Exceptions
    "GNNNASException",
    "DataError",
    "DataNotFoundError",
    "ModelError",
    "ErrorAggregator",
]
