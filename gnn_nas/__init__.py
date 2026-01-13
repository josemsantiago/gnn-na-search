"""
GNN-NAS: Neural Architecture Search using Graph Neural Networks

A research-grade implementation for predicting neural network performance
using Graph Neural Networks without training the candidate architectures.

This framework implements the Unified Architecture Representation Theory (UART),
combining topological, spectral, information-theoretic, and physics-inspired
features for superior architecture performance prediction.

Author: Jose Santiago Echevarria
"""

__version__ = "0.2.0"
__author__ = "Jose Santiago Echevarria"

# Core data components
from gnn_nas.data import (
    NASBench101Dataset,
    ArchitectureGraph,
    architecture_to_graph,
    create_data_loaders,
    TopologicalFeatureExtractor,
    SpectralFeatureExtractor,
    InformationTheoreticFeatureExtractor,
    NTKFeatureExtractor,
    UnifiedFeatureExtractor,
)

# Model architectures
from gnn_nas.models import (
    GINPredictor,
    GATPredictor,
    GCNPredictor,
    MultiScaleGIN,
    SpectralRegularizedGIN,
    VIBRegularizedGIN,
)

# Training infrastructure
from gnn_nas.training import (
    Trainer,
    compute_metrics,
    ListMLELoss,
    UnifiedNASLoss,
    CurriculumLoss,
)

# Search algorithms
from gnn_nas.search import EvolutionarySearch, RandomSearch

__all__ = [
    # Version info
    "__version__",
    "__author__",
    # Data
    "NASBench101Dataset",
    "ArchitectureGraph",
    "architecture_to_graph",
    "create_data_loaders",
    # Feature extractors
    "TopologicalFeatureExtractor",
    "SpectralFeatureExtractor",
    "InformationTheoreticFeatureExtractor",
    "NTKFeatureExtractor",
    "UnifiedFeatureExtractor",
    # Models
    "GINPredictor",
    "GATPredictor",
    "GCNPredictor",
    "MultiScaleGIN",
    "SpectralRegularizedGIN",
    "VIBRegularizedGIN",
    # Training
    "Trainer",
    "compute_metrics",
    "ListMLELoss",
    "UnifiedNASLoss",
    "CurriculumLoss",
    # Search
    "EvolutionarySearch",
    "RandomSearch",
]
