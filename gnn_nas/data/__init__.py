"""
Data loading and preprocessing for NAS benchmarks.

Supports:
- NAS-Bench-101: 423,624 architectures, graph conversion from tfrecord
- NAS-Bench-201: 15,625 architectures, NATS-Bench API integration
- NAS-Bench-301: DARTS search space, surrogate-based (~10^18 architectures)
- TransNAS-Bench-101: 4,096 architectures, 7 tasks, cross-task transfer
- Advanced features: topological, spectral, information-theoretic

Author: Jose Santiago Echevarria
"""

from gnn_nas.data.graph_converter import ArchitectureGraph, architecture_to_graph
from gnn_nas.data.nasbench_official_reader import NASBenchOfficial
from gnn_nas.data.nasbench201 import (
    NASBench201API,
    NASBench201Architecture,
    NASBench201GraphConverter,
    NASBench201Dataset,
    create_nasbench201_loaders,
)
from gnn_nas.data.advanced_features import (
    TopologicalFeatureExtractor,
    SpectralFeatureExtractor,
    InformationTheoreticFeatureExtractor,
    NTKFeatureExtractor,
    UnifiedFeatureExtractor,
)

__all__ = [
    # NAS-Bench-101
    "ArchitectureGraph",
    "architecture_to_graph",
    "NASBenchOfficial",
    # NAS-Bench-201
    "NASBench201API",
    "NASBench201Architecture",
    "NASBench201GraphConverter",
    "NASBench201Dataset",
    "create_nasbench201_loaders",
    # Features
    "TopologicalFeatureExtractor",
    "SpectralFeatureExtractor",
    "InformationTheoreticFeatureExtractor",
    "NTKFeatureExtractor",
    "UnifiedFeatureExtractor",
]

# NB-301 and TransNAS are optional imports (large dependencies)
# Import directly: from gnn_nas.data.nasbench301 import load_nb301_graphs
# Import directly: from gnn_nas.data.transnasbench import load_transnas_graphs
