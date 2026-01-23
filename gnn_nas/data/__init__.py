"""
Data loading and preprocessing for NAS benchmarks.

This module provides dataset classes and utilities for:
- NAS-Bench-101: 423,624 architectures with CIFAR-10 results
- NAS-Bench-201: 15,625 architectures with CIFAR-10/100 and ImageNet-16-120 results
- Graph conversion utilities
- Advanced feature extraction (topological, spectral, information-theoretic)

Author: Jose Santiago Echevarria
"""

# NAS-Bench-101
from gnn_nas.data.dataset import NASBench101Dataset
from gnn_nas.data.graph_converter import ArchitectureGraph, architecture_to_graph
from gnn_nas.data.loader import create_data_loaders

# NAS-Bench-201
from gnn_nas.data.nasbench201 import (
    NASBench201Dataset,
    NASBench201API,
    NASBench201Architecture,
    NASBench201GraphConverter,
    create_nasbench201_loaders,
    adapt_nasbench101_model_to_201,
)

# Advanced features
from gnn_nas.data.advanced_features import (
    TopologicalFeatureExtractor,
    SpectralFeatureExtractor,
    InformationTheoreticFeatureExtractor,
    NTKFeatureExtractor,
    UnifiedFeatureExtractor,
    compute_advanced_node_features,
)

__all__ = [
    # NAS-Bench-101
    "NASBench101Dataset",
    "ArchitectureGraph",
    "architecture_to_graph",
    "create_data_loaders",
    # NAS-Bench-201
    "NASBench201Dataset",
    "NASBench201API",
    "NASBench201Architecture",
    "NASBench201GraphConverter",
    "create_nasbench201_loaders",
    "adapt_nasbench101_model_to_201",
    # Advanced features
    "TopologicalFeatureExtractor",
    "SpectralFeatureExtractor",
    "InformationTheoreticFeatureExtractor",
    "NTKFeatureExtractor",
    "UnifiedFeatureExtractor",
    "compute_advanced_node_features",
]
