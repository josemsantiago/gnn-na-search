"""
GNN-NAS: Neural Architecture Search using Graph Neural Networks

A research-grade implementation for predicting neural network performance
using Graph Neural Networks without training the candidate architectures.
"""

__version__ = "0.1.0"
__author__ = "Principal ML Engineer"

from gnn_nas.data import NASBench101Dataset, ArchitectureGraph
from gnn_nas.models import GINPredictor, GATPredictor, GCNPredictor
from gnn_nas.training import Trainer
from gnn_nas.search import EvolutionarySearch, RandomSearch

__all__ = [
    "NASBench101Dataset",
    "ArchitectureGraph",
    "GINPredictor",
    "GATPredictor",
    "GCNPredictor",
    "Trainer",
    "EvolutionarySearch",
    "RandomSearch",
]
