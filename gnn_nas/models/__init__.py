"""
GNN models for neural architecture performance prediction.

Author: Jose Santiago Echevarria
"""

from gnn_nas.models.gin import GINPredictor
from gnn_nas.models.gat import GATPredictor
from gnn_nas.models.gcn import GCNPredictor
from gnn_nas.models.base import BaseGNNPredictor
from gnn_nas.models.multiscale_gin import (
    MultiScaleGIN,
    SpectralRegularizedGIN,
    VIBRegularizedGIN,
    GlobalAttentionPooling,
    MultiScalePooling,
)

__all__ = [
    "BaseGNNPredictor",
    "GINPredictor",
    "GATPredictor",
    "GCNPredictor",
    "MultiScaleGIN",
    "SpectralRegularizedGIN",
    "VIBRegularizedGIN",
    "GlobalAttentionPooling",
    "MultiScalePooling",
]
