"""
GNN models for neural architecture performance prediction.

Models:
    AFOIPredictor    — Adaptive Factorized Operation Interaction (FORGE main model)
    FOIPredictor     — FOI v1, non-adaptive reference implementation
    GATESPredictor   — Faithful GATES reimplementation for fair comparison
    TAGATESPredictor — Faithful TA-GATES reimplementation for fair comparison
    GINPredictor     — Graph Isomorphism Network baseline
    GATPredictor     — Graph Attention Network baseline
    GCNPredictor     — Graph Convolutional Network baseline

Utilities:
    AFOILayer       — Core adaptive gate layer with 6 modes
    GateMode        — Enum of gate complexity modes
    FOILayer        — Factorized operation interaction layer (used by FOIPredictor)
    add_virtual_node — Virtual node graph augmentation

Author: Anonymous
"""

from gnn_nas.models.afoi_predictor import AFOIPredictor
from gnn_nas.models.afoi_layer import AFOILayer, GateMode
from gnn_nas.models.foi_predictor import FOIPredictor, FOILayer
from gnn_nas.models.gates_reimpl import GATESPredictor
from gnn_nas.models.tagates_reimpl import TAGATESPredictor
from gnn_nas.models.virtual_node import add_virtual_node
from gnn_nas.models.gin import GINPredictor
from gnn_nas.models.gat import GATPredictor
from gnn_nas.models.gcn import GCNPredictor
from gnn_nas.models.base import BaseGNNPredictor, MLPHead

__all__ = [
    # Our models
    "AFOIPredictor",
    "AFOILayer",
    "GateMode",
    "FOIPredictor",
    "FOILayer",
    # Fair comparison
    "GATESPredictor",
    "TAGATESPredictor",
    # Baselines
    "GINPredictor",
    "GATPredictor",
    "GCNPredictor",
    # Utilities
    "add_virtual_node",
    "BaseGNNPredictor",
    "MLPHead",
]
