"""
Virtual Node augmentation for architecture graphs.

Two modes:
    1. Simple VN (add_virtual_node): Adds a global relay node connected
       bidirectionally to all real nodes. Static, always-on.

    2. Operation-Aware VN (VNAutoGate): Learned per-graph gate that controls
       WHETHER VN activates (auto-detection) plus operation-type-aware
       message weighting through FORGE's pair-conditioned gating.

       The auto-gate addresses the empirical finding that VN helps on
       fixed-topology benchmarks (NB-201) but hurts on variable-topology
       benchmarks (NB-101). By learning graph-level statistics (node count,
       op distribution, edge density), the gate suppresses VN when the
       topology signal would be corrupted.

       Operation awareness comes for free through FORGE's pair gate:
       the gate for (VN→conv3x3) differs from (VN→maxpool) because
       the pair MLP sees both source (VN) and destination embeddings.

Author: Anonymous
"""

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool
from typing import List, Optional


def add_virtual_node(graphs: List[Data], num_real_ops: int = 5) -> List[Data]:
    """
    Add a virtual node to each graph.

    The VN is connected bidirectionally to all real nodes. Its operation
    type is a new type (index = num_real_ops), encoded as an extra
    one-hot dimension appended to node features.

    Args:
        graphs: List of PyG Data objects with op-type one-hot features.
        num_real_ops: Number of real operation types (5 for NB-101).

    Returns:
        New list of Data objects with VN added (num_real_ops+1 feature dims).
    """
    new_graphs = []
    feat_dim = num_real_ops + 1  # extra dim for VN type

    for g in graphs:
        n = g.x.shape[0]

        # Expand features: copy real ops, add VN one-hot
        new_x = torch.zeros(n + 1, feat_dim)
        new_x[:n, :num_real_ops] = g.x[:, :num_real_ops]
        new_x[n, num_real_ops] = 1.0  # VN gets its own type

        # Add VN edges: VN <-> all real nodes (bidirectional)
        vn_idx = n
        vn_to_real = torch.stack([
            torch.full((n,), vn_idx, dtype=torch.long),
            torch.arange(n, dtype=torch.long),
        ])
        real_to_vn = torch.stack([
            torch.arange(n, dtype=torch.long),
            torch.full((n,), vn_idx, dtype=torch.long),
        ])
        new_edges = torch.cat([g.edge_index, vn_to_real, real_to_vn], dim=1)

        new_g = Data(x=new_x, edge_index=new_edges, y=g.y)

        # Preserve rev_edge_index if present
        if hasattr(g, 'rev_edge_index') and g.rev_edge_index is not None:
            # VN edges are symmetric, so reversed VN edges are the same
            rev_vn_to = torch.stack([
                torch.arange(n, dtype=torch.long),
                torch.full((n,), vn_idx, dtype=torch.long),
            ])
            rev_to_vn = torch.stack([
                torch.full((n,), vn_idx, dtype=torch.long),
                torch.arange(n, dtype=torch.long),
            ])
            new_g.rev_edge_index = torch.cat([
                g.rev_edge_index, rev_vn_to, rev_to_vn,
            ], dim=1)

        new_graphs.append(new_g)

    return new_graphs


class VNAutoGate(nn.Module):
    """
    Learned per-graph virtual node gate.

    Computes a scalar gate in [0, 1] from graph-level statistics that
    controls the contribution of virtual node messages. When the gate
    is near 0, VN is effectively suppressed (equivalent to no VN).
    When near 1, VN operates at full strength.

    The gate is conditioned on:
        - Node count (topological complexity proxy)
        - Operation type distribution (histogram of ops in graph)
        - Edge density (edges / max possible edges)

    This addresses the empirical finding that VN helps on fixed-topology
    (NB-201: all graphs have same node count and structure) but hurts on
    variable-topology (NB-101: different graphs have very different shapes,
    and VN homogenizes the representation across these shapes).

    This module controls WHETHER VN activates (per-graph gating).
    When used with FORGE's pair-conditioned AFOI layers, VN messages
    are additionally operation-aware because the pair gate produces
    different gates for VN→conv3x3 vs VN→maxpool. That operation
    awareness is a property of AFOI, not of this module.

    Args:
        num_ops: Number of operation types (including VN type).
        hidden_dim: Hidden dimension for the gate MLP.
    """

    def __init__(self, num_ops: int = 6, hidden_dim: int = 32):
        super().__init__()
        # Input: [node_count (1), op_histogram (num_ops), edge_density (1)]
        input_dim = 1 + num_ops + 1
        self.gate_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.num_ops = num_ops

    def compute_graph_stats(self, x: torch.Tensor, edge_index: torch.Tensor,
                            batch: torch.Tensor) -> torch.Tensor:
        """
        Compute per-graph statistics for the auto-gate (fully vectorized).

        Args:
            x: Node features [N, num_ops] (one-hot operation encoding).
            edge_index: Edge connectivity [2, E].
            batch: Batch assignment [N].

        Returns:
            Per-graph statistics [B, input_dim].
        """
        device = x.device
        batch_size = batch.max().item() + 1
        num_ops = min(self.num_ops, x.size(1))

        # Node count per graph (normalized)
        ones = torch.ones(x.size(0), 1, device=device)
        node_counts = torch.zeros(batch_size, 1, device=device)
        node_counts.scatter_add_(0, batch.unsqueeze(-1), ones)

        # Operation histogram per graph (normalized)
        op_features = x[:, :num_ops]
        op_hist = torch.zeros(batch_size, num_ops, device=device)
        op_hist.scatter_add_(0, batch.unsqueeze(-1).expand_as(op_features), op_features)
        op_hist = op_hist / node_counts.clamp(min=1)

        # Edge density per graph
        edge_batch = batch[edge_index[0]]
        edge_counts = torch.zeros(batch_size, 1, device=device)
        edge_counts.scatter_add_(0, edge_batch.unsqueeze(-1),
                                 torch.ones(edge_index.size(1), 1, device=device))
        max_edges = node_counts * (node_counts - 1).clamp(min=1)
        density = edge_counts / max_edges

        # Concatenate: [node_count/10, op_histogram, density]
        return torch.cat([node_counts / 10.0, op_hist, density], dim=-1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                batch: torch.Tensor) -> torch.Tensor:
        """
        Compute per-graph VN gate values.

        Args:
            x: Node features [N, num_ops].
            edge_index: Edge connectivity [2, E].
            batch: Batch assignment [N].

        Returns:
            Per-graph gate values [B, 1] in [0, 1].
        """
        stats = self.compute_graph_stats(x, edge_index, batch)
        return self.gate_mlp(stats)
