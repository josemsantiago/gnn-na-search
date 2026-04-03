"""
FOI (Factorized Operation Interaction) Predictor — FORGE v1.

The non-adaptive baseline implementation of the FOI architecture.
AFOIPredictor (in afoi_predictor.py) extends this with data-adaptive
complexity gates (Conceptor-Wiener, Concrete, etc.).

Design principles:
    1. Operations define architecture quality. The model captures operation
       PAIR interactions through factorized learned embeddings.
    2. Less is more. Minimal input features (op-only) force the GNN to learn
       structural relationships through message passing.
    3. Bidirectional encoding captures both data flow (forward) and gradient
       flow (reverse) through the architecture DAG.
    4. Universal: works on both NAS-Bench-101 (variable topology, ops on nodes)
       and NAS-Bench-201 (fixed topology, ops on edges) through a common
       graph representation.

Key innovation (FOI layer):
    For each edge (u -> v), the message is gated by a learned function of the
    SOURCE and DESTINATION operation pair:

        gate = sigmoid(MLP(emb[op_src] || emb[op_dst]))
        msg = gate * (W @ h_src)

    This factorizes the 25 possible operation pairs (5x5) through 5 shared
    operation embeddings, achieving pair-awareness with single-operation
    parameter efficiency.

    This is strictly more expressive than:
    - Standard GIN/GCN: operation-agnostic aggregation
    - GATES: scalar gating conditioned on destination operation only
    And more sample-efficient than:
    - Direct pair lookup tables (25 independent vectors)

Results:
    NAS-Bench-101 (N=1000): KT 0.679 (+0.052 over GIN baseline)
    NAS-Bench-201 CIFAR-10 (N=500): KT 0.689 (+0.046 over GIN)

Author: Jose Santiago Echevarria
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.data import Data, Batch
from torch_scatter import scatter_add
from typing import Optional, Dict, Any, List


class FOILayer(nn.Module):
    """
    Factorized Operation Interaction layer.

    Each message is gated by a learned function of the (source_op, dest_op) pair.
    The pair interaction is FACTORIZED through shared operation embeddings,
    making it parameter-efficient while capturing pair-level semantics.

    Update rule:
        msgs = W @ h[src]
        pair_gate = sigmoid(MLP(emb[op_src] || emb[op_dst]))
        agg = scatter_add(msgs * pair_gate, dst)
        self_gate = sigmoid(MLP(emb[op_v]))
        out = LayerNorm(ReLU(agg + self_gate * h_v))

    Args:
        hidden_dim: Feature dimension
        op_embed_dim: Operation embedding dimension (shared across layers)
        num_ops: Number of distinct operation types
        dropout: Dropout rate
    """

    def __init__(
        self,
        hidden_dim: int,
        op_embed_dim: int = 32,
        num_ops: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Message transform
        self.W_msg = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Operation embeddings (5 types, shared)
        self.op_emb = nn.Embedding(num_ops, op_embed_dim)

        # Factorized pair gate: MLP(emb_src || emb_dst) -> per-dim gate
        self.pair_gate = nn.Sequential(
            nn.Linear(op_embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

        # Self-loop gate: conditioned on node's own operation
        self.self_gate = nn.Sequential(
            nn.Linear(op_embed_dim, hidden_dim),
            nn.Sigmoid(),
        )

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        op_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Node features [num_nodes, hidden_dim]
            edge_index: Edge connectivity [2, num_edges]
            op_indices: Operation type per node [num_nodes]

        Returns:
            Updated node features [num_nodes, hidden_dim]
        """
        src, dst = edge_index
        n = x.size(0)

        # Messages
        msgs = self.W_msg(x[src])

        # Factorized pair gate
        src_emb = self.op_emb(op_indices[src])
        dst_emb = self.op_emb(op_indices[dst])
        gate = self.pair_gate(torch.cat([src_emb, dst_emb], dim=-1))
        gated_msgs = msgs * gate

        # Aggregate
        agg = scatter_add(gated_msgs, dst, dim=0, dim_size=n)

        # Self-loop with operation gating
        self_weight = self.self_gate(self.op_emb(op_indices))
        out = agg + self_weight * x

        return self.dropout(F.relu(self.norm(out)))


class FOIPredictor(nn.Module):
    """
    FOI v1 Core Predictor: Factorized Operation Interaction (fixed gate).

    The non-adaptive reference implementation. For the adaptive version with
    data-driven complexity gates (Conceptor-Wiener, Concrete, etc.) see
    AFOIPredictor in afoi_predictor.py.

    Architecture:
        1. Input projection (op-only features -> hidden_dim)
        2. K FOI layers (forward direction)
        3. K FOI layers (reverse direction)
        4. Mean pooling
        5. Optional global features
        6. MLP prediction head

    Works on both NAS-Bench-101 and NAS-Bench-201 by accepting
    any graph with node features that include operation type encoding
    in the first num_ops dimensions.

    Args:
        input_dim: Node feature dimension (5 for op-only, 9 for NB201, 11 for full)
        hidden_dim: GNN hidden dimension
        op_embed_dim: Operation embedding dimension
        num_layers: FOI layers per direction
        num_ops: Number of operation types
        global_dim: Dimension of global graph features (0 to disable)
        dropout: Dropout rate
    """

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 96,
        op_embed_dim: int = 32,
        num_layers: int = 5,
        num_ops: int = 5,
        global_dim: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_ops = num_ops
        self.num_layers = num_layers
        self.global_dim = global_dim

        # Input projection (LayerNorm instead of BatchNorm to support batch_size=1)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Forward FOI layers
        self.fwd_layers = nn.ModuleList([
            FOILayer(hidden_dim, op_embed_dim, num_ops, dropout)
            for _ in range(num_layers)
        ])

        # Reverse FOI layers (independent weights)
        self.rev_layers = nn.ModuleList([
            FOILayer(hidden_dim, op_embed_dim, num_ops, dropout)
            for _ in range(num_layers)
        ])

        # Optional global feature projection
        if global_dim > 0:
            self.global_proj = nn.Sequential(
                nn.Linear(global_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            mlp_input = hidden_dim * 3  # fwd + rev + global
        else:
            self.global_proj = None
            mlp_input = hidden_dim * 2  # fwd + rev

        # Prediction head
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _extract_op_indices(self, x: torch.Tensor) -> torch.Tensor:
        """Extract operation type indices from first num_ops dims of features."""
        return x[:, :self.num_ops].argmax(dim=1)

    def _encode_direction(self, x, edge_index, layers, op_indices):
        """Run FOI encoding in one direction with residual connections."""
        h = self.input_proj(x)
        for i, layer in enumerate(layers):
            h_prev = h
            h = layer(h, edge_index, op_indices)
            if i > 0:
                h = h + h_prev
        return h

    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: PyG Data with x, edge_index, and optionally
                  rev_edge_index, global_features, batch

        Returns:
            Predictions [batch_size, 1]
        """
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else \
                torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Reverse edges
        rev_edge_index = data.rev_edge_index if hasattr(data, 'rev_edge_index') \
                         and data.rev_edge_index is not None else edge_index.flip(0)

        op_indices = self._extract_op_indices(x)

        # Bidirectional encoding
        fwd_nodes = self._encode_direction(x, edge_index, self.fwd_layers, op_indices)
        rev_nodes = self._encode_direction(x, rev_edge_index, self.rev_layers, op_indices)

        # Pool to graph level
        fwd_graph = global_mean_pool(fwd_nodes, batch)
        rev_graph = global_mean_pool(rev_nodes, batch)

        # Combine
        parts = [fwd_graph, rev_graph]

        if self.global_proj is not None and hasattr(data, 'global_features') \
           and data.global_features is not None:
            n_graphs = fwd_graph.size(0)
            global_feats = data.global_features.view(n_graphs, -1)
            parts.append(self.global_proj(global_feats))

        return self.mlp(torch.cat(parts, dim=-1))

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """Get graph-level embeddings before prediction head."""
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else \
                torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        rev_edge_index = data.rev_edge_index if hasattr(data, 'rev_edge_index') \
                         and data.rev_edge_index is not None else edge_index.flip(0)
        op_indices = self._extract_op_indices(x)

        fwd = global_mean_pool(
            self._encode_direction(x, edge_index, self.fwd_layers, op_indices), batch)
        rev = global_mean_pool(
            self._encode_direction(x, rev_edge_index, self.rev_layers, op_indices), batch)

        return torch.cat([fwd, rev], dim=-1)

    def get_operation_embeddings(self) -> Dict[str, torch.Tensor]:
        """Extract learned operation embeddings for analysis and visualization."""
        embeddings = {}
        for i, layer in enumerate(self.fwd_layers):
            embeddings[f'fwd_layer_{i}'] = layer.op_emb.weight.detach()
        for i, layer in enumerate(self.rev_layers):
            embeddings[f'rev_layer_{i}'] = layer.op_emb.weight.detach()
        return embeddings

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self) -> Dict[str, Any]:
        """Get model configuration for serialization."""
        return {
            'model_type': 'FOIPredictor',
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'num_ops': self.num_ops,
            'global_dim': self.global_dim,
            'num_parameters': self.count_parameters(),
        }

    def __repr__(self) -> str:
        return (
            f"FOIPredictor(input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, "
            f"num_layers={self.num_layers}, num_ops={self.num_ops}, "
            f"params={self.count_parameters():,})"
        )


