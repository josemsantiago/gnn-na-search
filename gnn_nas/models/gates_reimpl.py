"""
GATES: Reimplementation for Fair Comparison.

Verified against the official implementation at github.com/walkerning/aw_nas:
    - aw_nas/btcs/nasbench_101.py (NasBench101FlowArchEmbedder)
    - aw_nas/utils/torch_utils.py (DenseGraphFlow)
    - examples/research/gates/nbc_flow_gcn128x4.yaml (config)

Reference: Ning et al., "A Generic Graph-based Neural Architecture Encoding
Scheme for Predictor-based NAS" (ECCV 2020, IEEE TPAMI 2023).

Architecture (from official source):
    1. Dual embedding system (NB-101):
       - Node init: input_node_emb (learned) for input, zeros for others -> Linear -> h0
       - Op gating: separate embeddings for input/real-ops/output, shared across layers
    2. K layers of DenseGraphFlow (post-agg destination-only gating):
           support = W @ h
           agg = adj @ support
           h' = sigmoid(W_gate @ op_emb[v]) * agg + support
    3. Mean pooling -> MLP head [128 -> 200 -> 1]

All three previously documented deviations have been corrected:
    (1) DenseGraphFlow layers now include per-layer output bias (matching official)
    (2) Mean pooling excludes input node for NB-101 (matching official)
    (3) input_op_emb is frozen at zero via register_buffer (matching official)

For non-NB-101 benchmarks (NB-201, TransNAS, NB-301) where there are no
distinguished input/output nodes, we use a unified op embedding table for
all node types, matching the GATES gating mechanism without the NB-101-specific
node initialization.

IMPORTANT: This file exists SOLELY for fair comparison. It is NOT our model.

Author: Anonymous
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool
from typing import Any, Dict


class GATESLayer(nn.Module):
    """
    Single DenseGraphFlow layer: GCN with post-aggregation destination-only gating.

    Official computation:
        support = W @ h
        agg = adj @ support  (or (adj+I) @ support if plus_I=True)
        h' = sigmoid(W_gate @ op_emb) * agg + support

    Args:
        plus_I: If True, add self-loops to aggregation (A+I). Used by
                TA-GATES official config. Default False for GATES.
    """

    def __init__(self, in_dim: int, out_dim: int, op_embed_dim: int = 48,
                 plus_I: bool = False):
        super().__init__()
        self.plus_I = plus_I
        self.weight = nn.Linear(in_dim, out_dim, bias=True)
        self.op_attention = nn.Linear(op_embed_dim, out_dim)
        # Match official aw_nas DenseGraphFlow init: uniform(-1/sqrt(out), 1/sqrt(out))
        self._reset_parameters_official()

    def _reset_parameters_official(self):
        """Official aw_nas weight initialization for DenseGraphFlow."""
        import math
        for module in [self.weight, self.op_attention]:
            out_features = module.weight.shape[0]
            stdv = 1.0 / math.sqrt(out_features)
            module.weight.data.uniform_(-stdv, stdv)
            if module.bias is not None:
                module.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, edge_index, op_emb):
        src, dst = edge_index
        n = x.size(0)

        support = self.weight(x)
        agg = scatter_add(support[src], dst, dim=0, dim_size=n)
        if self.plus_I:
            agg = agg + support  # Include self in gated aggregation
        gate = torch.sigmoid(self.op_attention(op_emb))

        return gate * agg + support


class GATESPredictor(nn.Module):
    """
    Faithful GATES reimplementation.

    For NB-101 (has_io_nodes=True):
        Matches official aw_nas dual-embedding architecture exactly.
        Node init: learned input_node_emb for input node, zeros for others.
        Op gating: separate embeddings for input/real-ops/output.

    For NB-201/TransNAS/NB-301 (has_io_nodes=False):
        All node types are treated as operations with a unified embedding table.
        Node init: projection from one-hot features.
        Op gating: single embedding table for all types.

    Args:
        input_dim: Total node feature dimension (includes all node types).
        hidden_dim: GCN output dimension (official: 128).
        op_embed_dim: Op embedding dimension for gating (official: 48).
        num_layers: Number of GCN layers (official: 4).
        has_io_nodes: Whether the benchmark has distinguished input/output nodes
                      (True for NB-101, False for NB-201/TransNAS).
        num_real_ops: Number of real op types when has_io_nodes=True (3 for NB-101).
                      Ignored when has_io_nodes=False.
        node_embed_dim: Node embedding dimension (official: 48). Only used when has_io_nodes=True.
        hid_dim: Initial hidden state dimension (official: 96). Only used when has_io_nodes=True.
        dropout: Dropout rate for MLP head.
    """

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 128,
        op_embed_dim: int = 48,
        num_layers: int = 4,
        has_io_nodes: bool = True,
        num_real_ops: int = 3,
        has_vn: bool = False,
        node_embed_dim: int = 48,
        hid_dim: int = 96,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.op_embed_dim = op_embed_dim
        self.num_layers = num_layers
        self.has_io_nodes = has_io_nodes
        self.num_real_ops = num_real_ops
        self.has_vn = has_vn
        self.node_embed_dim = node_embed_dim
        self.hid_dim = hid_dim

        if has_io_nodes:
            # ---- NB-101 mode: dual embedding (matches official exactly) ----

            # Node init embeddings
            self.input_node_emb = nn.Embedding(1, node_embed_dim)
            self.other_node_emb = nn.Parameter(torch.zeros(1, node_embed_dim))
            self.x_hidden = nn.Linear(node_embed_dim, hid_dim)

            # Op gating embeddings (SEPARATE from node init)
            # Official GATES freezes input_op_emb at zero (requires_grad=False).
            self.register_buffer('input_op_emb', torch.zeros(1, op_embed_dim))
            self.op_emb = nn.Embedding(num_real_ops, op_embed_dim)
            self.output_op_emb = nn.Embedding(1, op_embed_dim)
            if has_vn:
                self.vn_op_emb = nn.Embedding(1, op_embed_dim)

            first_layer_in = hid_dim
        else:
            # ---- Generic mode: unified embeddings for all node types ----

            # Node init: project one-hot to hidden dim
            self.node_proj = nn.Linear(input_dim, hid_dim)

            # Op gating: one embedding per node type
            self.op_emb_unified = nn.Embedding(input_dim, op_embed_dim)

            first_layer_in = hid_dim

        # ---- GCN layers ----
        self.layers = nn.ModuleList()
        self.layers.append(GATESLayer(first_layer_in, hidden_dim, op_embed_dim))
        for _ in range(num_layers - 1):
            self.layers.append(GATESLayer(hidden_dim, hidden_dim, op_embed_dim))

        # ---- MLP head (official: [200, 1]) ----
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 200),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(200, 1),
        )

        # Apply official aw_nas init to MLP head and embedding layers
        self._reset_parameters_official()

    def _reset_parameters_official(self):
        """Official aw_nas weight initialization: uniform(-1/sqrt(out), 1/sqrt(out))."""
        import math
        for module in self.modules():
            if isinstance(module, nn.Linear):
                out_features = module.weight.shape[0]
                stdv = 1.0 / math.sqrt(out_features)
                module.weight.data.uniform_(-stdv, stdv)
                if module.bias is not None:
                    module.bias.data.uniform_(-stdv, stdv)

    def _forward_nb101(self, x: torch.Tensor, edge_index: torch.Tensor,
                       batch: torch.Tensor) -> torch.Tensor:
        """NB-101 path: dual embedding matching official implementation."""
        op_idx = x[:, :self.input_dim].argmax(dim=1)

        # Classify nodes by type
        # NB-101 one-hot: [input(0), conv1x1(1), conv3x3(2), maxpool(3), output(4), (vn(5))]
        is_input = (op_idx == 0)
        is_output = (op_idx == self.num_real_ops + 1)  # index 4
        is_vn = (op_idx == self.num_real_ops + 2) if self.has_vn else torch.zeros_like(is_input)
        is_real_op = ~is_input & ~is_output & ~is_vn

        # ---- Build initial hidden state ----
        n = x.size(0)
        device = x.device
        node_embs = self.other_node_emb.expand(n, -1).clone()
        if is_input.any():
            idx_zeros = torch.zeros(is_input.sum(), dtype=torch.long, device=device)
            node_embs[is_input] = self.input_node_emb(idx_zeros)
        h = self.x_hidden(node_embs)

        # ---- Build op embeddings for gating ----
        op_embs = torch.zeros(n, self.op_embed_dim, device=device)

        # Input nodes: zeros (input_op_emb)
        if is_input.any():
            op_embs[is_input] = self.input_op_emb.expand(is_input.sum(), -1)

        # Real operation nodes: lookup from op_emb table (indices 1-3 → 0-2)
        if is_real_op.any():
            real_idx = (op_idx[is_real_op] - 1).clamp(0, self.num_real_ops - 1)
            op_embs[is_real_op] = self.op_emb(real_idx)

        # Output nodes: output_op_emb
        if is_output.any():
            idx_zeros = torch.zeros(is_output.sum(), dtype=torch.long, device=device)
            op_embs[is_output] = self.output_op_emb(idx_zeros)

        # Virtual node: dedicated learned embedding
        if self.has_vn and is_vn.any():
            idx_zeros = torch.zeros(is_vn.sum(), dtype=torch.long, device=device)
            op_embs[is_vn] = self.vn_op_emb(idx_zeros)

        return h, op_embs

    def _forward_generic(self, x: torch.Tensor) -> tuple:
        """Generic path: unified embeddings for all node types."""
        h = self.node_proj(x)
        op_idx = x[:, :self.input_dim].argmax(dim=1)
        op_embs = self.op_emb_unified(op_idx)
        return h, op_embs

    def forward(self, data: Data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else \
                torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        if self.has_io_nodes:
            h, op_emb = self._forward_nb101(x, edge_index, batch)
        else:
            h, op_emb = self._forward_generic(x)

        # Message passing: K layers with ReLU between (not after last)
        for i, layer in enumerate(self.layers):
            h = layer(h, edge_index, op_emb)
            if i < self.num_layers - 1:
                h = F.relu(h)

        if self.has_io_nodes:
            # Official GATES excludes input node from pooling.
            # Mask out input nodes (op_idx == 0) before pooling.
            op_idx = data.x[:, :self.input_dim].argmax(dim=1)
            mask = (op_idx != 0)  # exclude input nodes
            h_masked = h[mask]
            batch_masked = batch[mask]
            graph_repr = global_mean_pool(h_masked, batch_masked)
        else:
            graph_repr = global_mean_pool(h, batch)
        return self.mlp(graph_repr)

    # Compatibility methods for our training infrastructure
    def set_n_train(self, n):
        pass

    def get_adaptive_regularization(self):
        return torch.tensor(0.0, device=next(self.parameters()).device)

    def update_loss_signal(self, v):
        pass

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self) -> Dict[str, Any]:
        return {
            'model_type': 'GATESPredictor',
            'note': 'Faithful reimpl; dual-embedding for NB-101, unified for others',
            'hidden_dim': self.hidden_dim,
            'op_embed_dim': self.op_embed_dim,
            'num_layers': self.num_layers,
            'has_io_nodes': self.has_io_nodes,
            'num_real_ops': self.num_real_ops if self.has_io_nodes else self.input_dim,
            'num_parameters': self.count_parameters(),
        }

    def __repr__(self) -> str:
        mode = f"NB101(real_ops={self.num_real_ops})" if self.has_io_nodes else f"generic(types={self.input_dim})"
        return (
            f"GATESPredictor(hidden={self.hidden_dim}, layers={self.num_layers}, "
            f"op_emb={self.op_embed_dim}, mode={mode}, params={self.count_parameters():,})"
        )
