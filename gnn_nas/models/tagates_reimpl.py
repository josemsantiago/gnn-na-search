"""
TA-GATES: Training-Analogous Graph Architecture Encoding Scheme.

Reimplementation for fair comparison, based on:
    - Ning et al., "TA-GATES: An Encoding Scheme for Neural Network
      Architectures" (NeurIPS 2022)
    - Official implementation: github.com/walkerning/aw_nas
      (aw_nas/btcs/nasbench_201.py: NB201FBFlowArchEmbedder)

TA-GATES extends GATES with two mechanisms:
    1. Backward gradient-flow simulation: reverses the DAG and runs
       additional GCN layers to simulate how gradient information flows
       from output to input during training.
    2. Iterative operation embedding updates: refines operation embeddings
       at each time step using forward + backward context, so that
       embeddings become position- and context-aware.

The forward (data-flow) gating mechanism is IDENTICAL to GATES:
    h' = sigmoid(W_gate @ op_emb) * agg + support

What changes is that op_emb is iteratively refined across T time steps.

Known deviations from official:
    (1) Same pooling/bias deviations as our GATES reimpl (see gates_reimpl.py)
    (2) We omit zero-cost proxy symmetry breaking (not available without
        training the target architectures)
    (3) We use the same op embedding structure as our GATES reimpl

IMPORTANT: This file exists SOLELY for fair comparison. It is NOT our model.

Author: Anonymous
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool
from typing import Any, Dict, Optional

from gnn_nas.models.gates_reimpl import GATESLayer


class FBConvertMLP(nn.Module):
    """Forward-to-Backward conversion MLP.

    Converts the forward output node representation into the seed
    for the backward pass, analogous to how loss computation converts
    forward activations into backward gradient signals.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class UpdateOpEmbMLP(nn.Module):
    """Operation embedding update MLP.

    Takes concatenated (op_embs, forward_context, backward_context)
    and produces a delta to update the operation embeddings.
    Only parametrized operations (convolutions) get updated.

    Following TA-GATES: op_embs and forward_info are detached before
    the update MLP to prevent gradients from flowing through the
    iterative embedding update path back into the forward GCN weights.
    """

    def __init__(self, op_embed_dim: int, fwd_dim: int, bwd_dim: int,
                 hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(op_embed_dim + fwd_dim + bwd_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, op_embed_dim),
        )

    def forward(self, op_embs: torch.Tensor, fwd_context: torch.Tensor,
                bwd_context: torch.Tensor) -> torch.Tensor:
        """Compute embedding update delta.

        Args:
            op_embs: Current op embeddings [N, op_embed_dim] (detached).
            fwd_context: Forward node representations [N, fwd_dim] (detached).
            bwd_context: Backward node representations [N, bwd_dim].

        Returns:
            Delta to add to op_embs [N, op_embed_dim].
        """
        combined = torch.cat([op_embs.detach(), fwd_context.detach(),
                              bwd_context], dim=-1)
        return self.mlp(combined)


class TAGATESPredictor(nn.Module):
    """
    TA-GATES: Training-Analogous GATES predictor.

    Extends GATES with backward gradient-flow simulation and iterative
    operation embedding updates. The forward gating mechanism is identical
    to GATES (post-aggregation, destination-only).

    Architecture:
        For T time steps:
            1. Forward GCN pass (K layers, same as GATES)
            2. Extract output node representation
            3. FBConvert: forward output → backward seed
            4. Backward GCN pass (K layers, reversed edges, independent weights)
            5. UpdateOpEmb: refine op embeddings using fwd + bwd context

        Final: pool forward representation → MLP → prediction

    Args:
        input_dim: Node feature dimension.
        hidden_dim: GCN hidden dimension (default: 128, matching GATES).
        op_embed_dim: Operation embedding dimension (default: 48).
        num_layers: Number of GCN layers per direction (default: 4).
        time_steps: Number of forward-backward iterations (default: 3).
        update_scale: Scale factor for embedding updates (default: 0.1).
        has_io_nodes: Whether benchmark has input/output nodes (NB-101).
        num_real_ops: Number of real operations when has_io_nodes=True.
        dropout: Dropout rate for MLP head.
    """

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 128,
        op_embed_dim: int = 48,
        num_layers: int = 4,
        time_steps: int = 3,
        update_scale: float = 0.1,
        has_io_nodes: bool = True,
        num_real_ops: int = 3,
        has_vn: bool = False,
        node_embed_dim: int = 48,
        hid_dim: int = 96,
        dropout: float = 0.1,
        mlp_dims: Optional[list] = None,
        use_sigmoid: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.op_embed_dim = op_embed_dim
        self.num_layers = num_layers
        self.time_steps = time_steps
        self.update_scale = update_scale
        self.has_io_nodes = has_io_nodes
        self.num_real_ops = num_real_ops
        self.has_vn = has_vn
        self.hid_dim = hid_dim

        # ---- Node initialization (same as GATES) ----
        if has_io_nodes:
            self.input_node_emb = nn.Embedding(1, node_embed_dim)
            self.other_node_emb = nn.Parameter(torch.zeros(1, node_embed_dim))
            self.x_hidden = nn.Linear(node_embed_dim, hid_dim)
            self.input_op_emb = nn.Parameter(torch.zeros(1, op_embed_dim))
            self.op_emb = nn.Embedding(num_real_ops, op_embed_dim)
            self.output_op_emb = nn.Embedding(1, op_embed_dim)
            if has_vn:
                self.vn_op_emb = nn.Embedding(1, op_embed_dim)
            first_layer_in = hid_dim
        else:
            self.node_proj = nn.Linear(input_dim, hid_dim)
            self.op_emb_unified = nn.Embedding(input_dim, op_embed_dim)
            first_layer_in = hid_dim

        # ---- Forward GCN layers (plus_I=True matches official TA-GATES config) ----
        self.fwd_layers = nn.ModuleList()
        self.fwd_layers.append(GATESLayer(first_layer_in, hidden_dim, op_embed_dim, plus_I=True))
        for _ in range(num_layers - 1):
            self.fwd_layers.append(GATESLayer(hidden_dim, hidden_dim, op_embed_dim, plus_I=True))

        # ---- Backward GCN layers (independent weights, reversed edges, plus_I=True) ----
        self.bwd_layers = nn.ModuleList()
        self.bwd_layers.append(GATESLayer(hidden_dim, hidden_dim, op_embed_dim, plus_I=True))
        for _ in range(num_layers - 1):
            self.bwd_layers.append(GATESLayer(hidden_dim, hidden_dim, op_embed_dim, plus_I=True))

        # ---- Forward-to-Backward conversion ----
        self.fb_convert = FBConvertMLP(hidden_dim, hidden_dim)

        # ---- Operation embedding update ----
        self.update_op_emb = UpdateOpEmbMLP(
            op_embed_dim=op_embed_dim,
            fwd_dim=hidden_dim,
            bwd_dim=hidden_dim,
            hidden_dim=hidden_dim,
        )

        # ---- Parametrized operation mask ----
        # Only operations with learnable parameters (convolutions) get
        # their embeddings updated. Skip connections, pooling, input/output
        # nodes keep their original embeddings.
        # This is registered as a buffer and configured per benchmark.
        self.register_buffer('_param_op_mask_default', torch.ones(1))

        # ---- MLP head (configurable per benchmark) ----
        # Official TA-GATES uses [200] for NB-101, [300,300,300,300,300] for NB-201
        self.use_sigmoid = use_sigmoid
        if mlp_dims is None:
            mlp_dims = [200]

        mlp_layers = []
        prev_dim = hidden_dim
        for dim in mlp_dims:
            mlp_layers.extend([nn.Linear(prev_dim, dim), nn.ReLU(), nn.Dropout(dropout)])
            prev_dim = dim
        mlp_layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*mlp_layers)

        # Apply official aw_nas init: uniform(-1/sqrt(out), 1/sqrt(out))
        self._reset_parameters_official()

    def _reset_parameters_official(self):
        """Official aw_nas weight initialization."""
        import math
        for module in self.modules():
            if isinstance(module, nn.Linear):
                out_features = module.weight.shape[0]
                stdv = 1.0 / math.sqrt(out_features)
                module.weight.data.uniform_(-stdv, stdv)
                if module.bias is not None:
                    module.bias.data.uniform_(-stdv, stdv)

    def _get_param_op_mask(self, op_idx: torch.Tensor) -> torch.Tensor:
        """Create per-node mask: 1.0 for parametrized ops, 0.0 for others.

        For NB-101: conv1x1 (idx 1), conv3x3 (idx 2) are parametrized.
        For NB-201: nor_conv_1x1 (idx 2), nor_conv_3x3 (idx 3) are parametrized.
        Generic: all ops are assumed parametrized (mask = 1.0).
        """
        if self.has_io_nodes:
            # NB-101: ops 1 and 2 (conv1x1, conv3x3) are parametrized
            mask = ((op_idx == 1) | (op_idx == 2)).float().unsqueeze(-1)
        else:
            # Generic: treat all real ops as parametrized
            mask = torch.ones(op_idx.size(0), 1, device=op_idx.device)
        return mask

    def _init_node_state(self, x: torch.Tensor, edge_index: torch.Tensor,
                         batch: torch.Tensor):
        """Initialize node hidden state and op embeddings (same as GATES)."""
        if self.has_io_nodes:
            op_idx = x[:, :self.input_dim].argmax(dim=1)
            n = x.size(0)
            device = x.device

            # Node embeddings
            node_embs = self.other_node_emb.expand(n, -1).clone()
            is_input = (op_idx == 0)
            if is_input.any():
                idx_zeros = torch.zeros(is_input.sum(), dtype=torch.long, device=device)
                node_embs[is_input] = self.input_node_emb(idx_zeros)
            h = self.x_hidden(node_embs)

            # Op embeddings for gating
            is_output = (op_idx == self.num_real_ops + 1)
            is_vn = (op_idx == self.num_real_ops + 2) if self.has_vn else torch.zeros_like(is_input)
            is_real_op = ~is_input & ~is_output & ~is_vn

            op_embs = torch.zeros(n, self.op_embed_dim, device=device)
            if is_input.any():
                op_embs[is_input] = self.input_op_emb.expand(is_input.sum(), -1)
            if is_real_op.any():
                real_idx = (op_idx[is_real_op] - 1).clamp(0, self.num_real_ops - 1)
                op_embs[is_real_op] = self.op_emb(real_idx)
            if is_output.any():
                idx_zeros = torch.zeros(is_output.sum(), dtype=torch.long, device=device)
                op_embs[is_output] = self.output_op_emb(idx_zeros)
            if self.has_vn and is_vn.any():
                idx_zeros = torch.zeros(is_vn.sum(), dtype=torch.long, device=device)
                op_embs[is_vn] = self.vn_op_emb(idx_zeros)

            return h, op_embs, op_idx
        else:
            h = self.node_proj(x)
            op_idx = x[:, :self.input_dim].argmax(dim=1)
            op_embs = self.op_emb_unified(op_idx)
            return h, op_embs, op_idx

    def _run_forward_gcn(self, h: torch.Tensor, edge_index: torch.Tensor,
                         op_embs: torch.Tensor) -> torch.Tensor:
        """Run forward GCN layers (same gating as GATES, with plus_I).

        Note: Official config uses residual_only=1 (input node skip connection).
        We omit this as the GATESLayer already includes a self-connection via
        the `support` term (h' = gate * agg + support). Documented deviation.
        """
        for i, layer in enumerate(self.fwd_layers):
            h = layer(h, edge_index, op_embs)
            if i < self.num_layers - 1:
                h = F.relu(h)
        return h

    def _run_backward_gcn(self, seed: torch.Tensor, rev_edge_index: torch.Tensor,
                          op_embs: torch.Tensor, batch: torch.Tensor,
                          output_mask: torch.Tensor) -> torch.Tensor:
        """Run backward GCN layers on reversed edges.

        Simulates gradient flow: information propagates from output nodes
        back through the architecture graph.

        Args:
            seed: Backward seed from FBConvert [num_output_nodes, hidden_dim].
            rev_edge_index: Reversed edge index (transposed adjacency).
            op_embs: Current operation embeddings.
            batch: Batch assignment tensor.
            output_mask: Boolean mask identifying output nodes.
        """
        n = batch.size(0)
        device = seed.device

        # Initialize backward hidden state: zeros everywhere except output nodes
        h_bwd = torch.zeros(n, self.hidden_dim, device=device)
        h_bwd[output_mask] = seed

        for i, layer in enumerate(self.bwd_layers):
            h_bwd = layer(h_bwd, rev_edge_index, op_embs)
            if i < self.num_layers - 1:
                h_bwd = F.relu(h_bwd)

        return h_bwd

    def _identify_output_nodes(self, x: torch.Tensor) -> torch.Tensor:
        """Identify output nodes in the graph.

        For NB-101: output nodes have op_idx == num_real_ops + 1 (index 4).
        For NB-201: use the last node in each graph (topological ordering).
        """
        op_idx = x[:, :self.input_dim].argmax(dim=1)
        if self.has_io_nodes:
            return op_idx == (self.num_real_ops + 1)
        else:
            # Generic: no distinguished output nodes.
            # Use last node in topological order (highest index per graph).
            # For NB-201 with fixed 4-node topology, this is node 3.
            return op_idx == (self.input_dim - 1)

    def forward(self, data: Data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else \
                torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Reversed edges for backward pass
        rev_edge_index = data.rev_edge_index if hasattr(data, 'rev_edge_index') and \
            data.rev_edge_index is not None else edge_index.flip(0)

        # Initialize node state and op embeddings
        h_init, op_embs, op_idx = self._init_node_state(x, edge_index, batch)

        # Parametrized operation mask
        param_mask = self._get_param_op_mask(op_idx)

        # Output node identification
        output_mask = self._identify_output_nodes(x)

        # ---- Iterative forward-backward refinement ----
        # Each time step re-runs forward from initial state with refined embeddings
        # (matches TA-GATES Algorithm 1: the forward pass restarts each iteration)
        for t in range(self.time_steps):
            # 1. Forward GCN pass (always from h_init, but with current op_embs)
            h_fwd = self._run_forward_gcn(h_init, edge_index, op_embs)

            # Skip backward + update on last time step (matches TA-GATES)
            if t < self.time_steps - 1:
                # 2. Extract output node representations
                output_repr = h_fwd[output_mask]

                # 3. FBConvert: forward output → backward seed
                bwd_seed = self.fb_convert(output_repr)

                # 4. Backward GCN pass
                h_bwd = self._run_backward_gcn(
                    bwd_seed, rev_edge_index, op_embs, batch, output_mask
                )

                # 5. Update operation embeddings
                delta = self.update_op_emb(op_embs, h_fwd, h_bwd)
                op_embs = op_embs + self.update_scale * param_mask * delta

        # ---- Pool and predict ----
        # Official TA-GATES uses output node representation directly,
        # not mean pooling. This captures the final "flow-through" signal
        # at the architecture's output.
        if self.has_io_nodes:
            # Use output node embedding per graph (matches official)
            graph_repr = h_fwd[output_mask]
        else:
            # Generic benchmarks: use mean pooling (no distinguished output node)
            graph_repr = global_mean_pool(h_fwd, batch)
        out = self.mlp(graph_repr)
        if self.use_sigmoid:
            out = torch.sigmoid(out)
        return out

    # ---- Compatibility methods for training infrastructure ----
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
            'model_type': 'TAGATESPredictor',
            'note': 'TA-GATES reimpl; forward-backward iterative embedding refinement',
            'hidden_dim': self.hidden_dim,
            'op_embed_dim': self.op_embed_dim,
            'num_layers': self.num_layers,
            'time_steps': self.time_steps,
            'update_scale': self.update_scale,
            'has_io_nodes': self.has_io_nodes,
            'num_parameters': self.count_parameters(),
        }

    def __repr__(self) -> str:
        mode = f"NB101(real_ops={self.num_real_ops})" if self.has_io_nodes else f"generic(types={self.input_dim})"
        return (
            f"TAGATESPredictor(hidden={self.hidden_dim}, layers={self.num_layers}, "
            f"T={self.time_steps}, mode={mode}, params={self.count_parameters():,})"
        )
