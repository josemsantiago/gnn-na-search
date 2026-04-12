"""
AFOI Predictor: Adaptive Factorized Operation Interaction for NAS.

FORGE's full predictor model wrapping AFOI layers into a graph neural
network for architecture performance prediction.

Architecture (two-stream, default):
    1. Input projection (op-only features -> hidden_dim)
    2. K AFOI layers (forward direction: data flow)
    3. K AFOI layers (reverse direction: gradient flow)
    4. Mean pooling to graph level
    5. MLP prediction head

Architecture (three-stream, with backward flow):
    For each layer ℓ = 0..K-1:
        h_fwd = AFOILayer_fwd(h_fwd, edges, op_embs^ℓ)     # pair gating + shrinkage
        h_rev = AFOILayer_rev(h_rev, rev_edges, op_embs^ℓ)  # pair gating + shrinkage
        h_bwd = BwdGCN_ℓ(h_bwd, rev_edges, op_embs^ℓ)      # lightweight GCN
        op_embs^{ℓ+1} = Refine(op_embs^ℓ, ctx_fwd, ctx_bwd) # embedding refinement
    pred = MLP(concat(pool(h_fwd), pool(h_rev), pool(h_bwd)))

The backward stream is NOT a preprocessing step — it is mathematically
integrated into each layer. Operation embeddings are progressively refined
at each depth level using both forward and backward context.

Author: Anonymous
"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

from gnn_nas.models.afoi_layer import AFOILayer, GateMode
from gnn_nas.models.backward_flow import BackwardGCNLayer, EmbeddingRefinement
from gnn_nas.models.virtual_node import VNAutoGate


class AFOIPredictor(nn.Module):
    """
    FORGE Predictor: Adaptive Factorized Operation Interaction.

    Supports two modes:
        - Two-stream (use_backward_flow=False): forward + reverse AFOI layers.
        - Three-stream (use_backward_flow=True): forward + reverse AFOI layers
          + backward GCN with per-layer embedding refinement.

    Args:
        input_dim: Node feature dimension (5 for op-only, 6 with VN).
        hidden_dim: GNN hidden dimension.
        op_embed_dim: Operation embedding dimension.
        num_layers: AFOI layers per direction.
        num_ops: Number of operation types (5 standard, 6 with VN).
        dropout: Dropout rate.
        gate_mode: Which adaptive gating mechanism to use.
        conceptor_C: Scaling constant for lambda(n).
        use_backward_flow: If True, enables three-stream architecture with
            backward GCN and per-layer embedding refinement.
        use_vn_auto_gate: If True, enables learned per-graph VN contribution
            gate. Requires VN nodes to be present in the graph.
    """

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 96,
        op_embed_dim: int = 32,
        num_layers: int = 5,
        num_ops: int = 5,
        dropout: float = 0.1,
        gate_mode: GateMode = GateMode.CONCEPTOR,
        conceptor_C: float = 10.0,
        use_backward_flow: bool = False,
        use_vn_auto_gate: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.op_embed_dim = op_embed_dim
        self.num_ops = num_ops
        self.num_layers = num_layers
        self.gate_mode = gate_mode
        self.conceptor_C = conceptor_C
        self.use_backward_flow = use_backward_flow
        self.use_vn_auto_gate = use_vn_auto_gate

        # Input projection (LayerNorm for batch_size=1 compatibility)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Forward AFOI layers
        self.fwd_layers = nn.ModuleList([
            AFOILayer(
                hidden_dim, op_embed_dim, num_ops, dropout,
                gate_mode=gate_mode, conceptor_C=conceptor_C,
            )
            for _ in range(num_layers)
        ])

        # Reverse AFOI layers (independent weights)
        self.rev_layers = nn.ModuleList([
            AFOILayer(
                hidden_dim, op_embed_dim, num_ops, dropout,
                gate_mode=gate_mode, conceptor_C=conceptor_C,
            )
            for _ in range(num_layers)
        ])

        # --- Backward flow stream (optional third stream) ---
        if use_backward_flow:
            # Lightweight backward GCN layers (no pair gating)
            self.bwd_layers = nn.ModuleList([
                BackwardGCNLayer(hidden_dim, op_embed_dim)
                for _ in range(num_layers)
            ])

            # Per-layer embedding refinement MLPs
            self.emb_refinements = nn.ModuleList([
                EmbeddingRefinement(op_embed_dim, hidden_dim)
                for _ in range(num_layers)
            ])

            # Shared initial op embedding table for backward flow
            # (the AFOI layers have their own op_emb tables; this is the
            # shared table that gets refined and passed to AFOI layers)
            self.shared_op_emb = nn.Embedding(num_ops, op_embed_dim)

            # Default parametrized operation mask (all ops by default;
            # configured per-benchmark via set_param_op_mask)
            self.register_buffer(
                '_param_op_mask',
                torch.ones(num_ops, 1),
            )

        # --- Operation-aware VN with auto-gate ---
        if use_vn_auto_gate:
            self.vn_gate = VNAutoGate(num_ops=num_ops, hidden_dim=32)

        # Prediction head (2x compression ratio, not 3x)
        mlp_input = hidden_dim * (3 if use_backward_flow else 2)
        mlp_hidden = mlp_input // 2  # 384→192 for 3-stream, 256→128 for 2-stream
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

        # Store n_train for forward pass
        self._n_train = 1000

    def set_n_train(self, n: int) -> None:
        """Set the training set size (controls gate complexity)."""
        self._n_train = n

    def set_param_op_mask(self, mask: torch.Tensor) -> None:
        """Set per-type parametrized operation mask for backward flow.

        Args:
            mask: [num_ops, 1] tensor — 1.0 for parametrized ops (convolutions),
                  0.0 for non-parametrized (skip, pool, input, output).
        """
        if self.use_backward_flow:
            self._param_op_mask = mask.to(self._param_op_mask.device)

    def _extract_op_indices(self, x: torch.Tensor) -> torch.Tensor:
        """Extract operation type indices from first num_ops dims."""
        return x[:, :self.num_ops].argmax(dim=1)

    def _compute_vn_gate(self, x, edge_index, batch):
        """Compute per-edge VN gate values if VN auto-gate is enabled.

        Returns:
            (vn_edge_mask, vn_gate_value) or (None, None) if not enabled.
        """
        if not self.use_vn_auto_gate:
            return None, None

        # Compute per-graph gate value
        gate_per_graph = self.vn_gate(x, edge_index, batch)  # [B, 1]

        # Create per-edge mask: True for edges involving VN
        # VN type is the last operation type (index num_ops - 1)
        vn_type = self.num_ops - 1
        op_indices = x[:, :self.num_ops].argmax(dim=1)
        src, dst = edge_index
        vn_edge_mask = (op_indices[src] == vn_type) | (op_indices[dst] == vn_type)

        # Expand per-graph gate to per-edge
        edge_batch = batch[src]
        vn_gate_value = gate_per_graph[edge_batch]  # [E, 1]

        return vn_edge_mask, vn_gate_value

    def _encode_direction(self, x, edge_index, layers, op_indices,
                          op_emb_override=None,
                          vn_edge_mask=None, vn_gate_value=None):
        """Run AFOI encoding in one direction with residual connections.

        Args:
            op_emb_override: Optional refined embeddings [num_ops, op_embed_dim]
                             to pass to each AFOI layer.
            vn_edge_mask: Optional VN edge mask from auto-gate.
            vn_gate_value: Optional VN gate values from auto-gate.
        """
        h = self.input_proj(x)
        for i, layer in enumerate(layers):
            h_prev = h
            h = layer(h, edge_index, op_indices, n_train=self._n_train,
                      op_emb_override=op_emb_override,
                      vn_edge_mask=vn_edge_mask, vn_gate_value=vn_gate_value)
            if i > 0:
                h = h + h_prev
        return h

    def _forward_two_stream(self, x, edge_index, rev_edge_index,
                            op_indices, batch):
        """Standard two-stream forward pass (no backward flow)."""
        vn_mask_fwd, vn_gate_fwd = self._compute_vn_gate(x, edge_index, batch)
        vn_mask_rev, vn_gate_rev = self._compute_vn_gate(x, rev_edge_index, batch)

        fwd_nodes = self._encode_direction(
            x, edge_index, self.fwd_layers, op_indices,
            vn_edge_mask=vn_mask_fwd, vn_gate_value=vn_gate_fwd)
        rev_nodes = self._encode_direction(
            x, rev_edge_index, self.rev_layers, op_indices,
            vn_edge_mask=vn_mask_rev, vn_gate_value=vn_gate_rev)

        fwd_graph = global_mean_pool(fwd_nodes, batch)
        rev_graph = global_mean_pool(rev_nodes, batch)

        return self.mlp(torch.cat([fwd_graph, rev_graph], dim=-1))

    def _forward_three_stream(self, x, edge_index, rev_edge_index,
                              op_indices, batch):
        """Three-stream forward pass with integrated backward flow.

        At each depth level ℓ:
          1. Forward AFOI layer (pair-conditioned gating + shrinkage)
          2. Reverse AFOI layer (pair-conditioned gating + shrinkage)
          3. Backward GCN layer (lightweight, gradient-flow simulation)
          4. Embedding refinement: op_embs updated using fwd + bwd context
        """
        # Compute VN auto-gate (once, applied at every layer)
        vn_mask_fwd, vn_gate_fwd = self._compute_vn_gate(x, edge_index, batch)
        vn_mask_rev, vn_gate_rev = self._compute_vn_gate(x, rev_edge_index, batch)

        h_proj = self.input_proj(x)
        h_fwd = h_proj
        h_rev = h_proj
        h_bwd = h_proj

        # Start with shared initial embeddings
        op_embs = self.shared_op_emb.weight  # [num_ops, op_embed_dim]

        for i in range(self.num_layers):
            # --- Three parallel streams ---
            h_fwd_prev = h_fwd
            h_rev_prev = h_rev

            # Forward AFOI layer with current op_embs + VN gate
            h_fwd = self.fwd_layers[i](
                h_fwd, edge_index, op_indices,
                n_train=self._n_train, op_emb_override=op_embs,
                vn_edge_mask=vn_mask_fwd, vn_gate_value=vn_gate_fwd,
            )
            if i > 0:
                h_fwd = h_fwd + h_fwd_prev

            # Reverse AFOI layer with current op_embs + VN gate
            h_rev = self.rev_layers[i](
                h_rev, rev_edge_index, op_indices,
                n_train=self._n_train, op_emb_override=op_embs,
                vn_edge_mask=vn_mask_rev, vn_gate_value=vn_gate_rev,
            )
            if i > 0:
                h_rev = h_rev + h_rev_prev

            # Backward GCN layer (lightweight, on reversed edges)
            h_bwd = self.bwd_layers[i](
                h_bwd, rev_edge_index, op_embs, op_indices,
            )

            # --- Integrated embedding refinement ---
            op_embs = self.emb_refinements[i](
                op_embs, h_fwd, h_bwd, op_indices,
                self._param_op_mask, self.num_ops,
            )

        # Pool all three streams
        fwd_graph = global_mean_pool(h_fwd, batch)
        rev_graph = global_mean_pool(h_rev, batch)
        bwd_graph = global_mean_pool(h_bwd, batch)

        return self.mlp(torch.cat([fwd_graph, rev_graph, bwd_graph], dim=-1))

    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: PyG Data with x, edge_index, and optionally
                  rev_edge_index, batch.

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

        if self.use_backward_flow:
            return self._forward_three_stream(
                x, edge_index, rev_edge_index, op_indices, batch
            )
        else:
            return self._forward_two_stream(
                x, edge_index, rev_edge_index, op_indices, batch
            )

    def get_adaptive_regularization(self) -> torch.Tensor:
        """Compute total adaptive regularization loss across all layers."""
        reg = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in list(self.fwd_layers) + list(self.rev_layers):
            reg = reg + layer.get_adaptive_regularization(self._n_train)
        return reg

    def update_loss_signal(self, loss_value: float) -> None:
        """Update running loss for neuromodulation in all layers."""
        for layer in list(self.fwd_layers) + list(self.rev_layers):
            layer.update_loss_signal(loss_value)

    def get_complexity_diagnostics(self) -> Dict[str, Any]:
        """Get complexity diagnostics from all layers."""
        diag = {
            "gate_mode": self.gate_mode.value,
            "n_train": self._n_train,
            "layers": {},
        }
        for i, layer in enumerate(self.fwd_layers):
            diag["layers"][f"fwd_{i}"] = layer.get_effective_complexity(self._n_train)
        for i, layer in enumerate(self.rev_layers):
            diag["layers"][f"rev_{i}"] = layer.get_effective_complexity(self._n_train)
        return diag

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self) -> Dict[str, Any]:
        return {
            'model_type': 'AFOIPredictor',
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'num_ops': self.num_ops,
            'gate_mode': self.gate_mode.value,
            'conceptor_C': self.conceptor_C,
            'num_parameters': self.count_parameters(),
        }

    def __repr__(self) -> str:
        return (
            f"AFOIPredictor(gate={self.gate_mode.value}, "
            f"hidden={self.hidden_dim}, layers={self.num_layers}, "
            f"params={self.count_parameters():,})"
        )
