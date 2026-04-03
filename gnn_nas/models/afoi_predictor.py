"""
AFOI Predictor: Adaptive Factorized Operation Interaction for NAS.

The full predictor model wrapping AFOI layers into a bidirectional
graph neural network for architecture performance prediction.

Architecture:
    1. Input projection (op-only features -> hidden_dim)
    2. K AFOI layers (forward direction on DAG)
    3. K AFOI layers (reverse direction for gradient flow)
    4. Mean pooling to graph level
    5. MLP prediction head

The model's effective complexity is controlled by:
    - n_train: passed at forward time, determines lambda(n) in all gates
    - Gate mode: selected at initialization, determines the adaptation mechanism
    - Training dynamics: running statistics (conceptor/neuromod) accumulate
      during training, providing per-dimension adaptation

Author: Jose Santiago Echevarria
"""

from typing import Any, Dict

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

from gnn_nas.models.afoi_layer import AFOILayer, GateMode


class AFOIPredictor(nn.Module):
    """
    Adaptive Factorized Operation Interaction Predictor.

    Args:
        input_dim: Node feature dimension (5 for op-only, 6 with VN).
        hidden_dim: GNN hidden dimension.
        op_embed_dim: Operation embedding dimension.
        num_layers: AFOI layers per direction.
        num_ops: Number of operation types (5 standard, 6 with VN).
        dropout: Dropout rate.
        gate_mode: Which adaptive gating mechanism to use.
        conceptor_C: Scaling constant for lambda(n).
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
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_ops = num_ops
        self.num_layers = num_layers
        self.gate_mode = gate_mode
        self.conceptor_C = conceptor_C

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

        # Prediction head
        mlp_input = hidden_dim * 2  # fwd + rev
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Store n_train for forward pass
        self._n_train = 1000

    def set_n_train(self, n: int) -> None:
        """Set the training set size (controls gate complexity)."""
        self._n_train = n

    def _extract_op_indices(self, x: torch.Tensor) -> torch.Tensor:
        """Extract operation type indices from first num_ops dims."""
        return x[:, :self.num_ops].argmax(dim=1)

    def _encode_direction(self, x, edge_index, layers, op_indices):
        """Run AFOI encoding in one direction with residual connections."""
        h = self.input_proj(x)
        for i, layer in enumerate(layers):
            h_prev = h
            h = layer(h, edge_index, op_indices, n_train=self._n_train)
            if i > 0:
                h = h + h_prev
        return h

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

        # Bidirectional encoding
        fwd_nodes = self._encode_direction(x, edge_index, self.fwd_layers, op_indices)
        rev_nodes = self._encode_direction(x, rev_edge_index, self.rev_layers, op_indices)

        # Mean pooling to graph level
        fwd_graph = global_mean_pool(fwd_nodes, batch)
        rev_graph = global_mean_pool(rev_nodes, batch)

        return self.mlp(torch.cat([fwd_graph, rev_graph], dim=-1))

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
