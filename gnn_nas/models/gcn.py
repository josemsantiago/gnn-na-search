"""
Graph Convolutional Network (GCN) for architecture performance prediction.

GCN is a classic baseline that uses spectral graph convolutions
for message passing.

Reference: Kipf & Welling, "Semi-Supervised Classification with Graph
           Convolutional Networks" (ICLR 2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

from gnn_nas.models.base import BaseGNNPredictor, MLPHead


class GCNPredictor(BaseGNNPredictor):
    """
    GCN-based architecture performance predictor.

    Uses spectral graph convolutions for message passing.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 1,
        num_layers: int = 4,
        dropout: float = 0.1,
        improved: bool = True,
        add_self_loops: bool = True,
        normalize: bool = True,
        pooling: str = 'mean',
        attention_dim: int = 64,
        output_hidden_dims: list = None,
        **kwargs
    ):
        """
        Initialize GCN predictor.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            num_layers: Number of GCN layers
            dropout: Dropout rate
            improved: Whether to use improved GCN
            add_self_loops: Whether to add self-loops
            normalize: Whether to normalize adjacency matrix
            pooling: Pooling method
            attention_dim: Attention dimension for global pooling
            output_hidden_dims: Hidden dimensions for output MLP
        """
        super().__init__(
            input_dim, hidden_dim, output_dim, num_layers, dropout,
            pooling=pooling, attention_dim=attention_dim,
        )

        self.improved = improved
        self.add_self_loops = add_self_loops
        self.normalize = normalize

        if output_hidden_dims is None:
            output_hidden_dims = [256, 128, 64]

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # GCN layers
        self.gcn_convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for _ in range(num_layers):
            gcn_conv = GCNConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                improved=improved,
                add_self_loops=add_self_loops,
                normalize=normalize,
                bias=True,
            )

            self.gcn_convs.append(gcn_conv)
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Pooling layer (uses base class infrastructure)
        self._init_pooling(hidden_dim)

        # Output MLP
        self.output_mlp = MLPHead(
            input_dim=hidden_dim,
            hidden_dims=output_hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
            activation='relu',
            use_batch_norm=True,
        )

    def encode(self, data: Data) -> torch.Tensor:
        """
        Encode graph nodes into embeddings.

        Args:
            data: PyTorch Geometric Data object

        Returns:
            Node embeddings
        """
        x, edge_index = data.x, data.edge_index

        # Input projection
        x = self.input_proj(x)

        # GCN layers with residual connections
        for i, (conv, bn) in enumerate(zip(self.gcn_convs, self.batch_norms)):
            x_prev = x

            # GCN convolution
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

            # Residual connection (after first layer)
            if i > 0:
                x = x + x_prev

        return x

    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass for prediction.

        Args:
            data: PyTorch Geometric Data or Batch object

        Returns:
            Predicted performance values
        """
        node_embeddings = self.encode(data)
        graph_embedding = self._pool_graph(node_embeddings, data)
        return self.output_mlp(graph_embedding)
