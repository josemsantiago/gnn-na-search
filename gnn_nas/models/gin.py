"""
Graph Isomorphism Network (GIN) for architecture performance prediction.

GIN is provably the most expressive GNN architecture for graph classification tasks.
It implements the Weisfeiler-Lehman graph isomorphism test.

Reference: Xu et al., "How Powerful are Graph Neural Networks?" (ICLR 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch

from gnn_nas.models.base import BaseGNNPredictor, MLPHead, GlobalAttentionPooling


class GINPredictor(BaseGNNPredictor):
    """
    GIN-based architecture performance predictor.

    GIN uses the sum aggregation and applies an MLP to node features,
    making it maximally expressive among message-passing GNNs.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 1,
        num_layers: int = 5,
        dropout: float = 0.1,
        eps: float = 0.0,
        train_eps: bool = True,
        mlp_layers: int = 2,
        pooling: str = 'mean',
        attention_dim: int = 64,
        output_hidden_dims: list = None,
        **kwargs
    ):
        """
        Initialize GIN predictor.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            output_dim: Output dimension (1 for regression)
            num_layers: Number of GIN layers
            dropout: Dropout rate
            eps: Initial epsilon for GIN (for weighting self-loops)
            train_eps: Whether to learn epsilon
            mlp_layers: Number of MLP layers in each GIN layer
            pooling: Pooling method ('mean', 'sum', 'max', 'attention')
            attention_dim: Attention dimension (for attention pooling)
            output_hidden_dims: Hidden dimensions for output MLP
        """
        super().__init__(input_dim, hidden_dim, output_dim, num_layers, dropout)

        self.eps = eps
        self.train_eps = train_eps
        self.mlp_layers = mlp_layers
        self.pooling_method = pooling

        if output_hidden_dims is None:
            output_hidden_dims = [256, 128, 64]

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # GIN layers
        self.gin_convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for _ in range(num_layers):
            # MLP for GIN
            mlp = self._build_mlp(hidden_dim, hidden_dim, mlp_layers)

            # GIN convolutional layer
            gin_conv = GINConv(mlp, eps=eps, train_eps=train_eps)

            self.gin_convs.append(gin_conv)
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Pooling layer
        if pooling == 'attention':
            self.pool = GlobalAttentionPooling(hidden_dim, attention_dim)
        elif pooling == 'mean':
            self.pool = global_mean_pool
        elif pooling == 'sum' or pooling == 'add':
            self.pool = global_add_pool
        elif pooling == 'max':
            self.pool = global_max_pool
        else:
            raise ValueError(f"Unknown pooling method: {pooling}")

        # Output MLP
        self.output_mlp = MLPHead(
            input_dim=hidden_dim,
            hidden_dims=output_hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
            activation='relu',
            use_batch_norm=True,
        )

    def _build_mlp(self, input_dim: int, output_dim: int, num_layers: int) -> nn.Sequential:
        """Build MLP for GIN layer."""
        layers = []

        for i in range(num_layers):
            if i == 0:
                layers.extend([
                    nn.Linear(input_dim, output_dim),
                    nn.BatchNorm1d(output_dim),
                    nn.ReLU(),
                ])
            else:
                layers.extend([
                    nn.Linear(output_dim, output_dim),
                    nn.BatchNorm1d(output_dim),
                    nn.ReLU(),
                ])

        return nn.Sequential(*layers)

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

        # GIN layers with residual connections
        for i, (conv, bn) in enumerate(zip(self.gin_convs, self.batch_norms)):
            x_prev = x

            # GIN convolution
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
        # Encode nodes
        node_embeddings = self.encode(data)

        # Pool to graph-level representation
        if self.pooling_method == 'attention':
            batch = data.batch if isinstance(data, Batch) else None
            graph_embedding = self.pool(node_embeddings, batch)
        else:
            batch = data.batch if isinstance(data, Batch) else \
                    torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
            graph_embedding = self.pool(node_embeddings, batch)

        # Output MLP
        output = self.output_mlp(graph_embedding)

        return output

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Get graph-level embeddings without the output head.

        Useful for visualization and analysis.
        """
        node_embeddings = self.encode(data)

        if self.pooling_method == 'attention':
            batch = data.batch if isinstance(data, Batch) else None
            graph_embedding = self.pool(node_embeddings, batch)
        else:
            batch = data.batch if isinstance(data, Batch) else \
                    torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
            graph_embedding = self.pool(node_embeddings, batch)

        return graph_embedding
