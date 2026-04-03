"""
Graph Attention Network (GAT) for architecture performance prediction.

GAT uses attention mechanisms to learn adaptive edge weights,
allowing the model to focus on more important neighbors.

Reference: Veličković et al., "Graph Attention Networks" (ICLR 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data

from gnn_nas.models.base import BaseGNNPredictor, MLPHead


class GATPredictor(BaseGNNPredictor):
    """
    GAT-based architecture performance predictor.

    Uses multi-head attention to aggregate neighbor information,
    learning which edges are most important for each node.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 1,
        num_layers: int = 4,
        dropout: float = 0.1,
        num_heads: int = 4,
        concat_heads: bool = True,
        attention_dropout: float = 0.1,
        pooling: str = 'mean',
        attention_dim: int = 64,
        output_hidden_dims: list = None,
        **kwargs
    ):
        """
        Initialize GAT predictor.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension (per head if concat_heads=True)
            output_dim: Output dimension
            num_layers: Number of GAT layers
            dropout: Dropout rate
            num_heads: Number of attention heads
            concat_heads: Whether to concatenate or average heads
            attention_dropout: Dropout rate for attention weights
            pooling: Pooling method
            attention_dim: Attention dimension for global pooling
            output_hidden_dims: Hidden dimensions for output MLP
        """
        super().__init__(
            input_dim, hidden_dim, output_dim, num_layers, dropout,
            pooling=pooling, attention_dim=attention_dim,
        )

        self.num_heads = num_heads
        self.concat_heads = concat_heads
        self.attention_dropout = attention_dropout

        if output_hidden_dims is None:
            output_hidden_dims = [256, 128, 64]

        # Calculate per-head and effective output dimensions.
        # GATConv behavior:
        #   concat=True  -> output dim = head_dim * num_heads
        #   concat=False -> output dim = head_dim (averaged across heads)
        # We want the effective output to always equal hidden_dim.
        if concat_heads:
            head_dim = hidden_dim // num_heads
            if head_dim * num_heads != hidden_dim:
                raise ValueError(
                    f"hidden_dim ({hidden_dim}) must be divisible by "
                    f"num_heads ({num_heads}) when concat_heads=True"
                )
            self.effective_hidden = head_dim * num_heads  # == hidden_dim
        else:
            head_dim = hidden_dim
            self.effective_hidden = hidden_dim

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, self.effective_hidden),
            nn.BatchNorm1d(self.effective_hidden),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # GAT layers
        self.gat_convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for i in range(num_layers):
            gat_conv = GATConv(
                in_channels=self.effective_hidden,
                out_channels=head_dim,
                heads=num_heads,
                concat=concat_heads,
                dropout=attention_dropout,
                add_self_loops=True,
                bias=True,
            )

            self.gat_convs.append(gat_conv)
            self.batch_norms.append(nn.BatchNorm1d(self.effective_hidden))

        # Pooling layer (uses base class infrastructure)
        self._init_pooling(self.effective_hidden)

        # Output MLP
        self.output_mlp = MLPHead(
            input_dim=self.effective_hidden,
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

        # GAT layers with residual connections
        for i, (conv, bn) in enumerate(zip(self.gat_convs, self.batch_norms)):
            x_prev = x

            # GAT convolution
            x = conv(x, edge_index)
            x = bn(x)
            x = F.elu(x)  # ELU activation works well with attention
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
