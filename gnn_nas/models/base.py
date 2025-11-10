"""
Base GNN predictor class with common functionality.
"""

import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from typing import Optional, Dict, Any
from abc import ABC, abstractmethod


class BaseGNNPredictor(nn.Module, ABC):
    """
    Abstract base class for GNN-based performance predictors.

    All GNN models should inherit from this class and implement
    the forward and encode methods.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int = 1,
        num_layers: int = 4,
        dropout: float = 0.1,
        **kwargs
    ):
        """
        Initialize base GNN predictor.

        Args:
            input_dim: Dimension of input node features
            hidden_dim: Dimension of hidden layers
            output_dim: Dimension of output (usually 1 for regression)
            num_layers: Number of GNN layers
            dropout: Dropout rate
            **kwargs: Additional model-specific arguments
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout = dropout

    @abstractmethod
    def encode(self, data: Data) -> torch.Tensor:
        """
        Encode graph into node embeddings.

        Args:
            data: PyTorch Geometric Data object

        Returns:
            Node embeddings (num_nodes x hidden_dim)
        """
        pass

    @abstractmethod
    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass to predict performance.

        Args:
            data: PyTorch Geometric Data object (or Batch)

        Returns:
            Predicted performance (batch_size x output_dim)
        """
        pass

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Get graph-level embeddings (after pooling).

        Args:
            data: PyTorch Geometric Data object

        Returns:
            Graph embeddings (batch_size x hidden_dim)
        """
        # Default implementation - override if needed
        node_embeddings = self.encode(data)
        # Simple mean pooling
        return torch.mean(node_embeddings, dim=0, keepdim=True)

    def count_parameters(self) -> int:
        """Count number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return {
            'model_type': self.__class__.__name__,
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'num_parameters': self.count_parameters(),
        }


class MLPHead(nn.Module):
    """
    Multi-layer perceptron head for graph-level prediction.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        output_dim: int,
        dropout: float = 0.1,
        activation: str = 'relu',
        use_batch_norm: bool = True,
    ):
        """
        Initialize MLP head.

        Args:
            input_dim: Input dimension
            hidden_dims: List of hidden layer dimensions
            output_dim: Output dimension
            dropout: Dropout rate
            activation: Activation function name
            use_batch_norm: Whether to use batch normalization
        """
        super().__init__()

        # Activation function
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'leaky_relu':
            act_fn = nn.LeakyReLU
        elif activation == 'elu':
            act_fn = nn.ELU
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(act_fn())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.mlp(x)


class GlobalAttentionPooling(nn.Module):
    """
    Global attention pooling for graph-level representation.

    Computes attention weights for each node and performs weighted sum.
    """

    def __init__(self, hidden_dim: int, attention_dim: int = 64):
        """
        Initialize attention pooling.

        Args:
            hidden_dim: Dimension of node embeddings
            attention_dim: Dimension of attention mechanism
        """
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1),
        )

    def forward(self, x: torch.Tensor, batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Node embeddings (num_nodes x hidden_dim)
            batch: Batch assignment vector (num_nodes,)

        Returns:
            Graph embeddings (num_graphs x hidden_dim)
        """
        # Compute attention weights
        weights = self.attention(x)  # (num_nodes, 1)

        if batch is None:
            # Single graph
            weights = torch.softmax(weights, dim=0)
            return torch.sum(weights * x, dim=0, keepdim=True)
        else:
            # Multiple graphs in batch
            from torch_geometric.utils import softmax
            weights = softmax(weights.squeeze(-1), batch)  # (num_nodes,)

            # Weighted sum per graph
            from torch_geometric.nn import global_add_pool
            weighted_x = weights.unsqueeze(-1) * x
            return global_add_pool(weighted_x, batch)
