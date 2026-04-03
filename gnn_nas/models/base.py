"""
Base GNN predictor class with common functionality.

This module provides the abstract base class for all GNN-based performance
predictors, along with shared components like pooling layers and MLP heads.

Author: Jose Santiago Echevarria
"""

import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool
from typing import Optional, Dict, Any, List, Union, Callable
from abc import ABC, abstractmethod

from gnn_nas.constants import ModelDefaults
from gnn_nas.exceptions import ModelConfigurationError


class BaseGNNPredictor(nn.Module, ABC):
    """
    Abstract base class for GNN-based performance predictors.

    All GNN models (GIN, GAT, GCN) inherit from this class. It provides:
    - Common initialization and parameter management
    - Unified pooling logic (avoiding code duplication)
    - Configuration serialization for checkpoints
    - Abstract interface for encode() and forward()

    Attributes:
        input_dim: Dimension of input node features
        hidden_dim: Dimension of hidden layers
        output_dim: Output dimension (typically 1 for regression)
        num_layers: Number of GNN message-passing layers
        dropout: Dropout probability
        pooling_method: Name of pooling strategy used
    """

    # Valid pooling methods
    VALID_POOLING_METHODS = ('mean', 'sum', 'add', 'max', 'attention')

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = ModelDefaults.hidden_dim,
        output_dim: int = ModelDefaults.output_dim,
        num_layers: int = ModelDefaults.num_layers,
        dropout: float = ModelDefaults.dropout,
        pooling: str = ModelDefaults.pooling,
        attention_dim: int = ModelDefaults.attention_dim,
        **kwargs
    ):
        """
        Initialize base GNN predictor.

        Args:
            input_dim: Dimension of input node features
            hidden_dim: Dimension of hidden layers
            output_dim: Dimension of output (usually 1 for regression)
            num_layers: Number of GNN layers
            dropout: Dropout rate (0.0 to 1.0)
            pooling: Graph pooling method - one of 'mean', 'sum', 'max', 'attention'
            attention_dim: Dimension for attention pooling (if used)
            **kwargs: Additional model-specific arguments (ignored in base)

        Raises:
            ModelConfigurationError: If parameters are invalid
        """
        super().__init__()

        # Validate inputs
        self._validate_base_config(input_dim, hidden_dim, num_layers, dropout, pooling)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.pooling_method = pooling
        self.attention_dim = attention_dim

        # Pooling will be initialized by subclass or _init_pooling
        self.pool: Optional[Union[nn.Module, Callable]] = None

    def _validate_base_config(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        pooling: str,
    ) -> None:
        """
        Validate base configuration parameters.

        Raises:
            ModelConfigurationError: If any parameter is invalid
        """
        if input_dim <= 0:
            raise ModelConfigurationError(
                parameter='input_dim',
                value=input_dim,
                reason='Must be positive',
            )

        if hidden_dim <= 0:
            raise ModelConfigurationError(
                parameter='hidden_dim',
                value=hidden_dim,
                reason='Must be positive',
            )

        if num_layers <= 0:
            raise ModelConfigurationError(
                parameter='num_layers',
                value=num_layers,
                reason='Must be positive',
            )

        if not 0.0 <= dropout < 1.0:
            raise ModelConfigurationError(
                parameter='dropout',
                value=dropout,
                reason='Must be in range [0.0, 1.0)',
            )

        if pooling not in self.VALID_POOLING_METHODS:
            raise ModelConfigurationError(
                parameter='pooling',
                value=pooling,
                reason=f'Must be one of {self.VALID_POOLING_METHODS}',
                valid_values=list(self.VALID_POOLING_METHODS),
            )

    def _init_pooling(self, embedding_dim: int) -> None:
        """
        Initialize the pooling layer.

        This method should be called by subclasses after determining their
        effective embedding dimension.

        Args:
            embedding_dim: Dimension of node embeddings to pool
        """
        if self.pooling_method == 'attention':
            self.pool = GlobalAttentionPooling(embedding_dim, self.attention_dim)
        elif self.pooling_method == 'mean':
            self.pool = global_mean_pool
        elif self.pooling_method in ('sum', 'add'):
            self.pool = global_add_pool
        elif self.pooling_method == 'max':
            self.pool = global_max_pool

    def _pool_graph(
        self,
        node_embeddings: torch.Tensor,
        data: Union[Data, Batch],
    ) -> torch.Tensor:
        """
        Pool node embeddings to graph-level representation.

        This is the unified pooling logic extracted from all model classes
        to avoid code duplication and ensure consistency.

        Args:
            node_embeddings: Node embeddings tensor (num_nodes x hidden_dim)
            data: PyTorch Geometric Data or Batch object

        Returns:
            Graph-level embeddings (num_graphs x hidden_dim)
        """
        if self.pool is None:
            raise RuntimeError("Pooling layer not initialized. Call _init_pooling first.")

        # Get batch assignment vector
        if isinstance(data, Batch):
            batch = data.batch
        else:
            # Single graph - create a batch vector of all zeros
            batch = torch.zeros(
                data.num_nodes,
                dtype=torch.long,
                device=node_embeddings.device
            )

        # Apply pooling
        if self.pooling_method == 'attention':
            # Attention pooling handles None batch internally
            batch_for_attention = data.batch if isinstance(data, Batch) else None
            return self.pool(node_embeddings, batch_for_attention)
        else:
            return self.pool(node_embeddings, batch)

    @abstractmethod
    def encode(self, data: Data) -> torch.Tensor:
        """
        Encode graph into node embeddings.

        This method applies the GNN message-passing layers to produce
        node-level representations.

        Args:
            data: PyTorch Geometric Data object containing:
                  - x: Node feature matrix (num_nodes x input_dim)
                  - edge_index: Edge connectivity (2 x num_edges)

        Returns:
            Node embeddings tensor (num_nodes x hidden_dim)
        """
        pass

    @abstractmethod
    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass to predict performance.

        This method:
        1. Encodes the graph into node embeddings
        2. Pools to graph-level representation
        3. Passes through output MLP

        Args:
            data: PyTorch Geometric Data object (single graph or Batch)

        Returns:
            Predicted performance values (batch_size x output_dim)
        """
        pass

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Get graph-level embeddings (before output head).

        Useful for visualization, similarity computation, and interpretability.

        Args:
            data: PyTorch Geometric Data object

        Returns:
            Graph embeddings (batch_size x hidden_dim)
        """
        node_embeddings = self.encode(data)
        return self._pool_graph(node_embeddings, data)

    def count_parameters(self) -> int:
        """
        Count number of trainable parameters.

        Returns:
            Total number of parameters that require gradients
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self) -> Dict[str, Any]:
        """
        Get model configuration for serialization.

        This configuration can be used to reconstruct the model
        from a checkpoint.

        Returns:
            Dictionary containing all configuration parameters
        """
        return {
            'model_type': self.__class__.__name__,
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'pooling': self.pooling_method,
            'attention_dim': self.attention_dim,
            'num_parameters': self.count_parameters(),
        }

    def __repr__(self) -> str:
        """String representation of the model."""
        return (
            f"{self.__class__.__name__}("
            f"input_dim={self.input_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"num_layers={self.num_layers}, "
            f"pooling={self.pooling_method}, "
            f"params={self.count_parameters():,})"
        )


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
        # Uses LayerNorm instead of BatchNorm1d to support batch_size=1
        # (common in graph-level prediction after pooling)
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.LayerNorm(hidden_dim))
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
    Uses scatter_softmax for correct per-graph normalization in batched data.
    """

    def __init__(self, hidden_dim: int, attention_dim: Optional[int] = None):
        """
        Initialize attention pooling.

        Args:
            hidden_dim: Dimension of node embeddings
            attention_dim: Dimension of attention mechanism (defaults to hidden_dim // 2)
        """
        super().__init__()

        if attention_dim is None:
            attention_dim = hidden_dim // 2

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
            batch: Batch assignment vector (num_nodes,). If None, assumes single graph.

        Returns:
            Graph embeddings (num_graphs x hidden_dim)
        """
        from torch_geometric.utils import softmax as scatter_softmax

        # Compute attention scores
        attn_scores = self.attention(x).squeeze(-1)  # (num_nodes,)

        if batch is None:
            # Single graph — standard softmax
            attn_weights = torch.softmax(attn_scores, dim=0)
            weighted_x = attn_weights.unsqueeze(-1) * x
            return weighted_x.sum(dim=0, keepdim=True)
        else:
            # Batched graphs — per-graph softmax via scatter
            attn_weights = scatter_softmax(attn_scores, batch)
            weighted_x = attn_weights.unsqueeze(-1) * x
            return global_add_pool(weighted_x, batch)
