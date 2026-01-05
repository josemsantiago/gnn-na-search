"""
Multi-Scale Graph Isomorphism Network with Jumping Knowledge.

This module implements an enhanced GIN architecture incorporating:
1. Multi-scale pooling at each layer
2. Jumping Knowledge (JK) connections
3. Optional attention-based aggregation
4. Spectral regularization

Author: Jose Santiago Echevarria
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.nn import JumpingKnowledge
from torch_geometric.utils import softmax as scatter_softmax
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple, List


class GlobalAttentionPooling(nn.Module):
    """
    Learnable attention-based graph pooling.

    Computes attention weights for each node and performs weighted aggregation.
    Uses scatter_softmax for proper per-graph normalization in batched data.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        Compute attention-weighted pooling.

        Args:
            x: Node features [num_nodes, hidden_dim]
            batch: Batch assignment [num_nodes]

        Returns:
            Graph-level representations [num_graphs, hidden_dim]
        """
        # Compute attention scores
        attn_scores = self.attention(x).squeeze(-1)

        # Use scatter_softmax for proper per-graph normalization
        # This ensures attention weights sum to 1 within each graph, not globally
        attn_weights = scatter_softmax(attn_scores, batch)

        # Weighted sum
        weighted = x * attn_weights.unsqueeze(-1)

        # Sum per graph
        return global_add_pool(weighted, batch)


class MultiScalePooling(nn.Module):
    """
    Multi-scale pooling combining different pooling strategies.
    """

    def __init__(self, hidden_dim: int, use_attention: bool = True):
        super().__init__()
        self.use_attention = use_attention

        if use_attention:
            self.attention_pool = GlobalAttentionPooling(hidden_dim)

        # Projection to combine pooling outputs
        num_pools = 4 if use_attention else 3
        self.projection = nn.Linear(hidden_dim * num_pools, hidden_dim)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-scale pooled representation.

        Args:
            x: Node features [num_nodes, hidden_dim]
            batch: Batch assignment [num_nodes]

        Returns:
            Graph-level representations [num_graphs, hidden_dim]
        """
        # Multiple pooling strategies
        mean_pool = global_mean_pool(x, batch)
        sum_pool = global_add_pool(x, batch)
        max_pool = global_max_pool(x, batch)

        pools = [mean_pool, sum_pool, max_pool]

        if self.use_attention:
            attn_pool = self.attention_pool(x, batch)
            pools.append(attn_pool)

        # Concatenate and project
        combined = torch.cat(pools, dim=-1)
        return self.projection(combined)


class MultiScaleGIN(nn.Module):
    """
    Multi-Scale Graph Isomorphism Network with Jumping Knowledge.

    Novel architecture combining:
    - GIN layers with residual connections
    - Multi-scale pooling at each layer
    - Jumping Knowledge for layer aggregation
    - Batch normalization and dropout

    This architecture captures both local and global graph structure
    at multiple scales, improving performance prediction accuracy.
    """

    def __init__(
        self,
        input_dim: int = 14,
        hidden_dim: int = 128,
        num_layers: int = 5,
        dropout: float = 0.1,
        jk_mode: str = 'cat',  # 'cat', 'max', 'lstm'
        use_attention_pool: bool = True,
        use_edge_features: bool = False
    ):
        """
        Initialize Multi-Scale GIN.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of GIN layers
            dropout: Dropout probability
            jk_mode: Jumping Knowledge aggregation mode
            use_attention_pool: Use attention-based pooling
            use_edge_features: Use edge features in message passing
        """
        super().__init__()

        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.jk_mode = jk_mode

        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # GIN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.pools = nn.ModuleList()

        for i in range(num_layers):
            # MLP for GIN update
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU()
            )

            self.convs.append(GINConv(mlp, train_eps=True))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
            self.pools.append(MultiScalePooling(hidden_dim, use_attention_pool))

        # Jumping Knowledge
        if jk_mode == 'lstm':
            self.jk = JumpingKnowledge(mode='lstm', channels=hidden_dim, num_layers=2)
            jk_output_dim = hidden_dim
        elif jk_mode == 'cat':
            self.jk = JumpingKnowledge(mode='cat')
            jk_output_dim = hidden_dim * num_layers
        else:  # max
            self.jk = JumpingKnowledge(mode='max')
            jk_output_dim = hidden_dim

        # Final MLP for prediction
        self.mlp = nn.Sequential(
            nn.Linear(jk_output_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: PyTorch Geometric Data object with:
                - x: Node features [num_nodes, input_dim]
                - edge_index: Edge connectivity [2, num_edges]
                - batch: Batch assignment [num_nodes]

        Returns:
            Predictions [batch_size, 1]
        """
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Input projection
        x = self.input_proj(x)

        # Store layer outputs for JK
        layer_outputs = []

        for i, (conv, bn, pool) in enumerate(zip(self.convs, self.batch_norms, self.pools)):
            # GIN convolution
            x_new = conv(x, edge_index)

            # Batch normalization
            x_new = bn(x_new)

            # Residual connection (after first layer)
            if i > 0:
                x_new = x_new + x

            # Activation and dropout
            x_new = F.relu(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)

            x = x_new

            # Multi-scale pooling for this layer
            graph_repr = pool(x, batch)
            layer_outputs.append(graph_repr)

        # Jumping Knowledge aggregation
        combined = self.jk(layer_outputs)

        # Final prediction
        output = self.mlp(combined)

        return output

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Get graph embeddings before final prediction.

        Args:
            data: PyTorch Geometric Data object

        Returns:
            Graph embeddings [batch_size, jk_output_dim]
        """
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Input projection
        x = self.input_proj(x)

        # Store layer outputs for JK
        layer_outputs = []

        for i, (conv, bn, pool) in enumerate(zip(self.convs, self.batch_norms, self.pools)):
            x_new = conv(x, edge_index)
            x_new = bn(x_new)

            if i > 0:
                x_new = x_new + x

            x_new = F.relu(x_new)
            x = x_new

            graph_repr = pool(x, batch)
            layer_outputs.append(graph_repr)

        # Jumping Knowledge aggregation
        return self.jk(layer_outputs)

    def predict_with_uncertainty(self, data: Data, num_samples: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions with uncertainty estimation using MC Dropout.

        Args:
            data: PyTorch Geometric Data object
            num_samples: Number of forward passes for uncertainty estimation

        Returns:
            Tuple of (mean prediction, variance)
        """
        self.train()  # Enable dropout

        predictions = []
        for _ in range(num_samples):
            with torch.no_grad():
                pred = self.forward(data)
                predictions.append(pred)

        predictions = torch.stack(predictions)
        mean = predictions.mean(dim=0)
        variance = predictions.var(dim=0)

        self.eval()
        return mean, variance

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SpectralRegularizedGIN(MultiScaleGIN):
    """
    Multi-Scale GIN with spectral regularization to prevent over-smoothing.

    Adds regularization term based on eigenvalue dispersion of node embeddings.
    """

    def __init__(self, *args, spectral_reg_weight: float = 0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.spectral_reg_weight = spectral_reg_weight

    def compute_spectral_regularization(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute spectral regularization loss.

        Encourages diverse node representations by penalizing
        small eigenvalues of the embedding covariance matrix.

        Args:
            x: Node embeddings [num_nodes, hidden_dim]

        Returns:
            Regularization loss scalar
        """
        # Center embeddings
        x_centered = x - x.mean(dim=0, keepdim=True)

        # Covariance matrix
        cov = (x_centered.T @ x_centered) / (x.size(0) - 1)

        # Eigenvalues
        eigenvalues = torch.linalg.eigvalsh(cov)

        # Penalize small eigenvalues (promotes diversity)
        # Log barrier on eigenvalues
        reg = -torch.log(eigenvalues + 1e-6).mean()

        return self.spectral_reg_weight * reg

    def forward_with_regularization(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both predictions and regularization loss.

        Args:
            data: PyTorch Geometric Data object

        Returns:
            Tuple of (predictions, regularization_loss)
        """
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        x = self.input_proj(x)
        layer_outputs = []
        reg_losses = []

        for i, (conv, bn, pool) in enumerate(zip(self.convs, self.batch_norms, self.pools)):
            x_new = conv(x, edge_index)
            x_new = bn(x_new)

            if i > 0:
                x_new = x_new + x

            x_new = F.relu(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)

            # Compute regularization at each layer
            if self.training:
                reg_losses.append(self.compute_spectral_regularization(x_new))

            x = x_new
            graph_repr = pool(x, batch)
            layer_outputs.append(graph_repr)

        combined = self.jk(layer_outputs)
        output = self.mlp(combined)

        reg_loss = sum(reg_losses) / len(reg_losses) if reg_losses else torch.tensor(0.0, device=output.device)

        return output, reg_loss


class VIBRegularizedGIN(MultiScaleGIN):
    """
    Multi-Scale GIN with Variational Information Bottleneck regularization.

    Implements the Information Bottleneck principle to learn compressed
    yet predictive representations.
    """

    def __init__(self, *args, vib_weight: float = 0.001, **kwargs):
        super().__init__(*args, **kwargs)
        self.vib_weight = vib_weight

        # Use self.hidden_dim set by parent class, not kwargs
        # This ensures correct dimensions regardless of how hidden_dim is passed
        hidden_dim = self.hidden_dim

        # Additional layers for VIB (mean and log-variance)
        self.vib_mean = nn.Linear(hidden_dim, hidden_dim)
        self.vib_logvar = nn.Linear(hidden_dim, hidden_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for VAE-style training."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def forward_with_vib(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with VIB regularization.

        Args:
            data: PyTorch Geometric Data object

        Returns:
            Tuple of (predictions, kl_divergence_loss)
        """
        # Get embeddings
        embeddings = self.get_embeddings(data)

        # VIB encoding
        mu = self.vib_mean(embeddings)
        logvar = self.vib_logvar(embeddings)

        # Reparameterize
        z = self.reparameterize(mu, logvar)

        # Predict from compressed representation
        output = self.mlp(z)

        # KL divergence from standard normal
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        return output, self.vib_weight * kl_loss
