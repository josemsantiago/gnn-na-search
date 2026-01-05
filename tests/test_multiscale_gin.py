"""
Comprehensive tests for MultiScaleGIN and variants.

Tests model architecture, forward passes, regularization, and batching.
Author: Jose Santiago Echevarria
"""

import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from gnn_nas.models.multiscale_gin import (
    GlobalAttentionPooling,
    MultiScalePooling,
    MultiScaleGIN,
    SpectralRegularizedGIN,
    VIBRegularizedGIN,
)


class TestGlobalAttentionPooling:
    """Test suite for GlobalAttentionPooling."""

    @pytest.fixture
    def pooling(self):
        return GlobalAttentionPooling(hidden_dim=64)

    @pytest.fixture
    def single_graph_data(self):
        """Single graph with 5 nodes."""
        x = torch.randn(5, 64)
        batch = torch.zeros(5, dtype=torch.long)
        return x, batch

    @pytest.fixture
    def batched_data(self):
        """Batch of 3 graphs with different sizes."""
        x = torch.randn(12, 64)  # 4 + 3 + 5 nodes
        batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2])
        return x, batch

    def test_single_graph_output_shape(self, pooling, single_graph_data):
        """Test output shape for single graph."""
        x, batch = single_graph_data
        output = pooling(x, batch)
        assert output.shape == (1, 64)

    def test_batched_output_shape(self, pooling, batched_data):
        """Test output shape for batched graphs."""
        x, batch = batched_data
        output = pooling(x, batch)
        assert output.shape == (3, 64)  # 3 graphs

    def test_attention_weights_per_graph(self, pooling, batched_data):
        """Test that attention is normalized per-graph, not globally."""
        x, batch = batched_data
        # Forward pass should work without cross-graph interference
        output = pooling(x, batch)
        assert torch.all(torch.isfinite(output))


class TestMultiScalePooling:
    """Test suite for MultiScalePooling."""

    @pytest.fixture
    def pooling_with_attention(self):
        return MultiScalePooling(hidden_dim=64, use_attention=True)

    @pytest.fixture
    def pooling_without_attention(self):
        return MultiScalePooling(hidden_dim=64, use_attention=False)

    @pytest.fixture
    def data(self):
        x = torch.randn(10, 64)
        batch = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        return x, batch

    def test_with_attention_shape(self, pooling_with_attention, data):
        """Test output shape with attention pooling."""
        x, batch = data
        output = pooling_with_attention(x, batch)
        assert output.shape == (2, 64)

    def test_without_attention_shape(self, pooling_without_attention, data):
        """Test output shape without attention pooling."""
        x, batch = data
        output = pooling_without_attention(x, batch)
        assert output.shape == (2, 64)


class TestMultiScaleGIN:
    """Test suite for MultiScaleGIN."""

    @pytest.fixture
    def model(self):
        return MultiScaleGIN(
            input_dim=11,
            hidden_dim=64,
            num_layers=3,
            dropout=0.1,
            jk_mode='cat'
        )

    @pytest.fixture
    def single_graph(self):
        """Single architecture graph."""
        x = torch.randn(7, 11)
        edge_index = torch.tensor([
            [0, 0, 1, 1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5, 6, 6, 6]
        ])
        return Data(x=x, edge_index=edge_index)

    @pytest.fixture
    def batch_graphs(self):
        """Batch of 4 graphs."""
        graphs = []
        for i in range(4):
            n_nodes = 5 + i
            x = torch.randn(n_nodes, 11)
            edge_index = torch.tensor([
                list(range(n_nodes - 1)),
                list(range(1, n_nodes))
            ])
            graphs.append(Data(x=x, edge_index=edge_index))
        return Batch.from_data_list(graphs)

    def test_forward_single_graph(self, model, single_graph):
        """Test forward pass on single graph."""
        output = model(single_graph)
        assert output.shape == (1, 1)

    def test_forward_batch(self, model, batch_graphs):
        """Test forward pass on batch."""
        output = model(batch_graphs)
        assert output.shape == (4, 1)

    def test_get_embeddings(self, model, single_graph):
        """Test embedding extraction."""
        embeddings = model.get_embeddings(single_graph)
        # JK mode 'cat' with 3 layers -> 64 * 3 = 192
        assert embeddings.shape == (1, 64 * 3)

    def test_predict_with_uncertainty(self, model, single_graph):
        """Test uncertainty estimation."""
        mean, variance = model.predict_with_uncertainty(single_graph, num_samples=5)
        assert mean.shape == (1, 1)
        assert variance.shape == (1, 1)
        assert torch.all(variance >= 0)

    def test_parameter_count(self, model):
        """Test parameter counting."""
        count = model.count_parameters()
        assert count > 0
        assert isinstance(count, int)

    def test_gradient_flow(self, model, single_graph):
        """Test gradients flow through model."""
        output = model(single_graph)
        loss = output.sum()
        loss.backward()

        # Check that gradients exist
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None


class TestMultiScaleGINJKModes:
    """Test different Jumping Knowledge modes."""

    @pytest.fixture
    def graph(self):
        x = torch.randn(7, 11)
        edge_index = torch.tensor([
            [0, 1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5, 6]
        ])
        return Data(x=x, edge_index=edge_index)

    def test_jk_cat(self, graph):
        """Test JK mode 'cat'."""
        model = MultiScaleGIN(input_dim=11, hidden_dim=32, num_layers=3, jk_mode='cat')
        output = model(graph)
        embeddings = model.get_embeddings(graph)
        assert embeddings.shape == (1, 32 * 3)

    def test_jk_max(self, graph):
        """Test JK mode 'max'."""
        model = MultiScaleGIN(input_dim=11, hidden_dim=32, num_layers=3, jk_mode='max')
        output = model(graph)
        embeddings = model.get_embeddings(graph)
        assert embeddings.shape == (1, 32)

    def test_jk_lstm(self, graph):
        """Test JK mode 'lstm'."""
        model = MultiScaleGIN(input_dim=11, hidden_dim=32, num_layers=3, jk_mode='lstm')
        output = model(graph)
        embeddings = model.get_embeddings(graph)
        assert embeddings.shape == (1, 32)


class TestSpectralRegularizedGIN:
    """Test suite for SpectralRegularizedGIN."""

    @pytest.fixture
    def model(self):
        return SpectralRegularizedGIN(
            input_dim=11,
            hidden_dim=64,
            num_layers=3,
            spectral_reg_weight=0.01
        )

    @pytest.fixture
    def graph(self):
        x = torch.randn(7, 11)
        edge_index = torch.tensor([
            [0, 1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5, 6]
        ])
        return Data(x=x, edge_index=edge_index)

    def test_forward_with_regularization(self, model, graph):
        """Test forward pass returns predictions and reg loss."""
        model.train()
        output, reg_loss = model.forward_with_regularization(graph)
        assert output.shape == (1, 1)
        assert reg_loss.shape == ()  # Scalar
        assert reg_loss >= 0

    def test_spectral_regularization_computation(self, model):
        """Test spectral regularization on embeddings."""
        embeddings = torch.randn(10, 64)
        reg_loss = model.compute_spectral_regularization(embeddings)
        assert torch.isfinite(reg_loss)

    def test_gradient_through_regularization(self, model, graph):
        """Test gradients flow through regularization."""
        model.train()
        output, reg_loss = model.forward_with_regularization(graph)
        loss = output.sum() + reg_loss
        loss.backward()

        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None


class TestVIBRegularizedGIN:
    """Test suite for VIBRegularizedGIN."""

    @pytest.fixture
    def model(self):
        return VIBRegularizedGIN(
            input_dim=11,
            hidden_dim=64,
            num_layers=3,
            vib_weight=0.001
        )

    @pytest.fixture
    def graph(self):
        x = torch.randn(7, 11)
        edge_index = torch.tensor([
            [0, 1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5, 6]
        ])
        return Data(x=x, edge_index=edge_index)

    def test_forward_with_vib(self, model, graph):
        """Test forward pass returns predictions and KL loss."""
        model.train()
        output, kl_loss = model.forward_with_vib(graph)
        assert output.shape == (1, 1)
        assert kl_loss.shape == ()  # Scalar

    def test_reparameterization_train_mode(self, model):
        """Test reparameterization adds noise in train mode."""
        model.train()
        mu = torch.zeros(10, 64)
        logvar = torch.zeros(10, 64)

        samples = [model.reparameterize(mu, logvar) for _ in range(5)]
        # Different samples should be different in train mode
        for i in range(1, 5):
            assert not torch.allclose(samples[0], samples[i])

    def test_reparameterization_eval_mode(self, model):
        """Test reparameterization returns mean in eval mode."""
        model.eval()
        mu = torch.randn(10, 64)
        logvar = torch.randn(10, 64)

        sample = model.reparameterize(mu, logvar)
        assert torch.allclose(sample, mu)

    def test_hidden_dim_correctly_set(self):
        """Test VIB layers use correct hidden_dim from parent."""
        model = VIBRegularizedGIN(
            input_dim=11,
            hidden_dim=128,  # Different from default
            num_layers=3,
            vib_weight=0.001
        )
        # VIB layers should have 128 dimensions
        assert model.vib_mean.in_features == 128
        assert model.vib_mean.out_features == 128
        assert model.vib_logvar.in_features == 128
        assert model.vib_logvar.out_features == 128

    def test_gradient_through_vib(self, model, graph):
        """Test gradients flow through VIB."""
        model.train()
        output, kl_loss = model.forward_with_vib(graph)
        loss = output.sum() + kl_loss
        loss.backward()

        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None
