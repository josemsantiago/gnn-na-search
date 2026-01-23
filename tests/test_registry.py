"""
Tests for model and loss registries.

Tests the factory pattern implementations for models and losses.

Author: Jose Santiago Echevarria
"""

import pytest
import torch
import torch.nn as nn

from gnn_nas.models.registry import (
    ModelRegistry,
    create_model,
    list_available_models,
)
from gnn_nas.training.loss_registry import (
    LossRegistry,
    LossOutput,
    BaseLoss,
    create_loss,
    list_available_losses,
    get_recommended_loss,
)
from gnn_nas.exceptions import ModelConfigurationError


class TestModelRegistry:
    """Tests for ModelRegistry."""

    def test_list_models(self):
        """Test listing available models."""
        models = list_available_models()
        assert isinstance(models, list)
        assert 'gin' in models
        assert 'gat' in models
        assert 'gcn' in models

    def test_create_gin_model(self):
        """Test creating GIN model via registry."""
        model = create_model(
            'gin',
            input_dim=11,
            hidden_dim=64,
            output_dim=1,
            num_layers=3,
        )

        assert model is not None
        assert hasattr(model, 'forward')
        assert model.count_parameters() > 0

    def test_create_gat_model(self):
        """Test creating GAT model via registry."""
        model = create_model(
            'gat',
            input_dim=11,
            hidden_dim=64,
            output_dim=1,
            num_layers=3,
            num_heads=4,
        )

        assert model is not None
        assert hasattr(model, 'forward')

    def test_create_gcn_model(self):
        """Test creating GCN model via registry."""
        model = create_model(
            'gcn',
            input_dim=11,
            hidden_dim=64,
            output_dim=1,
            num_layers=3,
        )

        assert model is not None
        assert hasattr(model, 'forward')

    def test_case_insensitive(self):
        """Test that model names are case-insensitive."""
        model1 = create_model('GIN', input_dim=11)
        model2 = create_model('gin', input_dim=11)
        model3 = create_model('Gin', input_dim=11)

        assert type(model1).__name__ == type(model2).__name__ == type(model3).__name__

    def test_invalid_model_raises_error(self):
        """Test that invalid model name raises appropriate error."""
        with pytest.raises(ModelConfigurationError) as exc_info:
            create_model('invalid_model', input_dim=11)

        assert 'invalid_model' in str(exc_info.value).lower()
        assert exc_info.value.valid_values is not None

    def test_get_model_class(self):
        """Test getting model class without instantiation."""
        gin_class = ModelRegistry.get_class('gin')
        assert gin_class is not None
        assert issubclass(gin_class, nn.Module)

    def test_get_default_config(self):
        """Test getting default configuration."""
        config = ModelRegistry.get_default_config('gin')
        assert isinstance(config, dict)
        assert 'hidden_dim' in config
        assert 'num_layers' in config

    def test_get_description(self):
        """Test getting model description."""
        desc = ModelRegistry.get_description('gin')
        assert isinstance(desc, str)
        assert len(desc) > 0
        assert 'isomorphism' in desc.lower() or 'GIN' in desc

    def test_get_info(self):
        """Test getting all model info."""
        info = ModelRegistry.get_info()
        assert isinstance(info, dict)
        assert 'gin' in info
        assert 'class' in info['gin']
        assert 'description' in info['gin']

    def test_model_forward_pass(self):
        """Test that created models can perform forward pass."""
        from torch_geometric.data import Data

        # Create simple graph
        x = torch.randn(5, 11)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
        data = Data(x=x, edge_index=edge_index)

        for model_name in ['gin', 'gat', 'gcn']:
            model = create_model(model_name, input_dim=11, hidden_dim=32, num_layers=2)
            model.eval()

            output = model(data)
            assert output.shape == (1,)


class TestLossRegistry:
    """Tests for LossRegistry."""

    def test_list_losses(self):
        """Test listing available losses."""
        losses = list_available_losses()
        assert isinstance(losses, list)
        assert 'mse' in losses
        assert 'weighted_mse' in losses
        assert 'listmle' in losses

    def test_create_mse_loss(self):
        """Test creating MSE loss."""
        loss_fn = create_loss('mse')
        assert loss_fn is not None

        # Test forward pass
        pred = torch.randn(10)
        target = torch.randn(10)
        result = loss_fn(pred, target)

        if isinstance(result, LossOutput):
            assert result.loss.requires_grad
            assert 'mse' in result.components
        else:
            assert result.requires_grad

    def test_create_weighted_mse(self):
        """Test creating weighted MSE loss."""
        loss_fn = create_loss('weighted_mse', weighting='exp_gt')
        assert loss_fn is not None

        pred = torch.randn(10)
        target = torch.randn(10)
        result = loss_fn(pred, target)

        if isinstance(result, LossOutput):
            assert result.loss.requires_grad

    def test_create_listmle(self):
        """Test creating ListMLE loss."""
        loss_fn = create_loss('listmle')

        pred = torch.randn(10)
        target = torch.randn(10)
        result = loss_fn(pred, target)

        if isinstance(result, LossOutput):
            assert result.loss.requires_grad

    def test_create_unified_loss(self):
        """Test creating unified multi-objective loss."""
        loss_fn = create_loss(
            'unified',
            mse_weight=0.4,
            ranking_weight=0.4,
        )

        pred = torch.randn(10)
        target = torch.randn(10)
        result = loss_fn(pred, target)

        if isinstance(result, LossOutput):
            assert 'mse' in result.components
            assert 'listmle' in result.components

    def test_return_components_flag(self):
        """Test return_components flag behavior."""
        # With components
        loss_with = create_loss('mse', return_components=True)
        result_with = loss_with(torch.randn(10), torch.randn(10))
        assert isinstance(result_with, LossOutput)

        # Without components
        loss_without = create_loss('mse', return_components=False)
        result_without = loss_without(torch.randn(10), torch.randn(10))
        assert isinstance(result_without, torch.Tensor)

    def test_loss_gradient_flow(self):
        """Test that gradients flow through losses."""
        pred = torch.randn(10, requires_grad=True)
        target = torch.randn(10)

        for loss_name in ['mse', 'mae', 'weighted_mse', 'listmle']:
            loss_fn = create_loss(loss_name, return_components=False)
            loss = loss_fn(pred, target)
            loss.backward()
            assert pred.grad is not None
            pred.grad.zero_()

    def test_invalid_loss_raises_error(self):
        """Test that invalid loss name raises error."""
        with pytest.raises(ModelConfigurationError):
            create_loss('invalid_loss')

    def test_get_recommendations(self):
        """Test loss recommendations."""
        recs = LossRegistry.get_recommendations(task='ranking', model='gin')
        assert isinstance(recs, list)

        if len(recs) > 0:
            assert 'name' in recs[0]
            assert 'score' in recs[0]
            assert 'reasons' in recs[0]

    def test_get_recommended_loss(self):
        """Test convenience function for recommended loss."""
        loss_name = get_recommended_loss(task='ranking', model='gin')
        assert isinstance(loss_name, str)
        assert loss_name in list_available_losses()

    def test_loss_get_config(self):
        """Test getting loss configuration."""
        loss_fn = create_loss('weighted_mse', weighting='exp_gt', temperature=0.5)
        config = loss_fn.get_config()

        assert isinstance(config, dict)
        assert 'weighting' in config
        assert config['weighting'] == 'exp_gt'


class TestCustomRegistration:
    """Tests for custom model/loss registration."""

    def test_register_custom_model(self):
        """Test registering a custom model."""
        from gnn_nas.models.base import BaseGNNPredictor

        @ModelRegistry.register('test_model', description='Test model')
        class TestModel(BaseGNNPredictor):
            def __init__(self, input_dim=11, **kwargs):
                super().__init__(input_dim=input_dim, **kwargs)
                self.linear = nn.Linear(input_dim, 1)

            def forward(self, data):
                return self.linear(data.x.mean(dim=0, keepdim=True))

        # Verify registration
        assert 'test_model' in ModelRegistry.list_models()

        # Create instance
        model = create_model('test_model', input_dim=11)
        assert model is not None

        # Clean up
        del ModelRegistry._registry['test_model']

    def test_registry_clear(self):
        """Test clearing registries."""
        # Note: Don't actually clear in production tests
        # This just tests that the method exists
        assert hasattr(ModelRegistry, 'clear')
        assert hasattr(LossRegistry, 'clear')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
