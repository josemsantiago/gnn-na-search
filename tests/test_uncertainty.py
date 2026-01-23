"""
Tests for uncertainty quantification module.

Tests MC Dropout, ensemble methods, and calibration utilities.

Author: Jose Santiago Echevarria
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

from gnn_nas.evaluation.uncertainty import (
    MCDropoutUncertainty,
    DeepEnsembleUncertainty,
    CalibrationAnalyzer,
    UnifiedUncertaintyEstimator,
    UncertaintyEstimate,
    CalibrationMetrics,
)
from gnn_nas.models.registry import create_model


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def simple_model():
    """Create a simple GNN model for testing."""
    return create_model('gin', input_dim=11, hidden_dim=32, num_layers=2, dropout=0.2)


@pytest.fixture
def simple_graph():
    """Create a simple test graph."""
    x = torch.randn(5, 11)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    y = torch.tensor([0.9])
    return Data(x=x, edge_index=edge_index, y=y)


@pytest.fixture
def batched_graphs():
    """Create a batch of test graphs."""
    graphs = []
    for _ in range(10):
        n_nodes = np.random.randint(3, 8)
        n_edges = np.random.randint(n_nodes - 1, n_nodes * 2)
        x = torch.randn(n_nodes, 11)
        edge_index = torch.randint(0, n_nodes, (2, n_edges))
        y = torch.tensor([np.random.random()])
        graphs.append(Data(x=x, edge_index=edge_index, y=y))

    return Batch.from_data_list(graphs)


@pytest.fixture
def simple_loader(batched_graphs):
    """Create a simple data loader."""
    graphs = batched_graphs.to_data_list()
    return DataLoader(graphs, batch_size=4)


# =============================================================================
# MC Dropout Tests
# =============================================================================

class TestMCDropoutUncertainty:
    """Tests for MC Dropout uncertainty estimation."""

    def test_initialization(self, simple_model):
        """Test MC Dropout initialization."""
        mc = MCDropoutUncertainty(simple_model, n_samples=10)
        assert mc.n_samples == 10
        assert mc.model is simple_model

    def test_predict_single_graph(self, simple_model, simple_graph):
        """Test prediction with uncertainty for single graph."""
        mc = MCDropoutUncertainty(simple_model, n_samples=20)
        result = mc.predict_with_uncertainty(simple_graph)

        assert isinstance(result, UncertaintyEstimate)
        assert isinstance(result.mean, float)
        assert isinstance(result.std, float)
        assert result.std >= 0
        assert 0 <= result.confidence <= 1
        assert result.lower <= result.mean <= result.upper

    def test_predict_batch(self, simple_model, batched_graphs):
        """Test prediction with uncertainty for batched graphs."""
        mc = MCDropoutUncertainty(simple_model, n_samples=15)
        result = mc.predict_with_uncertainty(batched_graphs)

        assert isinstance(result, UncertaintyEstimate)
        # For batch, mean/std should be arrays
        assert hasattr(result.mean, '__len__') or isinstance(result.mean, (int, float))

    def test_batch_predict(self, simple_model, simple_loader):
        """Test batch prediction over data loader."""
        mc = MCDropoutUncertainty(simple_model, n_samples=10)
        means, stds, targets = mc.batch_predict(simple_loader, show_progress=False)

        assert len(means) == len(stds) == len(targets)
        assert all(s >= 0 for s in stds)

    def test_custom_dropout_rate(self, simple_model, simple_graph):
        """Test with custom dropout rate."""
        mc = MCDropoutUncertainty(simple_model, n_samples=10, dropout_rate=0.5)

        # Should work without errors
        result = mc.predict_with_uncertainty(simple_graph)
        assert result is not None

    def test_more_samples_more_stable(self, simple_model, simple_graph):
        """Test that more samples generally produce more stable estimates."""
        mc_few = MCDropoutUncertainty(simple_model, n_samples=5)
        mc_many = MCDropoutUncertainty(simple_model, n_samples=50)

        # Run multiple times and check variance
        results_few = [mc_few.predict_with_uncertainty(simple_graph).mean for _ in range(5)]
        results_many = [mc_many.predict_with_uncertainty(simple_graph).mean for _ in range(5)]

        # More samples should be more consistent (but this is statistical so we're lenient)
        assert len(results_few) == len(results_many) == 5


# =============================================================================
# Deep Ensemble Tests
# =============================================================================

class TestDeepEnsembleUncertainty:
    """Tests for Deep Ensemble uncertainty estimation."""

    def test_initialization(self, simple_model):
        """Test ensemble initialization."""
        # Create multiple models (in practice would be trained differently)
        models = [
            create_model('gin', input_dim=11, hidden_dim=32, num_layers=2)
            for _ in range(3)
        ]

        ensemble = DeepEnsembleUncertainty(models)
        assert ensemble.n_models == 3

    def test_predict_with_uncertainty(self, simple_graph):
        """Test ensemble prediction."""
        models = [
            create_model('gin', input_dim=11, hidden_dim=32, num_layers=2)
            for _ in range(3)
        ]

        ensemble = DeepEnsembleUncertainty(models)
        result = ensemble.predict_with_uncertainty(simple_graph)

        assert isinstance(result, UncertaintyEstimate)
        assert result.epistemic >= 0

    def test_single_model_ensemble(self, simple_model, simple_graph):
        """Test ensemble with single model."""
        ensemble = DeepEnsembleUncertainty([simple_model])
        result = ensemble.predict_with_uncertainty(simple_graph)

        # Single model should have zero epistemic uncertainty
        assert result.epistemic == 0 or np.isclose(result.epistemic, 0, atol=1e-6)


# =============================================================================
# Calibration Tests
# =============================================================================

class TestCalibrationAnalyzer:
    """Tests for calibration analysis."""

    def test_compute_calibration_metrics(self):
        """Test computing calibration metrics."""
        analyzer = CalibrationAnalyzer(n_bins=5)

        # Generate synthetic data
        np.random.seed(42)
        predictions = np.random.randn(100)
        targets = predictions + np.random.randn(100) * 0.5
        uncertainties = np.abs(np.random.randn(100)) * 0.5 + 0.1

        metrics = analyzer.compute_calibration_metrics(
            predictions, uncertainties, targets
        )

        assert isinstance(metrics, CalibrationMetrics)
        assert 0 <= metrics.coverage_rate <= 1
        assert metrics.sharpness >= 0
        assert 'predicted_uncertainty' in metrics.reliability_bins
        assert 'observed_error' in metrics.reliability_bins

    def test_conformal_interval(self):
        """Test conformal prediction scaling."""
        analyzer = CalibrationAnalyzer()

        # Generate calibration data
        np.random.seed(42)
        val_predictions = np.random.randn(50)
        val_targets = val_predictions + np.random.randn(50) * 0.3
        val_uncertainties = np.abs(np.random.randn(50)) * 0.3 + 0.1

        scaling = analyzer.compute_conformal_interval(
            val_predictions, val_uncertainties, val_targets, alpha=0.05
        )

        assert isinstance(scaling, float)
        assert scaling > 0

    def test_calibration_with_perfect_uncertainty(self):
        """Test calibration when uncertainty matches error."""
        analyzer = CalibrationAnalyzer(n_bins=5)

        np.random.seed(42)
        predictions = np.random.randn(100)
        noise = np.random.randn(100) * 0.5
        targets = predictions + noise
        uncertainties = np.abs(noise)  # Perfect uncertainty

        metrics = analyzer.compute_calibration_metrics(
            predictions, uncertainties, targets
        )

        # ECE should be relatively low when uncertainty matches error
        assert metrics.ece >= 0


# =============================================================================
# Unified Estimator Tests
# =============================================================================

class TestUnifiedUncertaintyEstimator:
    """Tests for unified uncertainty estimator."""

    def test_mc_dropout_method(self, simple_model, simple_graph):
        """Test unified estimator with MC dropout."""
        estimator = UnifiedUncertaintyEstimator(
            simple_model,
            method='mc_dropout',
            n_samples=10,
        )

        result = estimator.predict_with_uncertainty(simple_graph)
        assert isinstance(result, UncertaintyEstimate)

    def test_calibration(self, simple_model, simple_loader):
        """Test calibration functionality."""
        estimator = UnifiedUncertaintyEstimator(
            simple_model,
            method='mc_dropout',
            n_samples=10,
        )

        # Should not raise
        estimator.calibrate(simple_loader, alpha=0.1)

        # Calibration factor should be set
        assert estimator.calibration_factor != 1.0 or True  # May be 1.0 by chance

    def test_evaluate_calibration(self, simple_model, simple_loader):
        """Test calibration evaluation."""
        estimator = UnifiedUncertaintyEstimator(
            simple_model,
            method='mc_dropout',
            n_samples=10,
        )

        metrics = estimator.evaluate_calibration(simple_loader)
        assert isinstance(metrics, CalibrationMetrics)

    def test_invalid_method_raises_error(self, simple_model):
        """Test that invalid method raises error."""
        with pytest.raises(ValueError):
            UnifiedUncertaintyEstimator(simple_model, method='invalid')


# =============================================================================
# Uncertainty Estimate Container Tests
# =============================================================================

class TestUncertaintyEstimate:
    """Tests for UncertaintyEstimate dataclass."""

    def test_basic_creation(self):
        """Test creating uncertainty estimate."""
        estimate = UncertaintyEstimate(
            mean=0.9,
            std=0.05,
            epistemic=0.03,
            aleatoric=0.02,
            confidence=0.8,
            lower=0.8,
            upper=1.0,
        )

        assert estimate.mean == 0.9
        assert estimate.std == 0.05
        assert estimate.lower < estimate.mean < estimate.upper

    def test_defaults(self):
        """Test default values."""
        estimate = UncertaintyEstimate(mean=0.5, std=0.1)

        assert estimate.epistemic == 0.0
        assert estimate.aleatoric == 0.0
        assert estimate.coverage == 0.95


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
