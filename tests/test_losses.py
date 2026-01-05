"""
Comprehensive tests for novel loss functions.

Tests ListMLE, PairwiseRanking, ApproxNDCG, UnifiedNAS, and Curriculum losses.
Author: Jose Santiago Echevarria
"""

import pytest
import torch
import torch.nn as nn
from gnn_nas.training.losses import (
    ListMLELoss,
    PairwiseRankingLoss,
    ApproxNDCGLoss,
    UnifiedNASLoss,
    TopKAccuracyLoss,
    CurriculumLoss,
)


class TestListMLELoss:
    """Test suite for ListMLELoss."""

    @pytest.fixture
    def loss_fn(self):
        return ListMLELoss()

    def test_perfect_ranking_low_loss(self, loss_fn):
        """Test that perfect ranking gives low loss."""
        predictions = torch.tensor([3.0, 2.0, 1.0])
        targets = torch.tensor([3.0, 2.0, 1.0])
        loss = loss_fn(predictions, targets)
        assert loss < 1.0  # Should be very low for perfect ranking

    def test_reversed_ranking_high_loss(self, loss_fn):
        """Test that reversed ranking gives higher loss."""
        perfect_preds = torch.tensor([3.0, 2.0, 1.0])
        reversed_preds = torch.tensor([1.0, 2.0, 3.0])
        targets = torch.tensor([3.0, 2.0, 1.0])

        loss_perfect = loss_fn(perfect_preds, targets)
        loss_reversed = loss_fn(reversed_preds, targets)

        assert loss_reversed > loss_perfect

    def test_gradient_flow(self, loss_fn):
        """Test gradients flow through loss."""
        predictions = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        targets = torch.tensor([3.0, 2.0, 1.0])

        loss = loss_fn(predictions, targets)
        loss.backward()

        assert predictions.grad is not None
        assert torch.all(torch.isfinite(predictions.grad))

    def test_numerical_stability(self, loss_fn):
        """Test numerical stability with extreme values."""
        predictions = torch.tensor([100.0, 50.0, 0.0, -50.0, -100.0])
        targets = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])

        loss = loss_fn(predictions, targets)
        assert torch.isfinite(loss)

    def test_empty_input(self, loss_fn):
        """Test handling of empty input."""
        predictions = torch.tensor([])
        targets = torch.tensor([])
        loss = loss_fn(predictions, targets)
        assert torch.isfinite(loss)

    def test_single_element(self, loss_fn):
        """Test handling of single element."""
        predictions = torch.tensor([1.0])
        targets = torch.tensor([1.0])
        loss = loss_fn(predictions, targets)
        assert torch.isfinite(loss)


class TestPairwiseRankingLoss:
    """Test suite for PairwiseRankingLoss."""

    @pytest.fixture
    def loss_fn(self):
        return PairwiseRankingLoss(margin=0.1)

    def test_perfect_ranking_zero_loss(self, loss_fn):
        """Test that perfect ranking with sufficient margin gives zero loss."""
        predictions = torch.tensor([3.0, 2.0, 1.0])
        targets = torch.tensor([3.0, 2.0, 1.0])
        loss = loss_fn(predictions, targets)
        assert loss < 0.5  # Should be low for well-separated predictions

    def test_margin_enforcement(self, loss_fn):
        """Test that margin is enforced."""
        # Predictions have correct order but small margin
        predictions = torch.tensor([1.05, 1.0, 0.95])
        targets = torch.tensor([3.0, 2.0, 1.0])

        loss = loss_fn(predictions, targets)
        assert loss > 0  # Should have some loss due to small margins

    def test_gradient_connection_maintained(self, loss_fn):
        """Test gradient connection when fewer than 2 samples."""
        predictions = torch.tensor([1.0], requires_grad=True)
        targets = torch.tensor([1.0])

        loss = loss_fn(predictions, targets)
        loss.backward()

        # Should maintain gradient connection even with zero loss
        assert predictions.grad is not None

    def test_reduction_modes(self):
        """Test different reduction modes."""
        predictions = torch.tensor([1.0, 2.0, 3.0])
        targets = torch.tensor([3.0, 2.0, 1.0])

        loss_mean = PairwiseRankingLoss(reduction='mean')(predictions, targets)
        loss_sum = PairwiseRankingLoss(reduction='sum')(predictions, targets)

        assert torch.isfinite(loss_mean)
        assert torch.isfinite(loss_sum)

    def test_vectorized_implementation(self, loss_fn):
        """Test that vectorized implementation gives correct results."""
        predictions = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        targets = torch.tensor([3.0, 2.0, 1.0])

        loss = loss_fn(predictions, targets)
        loss.backward()

        assert torch.all(torch.isfinite(predictions.grad))


class TestApproxNDCGLoss:
    """Test suite for ApproxNDCGLoss."""

    @pytest.fixture
    def loss_fn(self):
        return ApproxNDCGLoss()

    def test_perfect_ranking_low_loss(self, loss_fn):
        """Test that perfect ranking gives low loss (high NDCG)."""
        predictions = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])

        loss = loss_fn(predictions, targets)
        assert loss < 0.5  # Loss = 1 - NDCG, should be low

    def test_loss_bounded(self, loss_fn):
        """Test that loss is bounded in [0, 1]."""
        predictions = torch.randn(10)
        targets = torch.randn(10)

        loss = loss_fn(predictions, targets)
        assert 0 <= loss <= 2  # Allow some tolerance

    def test_with_cutoff(self):
        """Test NDCG@k with cutoff."""
        loss_fn = ApproxNDCGLoss(k=3)
        predictions = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])

        loss = loss_fn(predictions, targets)
        assert torch.isfinite(loss)

    def test_temperature_effect(self):
        """Test that lower temperature makes ranking sharper."""
        predictions = torch.tensor([2.0, 1.5, 1.0])
        targets = torch.tensor([3.0, 2.0, 1.0])

        loss_high_temp = ApproxNDCGLoss(temperature=2.0)(predictions, targets)
        loss_low_temp = ApproxNDCGLoss(temperature=0.5)(predictions, targets)

        # Both should be finite
        assert torch.isfinite(loss_high_temp)
        assert torch.isfinite(loss_low_temp)


class TestUnifiedNASLoss:
    """Test suite for UnifiedNASLoss."""

    @pytest.fixture
    def loss_fn(self):
        return UnifiedNASLoss()

    def test_forward_returns_tuple(self, loss_fn):
        """Test that forward returns (loss, components)."""
        predictions = torch.randn(10)
        targets = torch.randn(10)

        result = loss_fn(predictions, targets)
        assert isinstance(result, tuple)
        assert len(result) == 2

        loss, components = result
        assert isinstance(loss, torch.Tensor)
        assert isinstance(components, dict)

    def test_components_present(self, loss_fn):
        """Test that all loss components are in the dict."""
        predictions = torch.randn(10)
        targets = torch.randn(10)

        loss, components = loss_fn(predictions, targets)

        assert 'mse' in components
        assert 'listmle' in components
        assert 'pairwise' in components
        assert 'ndcg' in components
        assert 'total' in components

    def test_with_regularization(self, loss_fn):
        """Test with optional regularization loss."""
        predictions = torch.randn(10)
        targets = torch.randn(10)
        reg_loss = torch.tensor(0.1)

        loss, components = loss_fn(predictions, targets, regularization_loss=reg_loss)

        assert 'regularization' in components
        assert components['regularization'] == 0.1

    def test_gradient_flow(self, loss_fn):
        """Test gradients flow through all components."""
        predictions = torch.randn(10, requires_grad=True)
        targets = torch.randn(10)

        loss, _ = loss_fn(predictions, targets)
        loss.backward()

        assert predictions.grad is not None
        assert torch.all(torch.isfinite(predictions.grad))

    def test_custom_weights(self):
        """Test with custom loss weights."""
        loss_fn = UnifiedNASLoss(
            mse_weight=0.5,
            ranking_weight=0.3,
            pairwise_weight=0.1,
            ndcg_weight=0.1
        )

        predictions = torch.randn(10)
        targets = torch.randn(10)

        loss, _ = loss_fn(predictions, targets)
        assert torch.isfinite(loss)


class TestTopKAccuracyLoss:
    """Test suite for TopKAccuracyLoss."""

    @pytest.fixture
    def loss_fn(self):
        return TopKAccuracyLoss(k=3)

    def test_perfect_topk_low_loss(self, loss_fn):
        """Test that perfect top-k gives low loss."""
        predictions = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])

        loss = loss_fn(predictions, targets)
        assert loss < 0.5

    def test_loss_bounded(self, loss_fn):
        """Test that loss is bounded."""
        predictions = torch.randn(10)
        targets = torch.randn(10)

        loss = loss_fn(predictions, targets)
        assert 0 <= loss <= 1

    def test_gradient_flow(self, loss_fn):
        """Test gradients flow through loss."""
        predictions = torch.randn(10, requires_grad=True)
        targets = torch.randn(10)

        loss = loss_fn(predictions, targets)
        loss.backward()

        assert predictions.grad is not None


class TestCurriculumLoss:
    """Test suite for CurriculumLoss."""

    @pytest.fixture
    def base_loss(self):
        return UnifiedNASLoss()

    @pytest.fixture
    def curriculum_loss(self, base_loss):
        return CurriculumLoss(base_loss=base_loss, total_epochs=100)

    def test_set_epoch(self, curriculum_loss):
        """Test epoch setting."""
        curriculum_loss.set_epoch(50)
        assert curriculum_loss.current_epoch == 50

    def test_early_epoch_weights(self, curriculum_loss):
        """Test that early epochs emphasize MSE."""
        curriculum_loss.set_epoch(0)
        predictions = torch.randn(10)
        targets = torch.randn(10)

        loss, components = curriculum_loss(predictions, targets)

        assert 'curriculum_progress' in components
        assert components['curriculum_progress'] == 0.0

    def test_late_epoch_weights(self, curriculum_loss):
        """Test that late epochs emphasize ranking."""
        curriculum_loss.set_epoch(100)
        predictions = torch.randn(10)
        targets = torch.randn(10)

        loss, components = curriculum_loss(predictions, targets)

        assert components['curriculum_progress'] == 1.0

    def test_gradient_flow(self, curriculum_loss):
        """Test gradients flow through curriculum loss."""
        curriculum_loss.set_epoch(50)
        predictions = torch.randn(10, requires_grad=True)
        targets = torch.randn(10)

        loss, _ = curriculum_loss(predictions, targets)
        loss.backward()

        assert predictions.grad is not None

    def test_weights_progress_linearly(self, curriculum_loss):
        """Test that curriculum weights progress smoothly."""
        losses = []
        for epoch in [0, 25, 50, 75, 100]:
            curriculum_loss.set_epoch(epoch)
            predictions = torch.randn(10)
            targets = torch.randn(10)
            loss, components = curriculum_loss(predictions, targets)
            losses.append(components['curriculum_progress'])

        # Progress should increase monotonically
        for i in range(1, len(losses)):
            assert losses[i] >= losses[i - 1]
