"""
Tests for evaluation metrics.

Validates statistical correctness of correlation metrics and ranking measures.
"""

import numpy as np
import torch
import pytest
from scipy.stats import spearmanr, kendalltau, pearsonr

from gnn_nas.training.metrics import (
    compute_metrics,
    top_k_accuracy,
    RankCorrelation,
    mean_reciprocal_rank
)


class TestCorrelationMetrics:
    """Test correlation coefficient computations."""

    def test_perfect_correlation(self):
        """Test perfect positive correlation."""
        predictions = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        corr, _ = RankCorrelation.spearman(predictions, targets)
        assert np.isclose(corr, 1.0)

        corr, _ = RankCorrelation.pearson(predictions, targets)
        assert np.isclose(corr, 1.0)

        corr, _ = RankCorrelation.kendall(predictions, targets)
        assert np.isclose(corr, 1.0)

    def test_perfect_negative_correlation(self):
        """Test perfect negative correlation."""
        predictions = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        corr, _ = RankCorrelation.spearman(predictions, targets)
        assert np.isclose(corr, -1.0)

        corr, _ = RankCorrelation.pearson(predictions, targets)
        assert np.isclose(corr, -1.0, atol=1e-6)

        corr, _ = RankCorrelation.kendall(predictions, targets)
        assert np.isclose(corr, -1.0)

    def test_no_correlation(self):
        """Test uncorrelated data."""
        np.random.seed(42)
        predictions = np.random.randn(100)
        targets = np.random.randn(100)

        corr, _ = RankCorrelation.spearman(predictions, targets)
        # Should be close to 0 (not exactly due to randomness)
        assert abs(corr) < 0.3  # Loose bound for random data

    def test_spearman_vs_scipy(self):
        """Test Spearman correlation matches scipy."""
        np.random.seed(42)
        predictions = np.random.randn(50)
        targets = np.random.randn(50)

        our_corr, our_p = RankCorrelation.spearman(predictions, targets)
        scipy_corr, scipy_p = spearmanr(predictions, targets)

        assert np.isclose(our_corr, scipy_corr)
        assert np.isclose(our_p, scipy_p)

    def test_kendall_vs_scipy(self):
        """Test Kendall correlation matches scipy."""
        np.random.seed(42)
        predictions = np.random.randn(30)
        targets = np.random.randn(30)

        our_corr, our_p = RankCorrelation.kendall(predictions, targets)
        scipy_corr, scipy_p = kendalltau(predictions, targets)

        assert np.isclose(our_corr, scipy_corr)
        assert np.isclose(our_p, scipy_p, rtol=0.1)

    def test_pearson_vs_scipy(self):
        """Test Pearson correlation matches scipy."""
        np.random.seed(42)
        predictions = np.random.randn(50)
        targets = np.random.randn(50)

        our_corr, our_p = RankCorrelation.pearson(predictions, targets)
        scipy_corr, scipy_p = pearsonr(predictions, targets)

        assert np.isclose(our_corr, scipy_corr)
        assert np.isclose(our_p, scipy_p)

    def test_torch_tensor_input(self):
        """Test that torch tensors are handled correctly."""
        predictions = torch.randn(50)
        targets = torch.randn(50)

        # Should not raise errors
        corr, p = RankCorrelation.spearman(predictions, targets)
        assert isinstance(corr, float)
        assert isinstance(p, float)


class TestTopKAccuracy:
    """Test top-k accuracy computation."""

    def test_perfect_top_k(self):
        """Test perfect top-k accuracy."""
        predictions = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        for k in [1, 2, 3, 5]:
            acc = top_k_accuracy(predictions, targets, k)
            assert acc == 1.0

    def test_zero_top_k(self):
        """Test zero top-k accuracy."""
        predictions = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        targets = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        # Top-1 should be 0 (worst is predicted as best)
        acc = top_k_accuracy(predictions, targets, k=1)
        assert acc == 0.0

    def test_partial_top_k(self):
        """Test partial overlap in top-k."""
        # Predictions: top-3 are [3, 4, 5] (indices 2, 3, 4)
        # Targets: top-3 are [5, 1, 2] (indices 4, 0, 1)
        # Overlap: only index 4, so 1/3
        predictions = np.array([0.1, 0.2, 0.8, 0.9, 1.0])
        targets = np.array([0.9, 0.85, 0.3, 0.4, 1.0])

        acc = top_k_accuracy(predictions, targets, k=3)
        # Should have some overlap
        assert 0.0 <= acc <= 1.0

    def test_top_k_with_different_k(self):
        """Test top-k for different k values."""
        np.random.seed(42)
        predictions = np.random.randn(100)
        targets = np.random.randn(100)

        accs = []
        for k in [5, 10, 20, 50]:
            acc = top_k_accuracy(predictions, targets, k)
            accs.append(acc)
            # Accuracy should be in [0, 1]
            assert 0.0 <= acc <= 1.0

    def test_top_k_boundary(self):
        """Test top-k with k equal to array size."""
        predictions = np.array([1.0, 2.0, 3.0])
        targets = np.array([3.0, 2.0, 1.0])

        # When k equals size, accuracy should be 1.0
        acc = top_k_accuracy(predictions, targets, k=3)
        assert acc == 1.0


class TestMeanReciprocalRank:
    """Test mean reciprocal rank computation."""

    def test_mrr_perfect_ranking(self):
        """Test MRR with perfect ranking."""
        predictions = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        mrr = mean_reciprocal_rank(predictions, targets, k=3)
        # True top-3 indices are [0,1,2] at predicted ranks [1,2,3]
        # RR = [1/1, 1/2, 1/3], MRR = 11/18 ≈ 0.611
        assert np.isclose(mrr, 11.0 / 18.0, atol=1e-6)

    def test_mrr_reversed_ranking(self):
        """Test MRR with completely reversed ranking."""
        predictions = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        targets = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        mrr = mean_reciprocal_rank(predictions, targets, k=5)
        # Worst case: true top-5 are at bottom of prediction
        # RR values will be low
        assert 0.0 <= mrr <= 1.0

    def test_mrr_monotonicity(self):
        """Test that MRR is between 0 and 1."""
        np.random.seed(42)
        for _ in range(10):
            predictions = np.random.randn(50)
            targets = np.random.randn(50)

            mrr = mean_reciprocal_rank(predictions, targets, k=10)
            assert 0.0 <= mrr <= 1.0


class TestComprehensiveMetrics:
    """Test the comprehensive metrics computation function."""

    def test_compute_metrics_output(self):
        """Test that compute_metrics returns all expected metrics."""
        predictions = np.random.randn(100)
        targets = np.random.randn(100)

        metrics = compute_metrics(predictions, targets, prefix='test_')

        # Check all expected metrics are present
        expected_keys = [
            'test_mse', 'test_rmse', 'test_mae', 'test_r2',
            'test_pearson', 'test_spearman', 'test_kendall_tau',
        ]

        for key in expected_keys:
            assert key in metrics
            assert isinstance(metrics[key], (int, float))
            assert not np.isnan(metrics[key])

    def test_compute_metrics_top_k(self):
        """Test that top-k metrics are computed."""
        predictions = np.random.randn(100)
        targets = np.random.randn(100)

        metrics = compute_metrics(predictions, targets)

        # Should have top-k accuracy for k in [1, 5, 10, 20, 50]
        for k in [1, 5, 10, 20, 50]:
            key = f'top{k}_acc'
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0

    def test_compute_metrics_with_torch(self):
        """Test compute_metrics with torch tensors."""
        predictions = torch.randn(50)
        targets = torch.randn(50)

        metrics = compute_metrics(predictions, targets)

        # Should work without errors
        assert 'mse' in metrics
        assert 'spearman' in metrics

    def test_metrics_mathematical_properties(self):
        """Test mathematical properties of metrics."""
        # Perfect prediction
        predictions = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        targets = predictions.copy()

        metrics = compute_metrics(predictions, targets)

        # Perfect prediction should have:
        # - MSE/MAE/RMSE = 0
        # - R² = 1
        # - Correlations = 1
        assert np.isclose(metrics['mse'], 0.0, atol=1e-10)
        assert np.isclose(metrics['mae'], 0.0, atol=1e-10)
        assert np.isclose(metrics['r2'], 1.0, atol=1e-6)
        assert np.isclose(metrics['pearson'], 1.0, atol=1e-6)
        assert np.isclose(metrics['spearman'], 1.0, atol=1e-6)

    def test_prefix_handling(self):
        """Test that prefix is correctly applied."""
        predictions = np.random.randn(50)
        targets = np.random.randn(50)

        metrics = compute_metrics(predictions, targets, prefix='train_')

        # All keys should have prefix
        for key in metrics.keys():
            assert key.startswith('train_')


class TestNDCG:
    """Test Normalized Discounted Cumulative Gain."""

    def test_ndcg_perfect(self):
        """Test NDCG with perfect ranking."""
        predictions = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        ndcg = RankCorrelation.normalized_discounted_cumulative_gain(
            predictions, targets
        )

        # Perfect ranking should give NDCG = 1.0
        assert np.isclose(ndcg, 1.0)

    def test_ndcg_range(self):
        """Test that NDCG is in [0, 1]."""
        np.random.seed(42)
        for _ in range(10):
            predictions = np.random.randn(20)
            targets = np.random.randn(20)

            ndcg = RankCorrelation.normalized_discounted_cumulative_gain(
                predictions, targets
            )

            assert 0.0 <= ndcg <= 1.0

    def test_ndcg_with_k(self):
        """Test NDCG with top-k cutoff."""
        predictions = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        for k in [1, 3, 5]:
            ndcg = RankCorrelation.normalized_discounted_cumulative_gain(
                predictions, targets, k=k
            )
            assert 0.0 <= ndcg <= 1.0


class TestMetricsEdgeCases:
    """Test edge cases for metrics."""

    def test_small_arrays(self):
        """Test metrics with small arrays."""
        predictions = np.array([1.0, 2.0])
        targets = np.array([2.0, 1.0])

        metrics = compute_metrics(predictions, targets)

        # Should compute without errors
        assert 'mse' in metrics
        assert 'spearman' in metrics

    def test_constant_predictions(self):
        """Test with constant predictions."""
        predictions = np.ones(50)
        targets = np.random.randn(50)

        metrics = compute_metrics(predictions, targets)

        # Some correlations may be undefined (NaN), but MSE should work
        assert 'mse' in metrics
        assert not np.isnan(metrics['mse'])

    def test_numerical_stability(self):
        """Test numerical stability with very small/large values."""
        predictions = np.array([1e-10, 2e-10, 3e-10, 4e-10, 5e-10])
        targets = np.array([1e-10, 2e-10, 3e-10, 4e-10, 5e-10])

        metrics = compute_metrics(predictions, targets)

        # Should handle without overflow/underflow
        assert not np.isnan(metrics['mse'])
        assert not np.isinf(metrics['mse'])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
