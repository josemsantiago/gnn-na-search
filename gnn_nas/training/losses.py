"""
Novel Loss Functions for Neural Architecture Search.

This module implements advanced loss functions including:
1. ListMLE - Listwise ranking loss
2. Unified NAS Loss - Multi-objective loss
3. Pairwise Ranking Loss - Margin-based ranking
4. NDCG Loss - Differentiable NDCG

Author: Anonymous
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class ListMLELoss(nn.Module):
    """
    ListMLE: Maximum Likelihood Estimation for Listwise Ranking.

    This loss function directly optimizes for ranking quality by treating
    the ranking problem as a likelihood estimation task.

    Reference: Xia et al., "Listwise Approach to Learning to Rank" (ICML 2008)
    """

    def __init__(self, eps: float = 1e-10):
        """
        Initialize ListMLE loss.

        Args:
            eps: Small constant for numerical stability
        """
        super().__init__()
        self.eps = eps

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute ListMLE loss using vectorized operations.

        Args:
            predictions: Predicted scores [batch_size] or [batch_size, 1]
            targets: Ground truth values [batch_size] or [batch_size, 1]

        Returns:
            Scalar loss value
        """
        # Flatten if needed
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        n = len(predictions)
        if n == 0:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        # Sort by true values (descending)
        sorted_indices = torch.argsort(targets, descending=True)
        sorted_preds = predictions[sorted_indices]

        # Vectorized cumulative log-sum-exp from bottom to top
        # Flip predictions, compute cumulative logsumexp, flip back
        flipped_preds = torch.flip(sorted_preds, [0])
        cumsum_exp = torch.logcumsumexp(flipped_preds, dim=0)
        log_cumsumexp = torch.flip(cumsum_exp, [0])

        # Negative log-likelihood: sum of (log_cumsumexp - sorted_preds)
        # Each term represents log P(item i is ranked at position i given items i..n)
        loss = (log_cumsumexp - sorted_preds).mean()

        return loss


class PairwiseRankingLoss(nn.Module):
    """
    Pairwise Ranking Loss with Margin.

    Ensures that higher-quality architectures receive higher predicted scores
    with a specified margin.
    """

    def __init__(self, margin: float = 0.1, reduction: str = 'mean'):
        """
        Initialize pairwise ranking loss.

        Args:
            margin: Minimum desired difference between scores
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute pairwise ranking loss.

        Args:
            predictions: Predicted scores [batch_size]
            targets: Ground truth values [batch_size]

        Returns:
            Scalar loss value
        """
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        n = len(predictions)

        if n < 2:
            # Return zero loss but maintain gradient connection to inputs
            return predictions.sum() * 0.0

        # Vectorized pairwise comparison using broadcasting
        # pred_diff[i,j] = predictions[i] - predictions[j]
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)

        # target_mask[i,j] = 1 if targets[i] > targets[j], else 0
        target_mask = (targets.unsqueeze(1) > targets.unsqueeze(0)).float()

        # Margin ranking loss: max(0, margin - (pred_i - pred_j)) for pairs where target_i > target_j
        pair_losses = F.relu(self.margin - pred_diff) * target_mask

        # Count valid pairs
        num_pairs = target_mask.sum()

        if num_pairs == 0:
            # Return zero loss but maintain gradient connection
            return predictions.sum() * 0.0

        if self.reduction == 'mean':
            return pair_losses.sum() / num_pairs
        elif self.reduction == 'sum':
            return pair_losses.sum()
        else:
            return pair_losses[target_mask.bool()]


class ApproxNDCGLoss(nn.Module):
    """
    Differentiable Approximation of NDCG Loss.

    Uses softmax to create differentiable ranking positions.

    Reference: Bruch et al., "Revisiting Approximate Metric Optimization" (SIGIR 2019)
    """

    def __init__(self, k: Optional[int] = None, temperature: float = 1.0):
        """
        Initialize ApproxNDCG loss.

        Args:
            k: Cutoff for NDCG@k (None for full list)
            temperature: Temperature for softmax (lower = sharper)
        """
        super().__init__()
        self.k = k
        self.temperature = temperature

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute approximate NDCG loss.

        Args:
            predictions: Predicted scores [batch_size]
            targets: Ground truth relevance values [batch_size]

        Returns:
            Loss = 1 - ApproxNDCG (minimizing this maximizes NDCG)
        """
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        n = len(predictions)
        k = self.k if self.k is not None else n

        # Compute DCG weights
        # DCG = sum_i (2^rel_i - 1) / log2(i + 2)
        positions = torch.arange(1, n + 1, dtype=torch.float32, device=predictions.device)
        discounts = 1.0 / torch.log2(positions + 1)

        # Soft ranks using softmax
        # Higher prediction = lower rank (rank 1 is best)
        scaled_preds = predictions / self.temperature
        soft_ranks = F.softmax(-scaled_preds, dim=0)  # Negate so higher pred = lower soft rank

        # Approximate position assignment
        position_probs = soft_ranks.unsqueeze(1) * discounts.unsqueeze(0)

        # Expected discount for each item
        expected_discounts = position_probs.sum(dim=1)

        # Gains
        gains = torch.pow(2.0, targets) - 1.0

        # Approximate DCG
        approx_dcg = (gains * expected_discounts).sum()

        # Ideal DCG (sort by true relevance)
        sorted_gains = torch.sort(gains, descending=True).values[:k]
        ideal_discounts = discounts[:k]
        ideal_dcg = (sorted_gains * ideal_discounts).sum()

        # NDCG
        if ideal_dcg > 0:
            approx_ndcg = approx_dcg / ideal_dcg
        else:
            approx_ndcg = torch.tensor(1.0, device=predictions.device)

        # Return loss (1 - NDCG)
        return 1.0 - approx_ndcg


class UnifiedNASLoss(nn.Module):
    """
    Unified Loss Function for Neural Architecture Search.

    Combines multiple objectives:
    1. Regression loss (MSE) for accurate prediction
    2. Ranking loss (ListMLE) for correct ordering
    3. Regularization terms (VIB, spectral)

    This multi-objective approach ensures the model optimizes for both
    prediction accuracy and ranking quality simultaneously.
    """

    def __init__(
        self,
        mse_weight: float = 0.4,
        ranking_weight: float = 0.4,
        pairwise_weight: float = 0.1,
        ndcg_weight: float = 0.1,
        ranking_loss: str = 'listmle',  # 'listmle' or 'pairwise'
    ):
        """
        Initialize unified loss.

        Args:
            mse_weight: Weight for MSE loss
            ranking_weight: Weight for ListMLE loss
            pairwise_weight: Weight for pairwise ranking loss
            ndcg_weight: Weight for NDCG loss
            ranking_loss: Type of ranking loss to use
        """
        super().__init__()

        self.mse_weight = mse_weight
        self.ranking_weight = ranking_weight
        self.pairwise_weight = pairwise_weight
        self.ndcg_weight = ndcg_weight

        self.mse_loss = nn.MSELoss()
        self.listmle_loss = ListMLELoss()
        self.pairwise_loss = PairwiseRankingLoss()
        self.ndcg_loss = ApproxNDCGLoss()

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        regularization_loss: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute unified loss.

        Args:
            predictions: Predicted values [batch_size, 1] or [batch_size]
            targets: Ground truth values [batch_size, 1] or [batch_size]
            regularization_loss: Optional additional regularization term

        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        # Ensure proper shapes
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        # Compute individual losses
        mse = self.mse_loss(predictions, targets)
        listmle = self.listmle_loss(predictions, targets)
        pairwise = self.pairwise_loss(predictions, targets)
        ndcg = self.ndcg_loss(predictions, targets)

        # Weighted combination
        total_loss = (
            self.mse_weight * mse +
            self.ranking_weight * listmle +
            self.pairwise_weight * pairwise +
            self.ndcg_weight * ndcg
        )

        # Add regularization if provided
        if regularization_loss is not None:
            total_loss = total_loss + regularization_loss

        # Return loss and components for logging
        components = {
            'mse': mse.item(),
            'listmle': listmle.item(),
            'pairwise': pairwise.item(),
            'ndcg': ndcg.item(),
            'total': total_loss.item(),
        }

        if regularization_loss is not None:
            components['regularization'] = regularization_loss.item()

        return total_loss, components


class WeightedMSELoss(nn.Module):
    """
    Weighted MSE Loss with EXP-GT weighting strategy.

    Based on standard ranking loss approaches":
    - GNN-based predictors work best with weighted loss functions
    - EXP-GT (exponential of ground-truth) achieves best top-ranking precision
    - This outperforms combined MSE+ranking losses for GCN/GNN architectures

    The weighting emphasizes high-performing architectures, which is what
    we care most about in NAS (finding the best architectures).
    """

    def __init__(
        self,
        weighting: str = 'exp_gt',  # 'exp_gt', 'gt', or 'none'
        temperature: float = 1.0,
        normalize_targets: bool = True,
    ):
        """
        Initialize weighted MSE loss.

        Args:
            weighting: Weighting strategy
                - 'exp_gt': exp(target * temperature) - best for top-K precision
                - 'gt': target directly as weight - good general performance
                - 'none': standard MSE (uniform weights)
            temperature: Temperature for exp_gt weighting (higher = more emphasis on top)
            normalize_targets: Whether targets are z-score normalized
        """
        super().__init__()
        self.weighting = weighting
        self.temperature = temperature
        self.normalize_targets = normalize_targets

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted MSE loss.

        Args:
            predictions: Predicted scores [batch_size]
            targets: Ground truth values [batch_size]

        Returns:
            Weighted MSE loss
        """
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        # Compute squared errors
        squared_errors = (predictions - targets) ** 2

        if self.weighting == 'none':
            return squared_errors.mean()

        # Compute weights based on target values
        if self.weighting == 'exp_gt':
            # For z-score normalized targets, shift to positive range
            if self.normalize_targets:
                # Targets are z-scored (mean=0, std=1), so shift to positive
                shifted_targets = targets - targets.min() + 1.0
            else:
                shifted_targets = targets
            weights = torch.exp(shifted_targets * self.temperature)
        elif self.weighting == 'gt':
            if self.normalize_targets:
                # Shift z-scored targets to positive range
                weights = targets - targets.min() + 1.0
            else:
                weights = targets + 1e-6  # Avoid zero weights
        else:
            raise ValueError(f"Unknown weighting strategy: {self.weighting}")

        # Normalize weights to sum to batch_size (preserves loss scale)
        weights = weights / weights.sum() * len(weights)

        # Weighted mean
        return (weights * squared_errors).mean()


class HingeRankingLoss(nn.Module):
    """
    Hinge Ranking Loss (HR) for NAS.

    Based on ICCV 2025 research: HR shows stable advantages on overall
    ranking performance, especially with limited training data.

    Pairwise ranking loss with hinge margin and optional pair subsampling.
    When max_compare_ratio is set, at most max_compare_ratio * N pairs are
    sampled per batch (matching the TA-GATES/GATES official protocol).
    """

    def __init__(self, margin: float = 0.1, max_compare_ratio: float = None):
        """
        Initialize hinge ranking loss.

        Args:
            margin: Minimum margin between correctly ordered pairs.
            max_compare_ratio: If set, subsample at most ratio*N pairs per
                               batch. Matches GATES/TA-GATES official config
                               (default 4.0). None = use all pairs.
        """
        super().__init__()
        self.margin = margin
        self.max_compare_ratio = max_compare_ratio

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute hinge ranking loss.

        Args:
            predictions: Predicted scores [batch_size]
            targets: Ground truth values [batch_size]

        Returns:
            Hinge ranking loss
        """
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        n = len(predictions)
        if n < 2:
            return predictions.sum() * 0.0

        # Efficient pairwise computation using broadcasting
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)
        target_diff = targets.unsqueeze(1) - targets.unsqueeze(0)

        # Valid pairs: target[i] > target[j]
        valid_mask = (target_diff > 0).float()

        # Pair subsampling (matches GATES/TA-GATES official max_compare_ratio)
        if self.max_compare_ratio is not None:
            max_pairs = int(self.max_compare_ratio * n)
            num_valid = int(valid_mask.sum().item())
            if num_valid > max_pairs:
                # Randomly subsample from valid pairs
                valid_indices = valid_mask.nonzero(as_tuple=False)
                perm = torch.randperm(num_valid, device=predictions.device)[:max_pairs]
                subsample_mask = torch.zeros_like(valid_mask)
                selected = valid_indices[perm]
                subsample_mask[selected[:, 0], selected[:, 1]] = 1.0
                valid_mask = subsample_mask

        # Hinge loss: max(0, margin - pred_diff) for valid pairs
        hinge_losses = F.relu(self.margin - pred_diff) * valid_mask

        num_pairs = valid_mask.sum()
        if num_pairs == 0:
            return predictions.sum() * 0.0

        return hinge_losses.sum() / num_pairs


class TopKAccuracyLoss(nn.Module):
    """
    Differentiable approximation of Top-K accuracy loss.

    Optimizes for having the true top-k architectures appear in
    the predicted top-k.
    """

    def __init__(self, k: int = 10, temperature: float = 0.1):
        """
        Initialize Top-K accuracy loss.

        Args:
            k: Number of top architectures to consider
            temperature: Temperature for soft top-k selection
        """
        super().__init__()
        self.k = k
        self.temperature = temperature

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute soft top-k accuracy loss.

        Args:
            predictions: Predicted scores [batch_size]
            targets: Ground truth values [batch_size]

        Returns:
            Loss = 1 - soft_top_k_accuracy
        """
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        n = len(predictions)
        k = min(self.k, n)

        # True top-k indices
        true_topk_indices = torch.argsort(targets, descending=True)[:k]

        # Soft selection probabilities for predictions
        pred_probs = F.softmax(predictions / self.temperature, dim=0)

        # Sum of probabilities for true top-k items
        topk_probs = pred_probs[true_topk_indices].sum()

        # Ideal would be k/n (uniform) or close to 1 for perfect ranking
        # Loss is 1 - normalized overlap
        normalized_overlap = topk_probs / (k / n + 1e-6)

        return 1.0 - torch.clamp(normalized_overlap, 0, 1)


class CurriculumLoss(nn.Module):
    """
    Loss with curriculum learning schedule.

    Gradually shifts from easy (regression) to hard (ranking) objectives.
    """

    def __init__(self, base_loss: UnifiedNASLoss, total_epochs: int):
        """
        Initialize curriculum loss.

        Args:
            base_loss: Base unified loss
            total_epochs: Total number of training epochs
        """
        super().__init__()
        self.base_loss = base_loss
        self.total_epochs = total_epochs
        self.current_epoch = 0

    def set_epoch(self, epoch: int):
        """Set current epoch for curriculum scheduling."""
        self.current_epoch = epoch

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        regularization_loss: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute curriculum-scheduled loss.

        Early epochs emphasize MSE (easy), later epochs emphasize ranking (hard).
        """
        progress = self.current_epoch / max(self.total_epochs, 1)

        # Curriculum: start with high MSE weight, shift to ranking
        mse_weight = 0.6 * (1 - progress) + 0.2 * progress
        ranking_weight = 0.2 * (1 - progress) + 0.5 * progress
        pairwise_weight = 0.1
        ndcg_weight = 0.1 * (1 - progress) + 0.2 * progress

        # Temporarily update weights
        original_weights = (
            self.base_loss.mse_weight,
            self.base_loss.ranking_weight,
            self.base_loss.pairwise_weight,
            self.base_loss.ndcg_weight
        )

        self.base_loss.mse_weight = mse_weight
        self.base_loss.ranking_weight = ranking_weight
        self.base_loss.pairwise_weight = pairwise_weight
        self.base_loss.ndcg_weight = ndcg_weight

        # Compute loss
        loss, components = self.base_loss(predictions, targets, regularization_loss)

        # Restore weights
        (self.base_loss.mse_weight,
         self.base_loss.ranking_weight,
         self.base_loss.pairwise_weight,
         self.base_loss.ndcg_weight) = original_weights

        # Add curriculum info to components
        components['curriculum_progress'] = progress

        return loss, components
