"""
Evaluation metrics for neural architecture performance prediction.

Includes regression metrics and ranking correlation metrics which are
crucial for NAS applications.
"""

import numpy as np
import torch
from typing import Dict, Tuple, Union
from scipy.stats import spearmanr, kendalltau, pearsonr


def _mean_squared_error(y_true, y_pred):
    """Manual implementation of MSE"""
    return np.mean((y_true - y_pred) ** 2)


def _mean_absolute_error(y_true, y_pred):
    """Manual implementation of MAE"""
    return np.mean(np.abs(y_true - y_pred))


def _r2_score(y_true, y_pred):
    """Manual implementation of R²"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0


def compute_metrics(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    prefix: str = ""
) -> Dict[str, float]:
    """
    Compute comprehensive metrics for performance prediction.

    Args:
        predictions: Predicted values
        targets: Ground truth values
        prefix: Prefix for metric names (e.g., 'train_', 'val_')

    Returns:
        Dictionary of metric names and values
    """
    # Convert to numpy if needed
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    # Flatten
    predictions = predictions.flatten()
    targets = targets.flatten()

    metrics = {}

    # Regression metrics
    metrics[f'{prefix}mse'] = _mean_squared_error(targets, predictions)
    metrics[f'{prefix}rmse'] = np.sqrt(metrics[f'{prefix}mse'])
    metrics[f'{prefix}mae'] = _mean_absolute_error(targets, predictions)
    metrics[f'{prefix}r2'] = _r2_score(targets, predictions)

    # Ranking correlation metrics (most important for NAS)
    # Guard against constant inputs where correlation is undefined
    if np.std(predictions) < 1e-12 or np.std(targets) < 1e-12:
        pearson_corr, pearson_p = 0.0, 1.0
        spearman_corr, spearman_p = 0.0, 1.0
        kendall_corr, kendall_p = 0.0, 1.0
    else:
        pearson_corr, pearson_p = pearsonr(predictions, targets)
        spearman_corr, spearman_p = spearmanr(predictions, targets)
        kendall_corr, kendall_p = kendalltau(predictions, targets)

    metrics[f'{prefix}pearson'] = pearson_corr
    metrics[f'{prefix}pearson_p'] = pearson_p
    metrics[f'{prefix}spearman'] = spearman_corr
    metrics[f'{prefix}spearman_p'] = spearman_p
    metrics[f'{prefix}kendall_tau'] = kendall_corr
    metrics[f'{prefix}kendall_p'] = kendall_p

    # Top-k accuracy (what percentage of true top-k are in predicted top-k)
    for k in [1, 5, 10, 20, 50]:
        if len(targets) >= k:
            metrics[f'{prefix}top{k}_acc'] = top_k_accuracy(predictions, targets, k)

    # Top-k% precision (percentage-based, adapts to dataset size)
    for k_pct in [0.01, 0.05, 0.10]:
        k_abs = max(1, int(np.ceil(len(targets) * k_pct)))
        if len(targets) >= k_abs:
            label = f"{int(k_pct * 100)}"
            metrics[f'{prefix}top{label}pct_precision'] = top_k_precision(
                predictions, targets, k_pct
            )

    return metrics


def top_k_precision(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    k_percent: float,
) -> float:
    """
    Top-k% precision: fraction of true top-k% architectures that appear
    in the predicted top-k%.

    This is a percentage-based variant of top-k accuracy that adapts to
    the size of the evaluation set, making it comparable across benchmarks
    of different sizes.

    Args:
        predictions: Predicted performance values.
        targets: Ground-truth performance values.
        k_percent: Fraction of architectures to consider as "top", e.g.
            0.01 for top-1%, 0.05 for top-5%, 0.10 for top-10%.

    Returns:
        Precision score between 0.0 and 1.0.
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    predictions = predictions.flatten()
    targets = targets.flatten()

    k = max(1, int(np.ceil(len(targets) * k_percent)))

    if len(targets) < k:
        return 0.0

    pred_top_k = set(np.argsort(predictions)[-k:])
    true_top_k = set(np.argsort(targets)[-k:])

    overlap = len(pred_top_k & true_top_k)
    return overlap / k


def top_k_accuracy(
    predictions: np.ndarray,
    targets: np.ndarray,
    k: int
) -> float:
    """
    Compute top-k accuracy.

    Measures what percentage of the true top-k architectures
    are in the predicted top-k.

    Args:
        predictions: Predicted performance values
        targets: True performance values
        k: Number of top architectures to consider

    Returns:
        Top-k accuracy (0 to 1)
    """
    if len(targets) < k:
        return 0.0

    # Get indices of top-k for both predictions and targets
    pred_top_k = set(np.argsort(predictions)[-k:])
    true_top_k = set(np.argsort(targets)[-k:])

    # Calculate overlap
    overlap = len(pred_top_k.intersection(true_top_k))
    accuracy = overlap / k

    return accuracy


class RankCorrelation:
    """
    Utility class for computing ranking correlations.

    This is particularly important for NAS, as we care more about
    ranking architectures correctly than predicting exact performance.
    """

    @staticmethod
    def spearman(
        predictions: Union[np.ndarray, torch.Tensor],
        targets: Union[np.ndarray, torch.Tensor]
    ) -> Tuple[float, float]:
        """
        Compute Spearman's rank correlation coefficient.

        Returns:
            correlation: Spearman correlation coefficient
            p_value: Two-tailed p-value
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        predictions = predictions.flatten()
        targets = targets.flatten()

        return spearmanr(predictions, targets)

    @staticmethod
    def kendall(
        predictions: Union[np.ndarray, torch.Tensor],
        targets: Union[np.ndarray, torch.Tensor]
    ) -> Tuple[float, float]:
        """
        Compute Kendall's tau rank correlation coefficient.

        Returns:
            correlation: Kendall's tau
            p_value: Two-tailed p-value
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        predictions = predictions.flatten()
        targets = targets.flatten()

        return kendalltau(predictions, targets)

    @staticmethod
    def pearson(
        predictions: Union[np.ndarray, torch.Tensor],
        targets: Union[np.ndarray, torch.Tensor]
    ) -> Tuple[float, float]:
        """
        Compute Pearson correlation coefficient.

        Returns:
            correlation: Pearson correlation
            p_value: Two-tailed p-value
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        predictions = predictions.flatten()
        targets = targets.flatten()

        return pearsonr(predictions, targets)

    @staticmethod
    def normalized_discounted_cumulative_gain(
        predictions: Union[np.ndarray, torch.Tensor],
        targets: Union[np.ndarray, torch.Tensor],
        k: int = None
    ) -> float:
        """
        Compute Normalized Discounted Cumulative Gain (NDCG).

        NDCG measures ranking quality, giving more weight to top-ranked items.

        Args:
            predictions: Predicted performance values
            targets: True performance values
            k: Consider only top k items (None for all)

        Returns:
            NDCG score (0 to 1, 1 is perfect)
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        predictions = predictions.flatten()
        targets = targets.flatten()

        # Get ranking based on predictions
        pred_order = np.argsort(predictions)[::-1]

        if k is not None:
            pred_order = pred_order[:k]

        # Compute DCG
        dcg = 0.0
        for i, idx in enumerate(pred_order):
            rel = targets[idx]
            dcg += (2 ** rel - 1) / np.log2(i + 2)

        # Compute ideal DCG
        ideal_order = np.argsort(targets)[::-1]
        if k is not None:
            ideal_order = ideal_order[:k]

        idcg = 0.0
        for i, idx in enumerate(ideal_order):
            rel = targets[idx]
            idcg += (2 ** rel - 1) / np.log2(i + 2)

        if idcg == 0:
            return 0.0

        return max(0.0, min(1.0, dcg / idcg))


def mean_reciprocal_rank(
    predictions: np.ndarray,
    targets: np.ndarray,
    k: int = 10
) -> float:
    """
    Compute Mean Reciprocal Rank for top-k.

    For each of the true top-k architectures, find its rank in the
    predicted ranking, take reciprocal, and average.

    Args:
        predictions: Predicted performance values
        targets: True performance values
        k: Number of top architectures to consider

    Returns:
        MRR score
    """
    if len(targets) < k:
        k = len(targets)

    # Get true top-k indices
    true_top_k = np.argsort(targets)[-k:]

    # Get predicted ranking
    pred_ranking = np.argsort(predictions)[::-1]

    # For each true top-k, find its rank in predicted ranking
    reciprocal_ranks = []
    for true_idx in true_top_k:
        rank = np.where(pred_ranking == true_idx)[0][0] + 1
        reciprocal_ranks.append(1.0 / rank)

    return np.mean(reciprocal_ranks)
