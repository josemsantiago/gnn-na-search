"""
Uncertainty Quantification for GNN-NAS Predictions.

This module provides methods for quantifying prediction uncertainty, which is
crucial for NAS applications where we need to:
1. Know how confident the model is in its predictions
2. Identify architectures where predictions may be unreliable
3. Guide architecture search by balancing exploration/exploitation

Methods implemented:
1. MC Dropout: Monte Carlo dropout for approximate Bayesian inference
2. Deep Ensembles: Ensemble of models for uncertainty estimation
3. Evidential Deep Learning: Direct uncertainty prediction
4. Calibration: Conformal prediction and calibration metrics
5. Distance-based: Uncertainty based on similarity to training data

Reference: Gal & Ghahramani, "Dropout as a Bayesian Approximation" (ICML 2016)
Reference: Lakshminarayanan et al., "Simple and Scalable Predictive Uncertainty" (NeurIPS 2017)

Author: Jose Santiago Echevarria
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from scipy import stats

from gnn_nas.utils.device import get_device

logger = logging.getLogger(__name__)


# =============================================================================
# Data Containers
# =============================================================================

@dataclass
class UncertaintyEstimate:
    """
    Container for uncertainty estimates.

    Attributes:
        mean: Point prediction (mean of predictive distribution)
        std: Standard deviation (aleatoric + epistemic)
        epistemic: Epistemic uncertainty (model uncertainty)
        aleatoric: Aleatoric uncertainty (data noise)
        confidence: Confidence score (0-1, higher = more confident)
        lower: Lower bound of prediction interval
        upper: Upper bound of prediction interval
        coverage: Confidence level for interval (e.g., 0.95)
    """
    mean: float
    std: float
    epistemic: float = 0.0
    aleatoric: float = 0.0
    confidence: float = 0.5
    lower: float = 0.0
    upper: float = 0.0
    coverage: float = 0.95


@dataclass
class CalibrationMetrics:
    """
    Container for calibration metrics.

    Attributes:
        ece: Expected Calibration Error
        mce: Maximum Calibration Error
        coverage_rate: Actual coverage of prediction intervals
        sharpness: Average width of prediction intervals
        reliability_bins: Calibration curve data
    """
    ece: float
    mce: float
    coverage_rate: float
    sharpness: float
    reliability_bins: Dict[str, List[float]] = field(default_factory=dict)


# =============================================================================
# MC Dropout Uncertainty
# =============================================================================

class MCDropoutUncertainty:
    """
    Monte Carlo Dropout for uncertainty estimation.

    Performs multiple forward passes with dropout enabled to approximate
    Bayesian inference. The variance in predictions indicates epistemic
    (model) uncertainty.

    Usage:
        >>> mc_dropout = MCDropoutUncertainty(model, n_samples=30)
        >>> uncertainty = mc_dropout.predict_with_uncertainty(data)
        >>> print(f"Mean: {uncertainty.mean:.4f} ± {uncertainty.std:.4f}")
    """

    def __init__(
        self,
        model: nn.Module,
        n_samples: int = 30,
        dropout_rate: Optional[float] = None,
    ):
        """
        Initialize MC Dropout.

        Args:
            model: Trained GNN model (must have dropout layers)
            n_samples: Number of forward passes for MC approximation
            dropout_rate: Override dropout rate (if None, uses model's dropout)
        """
        self.model = model
        self.n_samples = n_samples
        self.dropout_rate = dropout_rate
        self.device = next(model.parameters()).device

    def _enable_dropout(self) -> None:
        """Enable dropout layers during inference."""
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.train()
                if self.dropout_rate is not None:
                    module.p = self.dropout_rate

    def _disable_dropout(self) -> None:
        """Restore model to eval mode."""
        self.model.eval()

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        data: Union[Data, Batch],
    ) -> UncertaintyEstimate:
        """
        Make prediction with uncertainty estimate.

        Args:
            data: Input graph(s)

        Returns:
            UncertaintyEstimate with mean, std, and confidence
        """
        data = data.to(self.device)

        # Collect predictions from multiple forward passes
        predictions = []

        self.model.eval()
        self._enable_dropout()

        for _ in range(self.n_samples):
            pred = self.model(data)
            predictions.append(pred.cpu().numpy())

        self._disable_dropout()

        # Stack predictions
        predictions = np.stack(predictions, axis=0)  # [n_samples, batch_size]

        # Compute statistics
        mean = np.mean(predictions, axis=0)
        std = np.std(predictions, axis=0)

        # For single prediction
        if mean.size == 1:
            mean = float(mean.item() if hasattr(mean, "item") else mean)
            std = float(std.item() if hasattr(std, "item") else std)

            # Confidence based on inverse of normalized std
            confidence = 1.0 / (1.0 + std)

            # Prediction interval (assuming approximate normality)
            z_score = stats.norm.ppf(0.975)  # 95% confidence
            lower = mean - z_score * std
            upper = mean + z_score * std

            return UncertaintyEstimate(
                mean=mean,
                std=std,
                epistemic=std,  # MC Dropout captures epistemic uncertainty
                confidence=confidence,
                lower=lower,
                upper=upper,
                coverage=0.95,
            )

        # For batch predictions
        return UncertaintyEstimate(
            mean=mean,
            std=std,
            epistemic=std,
            confidence=1.0 / (1.0 + std),
            lower=mean - 1.96 * std,
            upper=mean + 1.96 * std,
            coverage=0.95,
        )

    def batch_predict(
        self,
        loader: DataLoader,
        show_progress: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Make predictions with uncertainty for entire dataset.

        Args:
            loader: Data loader
            show_progress: Show progress bar

        Returns:
            Tuple of (means, stds, targets)
        """
        all_means = []
        all_stds = []
        all_targets = []

        iterator = tqdm(loader, desc="MC Dropout") if show_progress else loader

        for data in iterator:
            data = data.to(self.device)

            # Collect predictions
            predictions = []
            self.model.eval()
            self._enable_dropout()

            for _ in range(self.n_samples):
                pred = self.model(data)
                predictions.append(pred.detach().cpu().numpy())

            self._disable_dropout()

            predictions = np.stack(predictions, axis=0)
            means = np.mean(predictions, axis=0).flatten()
            stds = np.std(predictions, axis=0).flatten()

            all_means.extend(means)
            all_stds.extend(stds)
            all_targets.extend(data.y.cpu().numpy().flatten())

        return np.array(all_means), np.array(all_stds), np.array(all_targets)


# =============================================================================
# Deep Ensemble Uncertainty
# =============================================================================

class DeepEnsembleUncertainty:
    """
    Deep Ensemble for uncertainty estimation.

    Uses an ensemble of independently trained models to estimate uncertainty.
    Provides both epistemic (from ensemble variance) and aleatoric uncertainty.

    Reference: Lakshminarayanan et al., "Simple and Scalable Predictive
    Uncertainty Estimation using Deep Ensembles" (NeurIPS 2017)
    """

    def __init__(
        self,
        models: List[nn.Module],
        device: Optional[torch.device] = None,
    ):
        """
        Initialize Deep Ensemble.

        Args:
            models: List of trained models (should be trained with different seeds)
            device: Device to use for inference
        """
        self.models = models
        self.n_models = len(models)

        if device is None:
            device = next(models[0].parameters()).device
        self.device = device

        # Move all models to device
        for model in self.models:
            model.to(device)
            model.eval()

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        data: Union[Data, Batch],
    ) -> UncertaintyEstimate:
        """
        Make prediction with uncertainty estimate.

        Args:
            data: Input graph(s)

        Returns:
            UncertaintyEstimate
        """
        data = data.to(self.device)

        # Collect predictions from all models
        predictions = []
        for model in self.models:
            model.eval()
            pred = model(data)
            predictions.append(pred.cpu().numpy())

        predictions = np.stack(predictions, axis=0)

        # Ensemble mean and variance
        mean = np.mean(predictions, axis=0)
        epistemic = np.std(predictions, axis=0)  # Model disagreement

        # For single prediction
        if mean.size == 1:
            mean = float(mean.item() if hasattr(mean, "item") else mean)
            epistemic = float(epistemic.item() if hasattr(epistemic, "item") else epistemic)

            confidence = 1.0 / (1.0 + epistemic)
            lower = mean - 1.96 * epistemic
            upper = mean + 1.96 * epistemic

            return UncertaintyEstimate(
                mean=mean,
                std=epistemic,
                epistemic=epistemic,
                confidence=confidence,
                lower=lower,
                upper=upper,
                coverage=0.95,
            )

        return UncertaintyEstimate(
            mean=mean,
            std=epistemic,
            epistemic=epistemic,
            confidence=1.0 / (1.0 + epistemic),
            lower=mean - 1.96 * epistemic,
            upper=mean + 1.96 * epistemic,
            coverage=0.95,
        )

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_paths: List[str],
        model_factory: Callable[[], nn.Module],
        device: Optional[torch.device] = None,
    ) -> 'DeepEnsembleUncertainty':
        """
        Create ensemble from saved checkpoints.

        Args:
            checkpoint_paths: List of paths to model checkpoints
            model_factory: Function that creates a fresh model instance
            device: Device to use

        Returns:
            DeepEnsembleUncertainty instance
        """
        if device is None:
            device = get_device('auto')

        models = []
        for path in checkpoint_paths:
            model = model_factory()
            checkpoint = torch.load(path, map_location=device)
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            model.load_state_dict(state_dict)
            model.eval()
            models.append(model)

        logger.info(f"Loaded ensemble of {len(models)} models")
        return cls(models, device)


# =============================================================================
# Evidential Uncertainty (Direct Prediction)
# =============================================================================

class EvidentialHead(nn.Module):
    """
    Evidential regression head for direct uncertainty prediction.

    Instead of predicting just a mean, predicts parameters of a
    Normal-Inverse-Gamma distribution, enabling direct uncertainty
    estimation in a single forward pass.

    Reference: Amini et al., "Deep Evidential Regression" (NeurIPS 2020)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
    ):
        """
        Initialize Evidential head.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),  # gamma, nu, alpha, beta
        )

        # Initialize to reasonable values
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            Tuple of (gamma, nu, alpha, beta) - NIG parameters
        """
        output = self.network(x)

        # Split and ensure valid ranges
        gamma = output[:, 0:1]  # Mean prediction
        nu = F.softplus(output[:, 1:2]) + 1e-6  # > 0
        alpha = F.softplus(output[:, 2:3]) + 1.0  # > 1
        beta = F.softplus(output[:, 3:4]) + 1e-6  # > 0

        return gamma, nu, alpha, beta

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get prediction with epistemic and aleatoric uncertainty.

        Args:
            x: Input features

        Returns:
            Tuple of (mean, epistemic_uncertainty, aleatoric_uncertainty)
        """
        gamma, nu, alpha, beta = self.forward(x)

        # Mean prediction
        mean = gamma

        # Aleatoric uncertainty (data noise)
        aleatoric = torch.sqrt(beta / (alpha - 1.0 + 1e-6))

        # Epistemic uncertainty (model uncertainty)
        epistemic = aleatoric / torch.sqrt(nu + 1e-6)

        return mean.squeeze(), epistemic.squeeze(), aleatoric.squeeze()


class EvidentialLoss(nn.Module):
    """
    Loss function for evidential regression.

    Combines negative log-likelihood with evidence regularization.
    """

    def __init__(self, coeff: float = 0.01):
        """
        Initialize loss.

        Args:
            coeff: Regularization coefficient for evidence
        """
        super().__init__()
        self.coeff = coeff

    def forward(
        self,
        gamma: torch.Tensor,
        nu: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute evidential loss.

        Args:
            gamma, nu, alpha, beta: NIG distribution parameters
            targets: Ground truth values

        Returns:
            Loss value
        """
        targets = targets.view(-1, 1)

        # NLL loss
        omega = 2.0 * beta * (1.0 + nu)
        nll = 0.5 * torch.log(np.pi / nu) \
              - alpha * torch.log(omega) \
              + (alpha + 0.5) * torch.log((targets - gamma) ** 2 * nu + omega) \
              + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5)

        # Evidence regularization
        error = torch.abs(targets - gamma)
        evidence = 2.0 * nu + alpha
        reg = error * evidence

        loss = nll.mean() + self.coeff * reg.mean()
        return loss


# =============================================================================
# Calibration Utilities
# =============================================================================

class CalibrationAnalyzer:
    """
    Analyze and improve prediction calibration.

    Well-calibrated predictions mean that the confidence scores
    accurately reflect the true probability of being correct.
    """

    def __init__(self, n_bins: int = 10):
        """
        Initialize analyzer.

        Args:
            n_bins: Number of bins for calibration analysis
        """
        self.n_bins = n_bins

    def compute_calibration_metrics(
        self,
        predictions: np.ndarray,
        uncertainties: np.ndarray,
        targets: np.ndarray,
    ) -> CalibrationMetrics:
        """
        Compute calibration metrics.

        Args:
            predictions: Predicted means
            uncertainties: Predicted standard deviations
            targets: Ground truth values

        Returns:
            CalibrationMetrics
        """
        # Compute absolute errors
        errors = np.abs(predictions - targets)

        # Bin by predicted uncertainty
        bin_edges = np.percentile(uncertainties, np.linspace(0, 100, self.n_bins + 1))
        bin_edges[-1] += 1e-6  # Include max value

        bin_errors = []
        bin_uncertainties = []
        bin_counts = []

        for i in range(self.n_bins):
            mask = (uncertainties >= bin_edges[i]) & (uncertainties < bin_edges[i + 1])
            if mask.sum() > 0:
                bin_errors.append(errors[mask].mean())
                bin_uncertainties.append(uncertainties[mask].mean())
                bin_counts.append(mask.sum())

        bin_errors = np.array(bin_errors)
        bin_uncertainties = np.array(bin_uncertainties)
        bin_counts = np.array(bin_counts)

        # Expected Calibration Error (weighted by bin size)
        weights = bin_counts / bin_counts.sum()
        ece = np.sum(weights * np.abs(bin_errors - bin_uncertainties))

        # Maximum Calibration Error
        mce = np.max(np.abs(bin_errors - bin_uncertainties)) if len(bin_errors) > 0 else 0

        # Coverage rate (proportion of targets within prediction interval)
        lower = predictions - 1.96 * uncertainties
        upper = predictions + 1.96 * uncertainties
        coverage = np.mean((targets >= lower) & (targets <= upper))

        # Sharpness (average interval width)
        sharpness = np.mean(upper - lower)

        return CalibrationMetrics(
            ece=float(ece),
            mce=float(mce),
            coverage_rate=float(coverage),
            sharpness=float(sharpness),
            reliability_bins={
                'predicted_uncertainty': bin_uncertainties.tolist(),
                'observed_error': bin_errors.tolist(),
                'bin_counts': bin_counts.tolist(),
            },
        )

    def compute_conformal_interval(
        self,
        val_predictions: np.ndarray,
        val_uncertainties: np.ndarray,
        val_targets: np.ndarray,
        alpha: float = 0.05,
    ) -> float:
        """
        Compute conformal prediction scaling factor.

        Returns a factor to scale prediction intervals to achieve
        desired coverage on a held-out calibration set.

        Args:
            val_predictions: Validation predictions
            val_uncertainties: Validation uncertainties
            val_targets: Validation targets
            alpha: Desired miscoverage rate (0.05 = 95% coverage)

        Returns:
            Scaling factor for prediction intervals
        """
        # Compute normalized residuals
        residuals = np.abs(val_targets - val_predictions) / (val_uncertainties + 1e-6)

        # Compute the (1-alpha) quantile
        n = len(residuals)
        quantile_idx = int(np.ceil((n + 1) * (1 - alpha)))
        quantile_idx = min(quantile_idx, n - 1)

        sorted_residuals = np.sort(residuals)
        scaling_factor = sorted_residuals[quantile_idx]

        logger.info(f"Conformal scaling factor: {scaling_factor:.3f}")
        return float(scaling_factor)


# =============================================================================
# Distance-based Uncertainty
# =============================================================================

class DistanceBasedUncertainty:
    """
    Uncertainty based on distance to training data.

    Predictions for architectures similar to training data are more
    reliable than those far from any training example.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        n_neighbors: int = 5,
    ):
        """
        Initialize distance-based uncertainty.

        Args:
            model: Trained GNN model (used for embedding extraction)
            train_loader: Training data loader
            n_neighbors: Number of neighbors to consider
        """
        self.model = model
        self.n_neighbors = n_neighbors
        self.device = next(model.parameters()).device

        # Extract training embeddings
        self._build_embedding_index(train_loader)

    @torch.no_grad()
    def _build_embedding_index(self, loader: DataLoader) -> None:
        """Build index of training embeddings."""
        self.model.eval()

        embeddings = []
        targets = []

        for data in tqdm(loader, desc="Building embedding index"):
            data = data.to(self.device)

            # Get graph embedding (before final prediction layer)
            if hasattr(self.model, 'get_embedding'):
                emb = self.model.get_embedding(data)
            else:
                # Try to get embedding from intermediate layer
                # This is model-specific
                emb = self._extract_embedding(data)

            embeddings.append(emb.cpu().numpy())
            targets.append(data.y.cpu().numpy())

        self.train_embeddings = np.concatenate(embeddings, axis=0)
        self.train_targets = np.concatenate(targets, axis=0).flatten()

        logger.info(f"Built index with {len(self.train_embeddings)} embeddings")

    @torch.no_grad()
    def _extract_embedding(self, data: Data) -> torch.Tensor:
        """Extract embedding from model (before output head)."""
        # Forward through GNN layers
        x = data.x

        for i, conv in enumerate(self.model.convs):
            x = conv(x, data.edge_index)
            if hasattr(self.model, 'batch_norms') and i < len(self.model.batch_norms):
                x = self.model.batch_norms[i](x)
            x = F.relu(x)

        # Global pooling
        if hasattr(data, 'batch') and data.batch is not None:
            from torch_geometric.nn import global_mean_pool
            x = global_mean_pool(x, data.batch)
        else:
            x = x.mean(dim=0, keepdim=True)

        return x

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        data: Union[Data, Batch],
    ) -> UncertaintyEstimate:
        """
        Make prediction with distance-based uncertainty.

        Args:
            data: Input graph(s)

        Returns:
            UncertaintyEstimate
        """
        data = data.to(self.device)
        self.model.eval()

        # Get prediction
        pred = self.model(data).cpu().numpy().flatten()

        # Get embedding
        if hasattr(self.model, 'get_embedding'):
            emb = self.model.get_embedding(data).cpu().numpy()
        else:
            emb = self._extract_embedding(data).cpu().numpy()

        # Compute distances to training embeddings
        distances = np.linalg.norm(
            self.train_embeddings - emb,
            axis=1
        )

        # Get k-nearest neighbors
        k_nearest_idx = np.argsort(distances)[:self.n_neighbors]
        k_nearest_dist = distances[k_nearest_idx]
        k_nearest_targets = self.train_targets[k_nearest_idx]

        # Uncertainty based on distance and neighbor variance
        mean_distance = np.mean(k_nearest_dist)
        neighbor_variance = np.var(k_nearest_targets)

        # Normalize distance to [0, 1] range (roughly)
        # Using softplus-like transformation
        distance_uncertainty = 1.0 - np.exp(-0.1 * mean_distance)

        # Combine distance and variance uncertainty
        epistemic = np.sqrt(neighbor_variance) + distance_uncertainty

        mean = float(pred[0]) if len(pred) == 1 else pred

        return UncertaintyEstimate(
            mean=mean,
            std=float(epistemic),
            epistemic=float(epistemic),
            confidence=float(1.0 / (1.0 + epistemic)),
            lower=mean - 1.96 * epistemic,
            upper=mean + 1.96 * epistemic,
            coverage=0.95,
        )


# =============================================================================
# Unified Uncertainty Estimator
# =============================================================================

class UnifiedUncertaintyEstimator:
    """
    Unified interface for multiple uncertainty estimation methods.

    Combines different methods and provides calibrated predictions.
    """

    def __init__(
        self,
        model: nn.Module,
        method: str = 'mc_dropout',
        n_samples: int = 30,
        ensemble_models: Optional[List[nn.Module]] = None,
        train_loader: Optional[DataLoader] = None,
    ):
        """
        Initialize unified estimator.

        Args:
            model: Primary model
            method: Estimation method ('mc_dropout', 'ensemble', 'distance')
            n_samples: Number of samples for MC methods
            ensemble_models: List of models for ensemble method
            train_loader: Training data for distance-based method
        """
        self.method = method
        self.device = next(model.parameters()).device

        if method == 'mc_dropout':
            self.estimator = MCDropoutUncertainty(model, n_samples=n_samples)
        elif method == 'ensemble':
            if ensemble_models is None:
                raise ValueError("ensemble_models required for ensemble method")
            self.estimator = DeepEnsembleUncertainty(ensemble_models)
        elif method == 'distance':
            if train_loader is None:
                raise ValueError("train_loader required for distance method")
            self.estimator = DistanceBasedUncertainty(model, train_loader)
        else:
            raise ValueError(f"Unknown method: {method}")

        self.calibration_factor = 1.0

    def calibrate(
        self,
        val_loader: DataLoader,
        alpha: float = 0.05,
    ) -> None:
        """
        Calibrate uncertainty estimates using validation data.

        Args:
            val_loader: Validation data loader
            alpha: Desired miscoverage rate
        """
        logger.info("Calibrating uncertainty estimates...")

        predictions = []
        uncertainties = []
        targets = []

        for data in tqdm(val_loader, desc="Calibrating"):
            data = data.to(self.device)
            result = self.estimator.predict_with_uncertainty(data)

            if isinstance(result.mean, np.ndarray):
                predictions.extend(result.mean.flatten())
                uncertainties.extend(result.std.flatten())
            else:
                predictions.append(result.mean)
                uncertainties.append(result.std)

            targets.extend(data.y.cpu().numpy().flatten())

        predictions = np.array(predictions)
        uncertainties = np.array(uncertainties)
        targets = np.array(targets)

        # Compute conformal scaling factor
        analyzer = CalibrationAnalyzer()
        self.calibration_factor = analyzer.compute_conformal_interval(
            predictions, uncertainties, targets, alpha
        )

        logger.info(f"Calibration factor: {self.calibration_factor:.3f}")

    def predict_with_uncertainty(
        self,
        data: Union[Data, Batch],
    ) -> UncertaintyEstimate:
        """
        Make calibrated prediction with uncertainty.

        Args:
            data: Input graph(s)

        Returns:
            Calibrated UncertaintyEstimate
        """
        result = self.estimator.predict_with_uncertainty(data)

        # Apply calibration
        calibrated_std = result.std * self.calibration_factor

        return UncertaintyEstimate(
            mean=result.mean,
            std=calibrated_std,
            epistemic=result.epistemic * self.calibration_factor,
            aleatoric=result.aleatoric,
            confidence=1.0 / (1.0 + calibrated_std),
            lower=result.mean - 1.96 * calibrated_std,
            upper=result.mean + 1.96 * calibrated_std,
            coverage=0.95,
        )

    def evaluate_calibration(
        self,
        test_loader: DataLoader,
    ) -> CalibrationMetrics:
        """
        Evaluate calibration on test data.

        Args:
            test_loader: Test data loader

        Returns:
            CalibrationMetrics
        """
        predictions = []
        uncertainties = []
        targets = []

        for data in tqdm(test_loader, desc="Evaluating calibration"):
            data = data.to(self.device)
            result = self.predict_with_uncertainty(data)

            if isinstance(result.mean, np.ndarray):
                predictions.extend(result.mean.flatten())
                uncertainties.extend(result.std.flatten())
            else:
                predictions.append(result.mean)
                uncertainties.append(result.std)

            targets.extend(data.y.cpu().numpy().flatten())

        predictions = np.array(predictions)
        uncertainties = np.array(uncertainties)
        targets = np.array(targets)

        analyzer = CalibrationAnalyzer()
        return analyzer.compute_calibration_metrics(predictions, uncertainties, targets)
