"""
Explainability Module for GNN-NAS.

This module provides tools to understand and explain model predictions:
1. Feature Attribution: Which features drive predictions
2. Error Analysis: Categorize and understand prediction failures
3. Architecture Similarity: Find similar architectures in embedding space
4. Attention Visualization: Visualize attention weights (for GAT)
5. Prediction Confidence: Estimate uncertainty in predictions

These tools are essential for:
- Understanding model behavior
- Identifying failure modes
- Building trust in predictions
- Guiding architecture design

Author: Jose Santiago Echevarria
Date: January 2025
"""

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
from collections import defaultdict
import logging
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from gnn_nas.models.base import BaseGNNPredictor
from gnn_nas.constants import NASBench101, MetricNames


logger = logging.getLogger(__name__)


@dataclass
class PredictionExplanation:
    """
    Container for a single prediction explanation.

    Attributes:
        prediction: Predicted value
        confidence: Confidence estimate (0-1)
        feature_importance: Importance scores for each feature
        similar_architectures: List of similar architecture hashes
        error_category: Category of prediction error (if applicable)
    """
    prediction: float
    confidence: float
    feature_importance: Dict[str, float]
    similar_architectures: List[Tuple[str, float]]  # (hash, similarity)
    error_category: Optional[str] = None
    ground_truth: Optional[float] = None


class GradientFeatureImportance:
    """
    Compute feature importance using gradient-based attribution.

    Uses integrated gradients or simple gradient magnitudes to determine
    which input features most influence the prediction.
    """

    def __init__(self, model: BaseGNNPredictor, device: str = 'cpu'):
        """
        Initialize gradient feature importance.

        Args:
            model: Trained GNN model
            device: Device to use
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def compute_gradients(
        self,
        data: Data,
    ) -> torch.Tensor:
        """
        Compute gradients of output with respect to input features.

        Args:
            data: Input graph

        Returns:
            Gradient tensor of same shape as input features
        """
        data = data.to(self.device)
        data.x.requires_grad_(True)

        # Forward pass
        output = self.model(data)

        # Backward pass
        self.model.zero_grad()
        output.sum().backward()

        # Get gradients
        gradients = data.x.grad.detach()

        return gradients

    def compute_importance(
        self,
        data: Data,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Compute feature importance scores.

        Args:
            data: Input graph
            feature_names: Names for each feature dimension

        Returns:
            Dictionary mapping feature names to importance scores
        """
        gradients = self.compute_gradients(data)

        # Aggregate gradients across nodes
        # Use absolute mean gradient as importance
        importance = torch.abs(gradients).mean(dim=0).cpu().numpy()

        # Normalize
        importance = importance / (importance.sum() + 1e-8)

        # Create named dictionary
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importance))]

        return {name: float(imp) for name, imp in zip(feature_names, importance)}

    def compute_integrated_gradients(
        self,
        data: Data,
        steps: int = 50,
        baseline: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute integrated gradients for more robust attribution.

        Integrated gradients accumulate gradients along the path from
        a baseline to the actual input, providing more stable attributions.

        Args:
            data: Input graph
            steps: Number of integration steps
            baseline: Baseline input (default: zeros)

        Returns:
            Integrated gradient tensor
        """
        data = data.to(self.device)

        if baseline is None:
            baseline = torch.zeros_like(data.x)
        else:
            baseline = baseline.to(self.device)

        # Create interpolated inputs
        scaled_inputs = [
            baseline + (float(i) / steps) * (data.x - baseline)
            for i in range(steps + 1)
        ]

        # Compute gradients at each step
        gradients = []
        for scaled_input in scaled_inputs:
            data_copy = data.clone()
            data_copy.x = scaled_input
            data_copy.x.requires_grad_(True)

            output = self.model(data_copy)
            self.model.zero_grad()
            output.sum().backward()

            gradients.append(data_copy.x.grad.detach())

        # Average gradients (Riemann approximation)
        avg_gradients = torch.stack(gradients).mean(dim=0)

        # Multiply by input difference
        integrated_grads = (data.x - baseline) * avg_gradients

        return integrated_grads


class ErrorAnalyzer:
    """
    Analyze and categorize prediction errors.

    Provides insights into:
    - Where the model fails
    - Error patterns by architecture properties
    - Systematic biases
    """

    # Error categories
    CATEGORIES = [
        'accurate',           # Error < 0.01
        'small_error',        # 0.01 <= Error < 0.05
        'moderate_error',     # 0.05 <= Error < 0.10
        'large_error',        # Error >= 0.10
        'rank_swap_minor',    # Rank swap within 1%
        'rank_swap_major',    # Rank swap > 1%
    ]

    def __init__(
        self,
        model: BaseGNNPredictor,
        device: str = 'cpu',
    ):
        """
        Initialize error analyzer.

        Args:
            model: Trained GNN model
            device: Device to use
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def analyze_errors(
        self,
        data_loader,
        return_details: bool = True,
    ) -> Dict[str, Any]:
        """
        Comprehensive error analysis on a dataset.

        Args:
            data_loader: Data loader with graphs
            return_details: Whether to return per-sample details

        Returns:
            Dictionary with error analysis results
        """
        all_predictions = []
        all_targets = []
        all_errors = []
        all_hashes = []
        all_num_nodes = []
        all_num_edges = []

        with torch.no_grad():
            for batch in data_loader:
                batch = batch.to(self.device)
                predictions = self.model(batch).squeeze().cpu().numpy()
                targets = batch.y.squeeze().cpu().numpy()

                # Handle single sample case
                if predictions.ndim == 0:
                    predictions = [predictions.item()]
                    targets = [targets.item()]

                all_predictions.extend(predictions)
                all_targets.extend(targets)
                all_errors.extend(np.abs(predictions - targets))

                # Get architecture properties
                if hasattr(batch, 'arch_hash'):
                    if isinstance(batch.arch_hash, str):
                        all_hashes.append(batch.arch_hash)
                    else:
                        all_hashes.extend(batch.arch_hash)

                # Node/edge counts per graph
                if hasattr(batch, 'ptr'):
                    # Batched data
                    for i in range(len(batch.ptr) - 1):
                        start, end = batch.ptr[i], batch.ptr[i + 1]
                        all_num_nodes.append(end - start)
                else:
                    all_num_nodes.append(batch.num_nodes)

        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_errors = np.array(all_errors)

        # Categorize errors
        categories = self._categorize_errors(all_predictions, all_targets, all_errors)

        # Compute statistics by category
        category_stats = {}
        for cat in set(categories):
            mask = np.array(categories) == cat
            if mask.sum() > 0:
                category_stats[cat] = {
                    'count': int(mask.sum()),
                    'percentage': float(mask.mean() * 100),
                    'mean_error': float(all_errors[mask].mean()),
                    'std_error': float(all_errors[mask].std()),
                }

        # Error by architecture size
        size_analysis = self._analyze_by_size(
            all_predictions, all_targets, all_errors, all_num_nodes
        )

        # Error by target range
        range_analysis = self._analyze_by_target_range(
            all_predictions, all_targets, all_errors
        )

        results = {
            'total_samples': len(all_predictions),
            'mean_absolute_error': float(all_errors.mean()),
            'std_absolute_error': float(all_errors.std()),
            'max_error': float(all_errors.max()),
            'median_error': float(np.median(all_errors)),
            'category_stats': category_stats,
            'size_analysis': size_analysis,
            'range_analysis': range_analysis,
        }

        if return_details:
            results['predictions'] = all_predictions.tolist()
            results['targets'] = all_targets.tolist()
            results['errors'] = all_errors.tolist()
            results['categories'] = categories
            results['num_nodes'] = all_num_nodes

        return results

    def _categorize_errors(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        errors: np.ndarray,
    ) -> List[str]:
        """Categorize each prediction error."""
        categories = []

        for pred, target, error in zip(predictions, targets, errors):
            if error < 0.01:
                cat = 'accurate'
            elif error < 0.05:
                cat = 'small_error'
            elif error < 0.10:
                cat = 'moderate_error'
            else:
                cat = 'large_error'

            categories.append(cat)

        return categories

    def _analyze_by_size(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        errors: np.ndarray,
        num_nodes: List[int],
    ) -> Dict[str, Any]:
        """Analyze errors by architecture size."""
        if not num_nodes:
            return {}

        num_nodes = np.array(num_nodes[:len(errors)])

        # Group by size
        size_errors = defaultdict(list)
        for n, e in zip(num_nodes, errors):
            size_errors[int(n)].append(e)

        return {
            str(size): {
                'count': len(errs),
                'mean_error': float(np.mean(errs)),
                'std_error': float(np.std(errs)),
            }
            for size, errs in sorted(size_errors.items())
        }

    def _analyze_by_target_range(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        errors: np.ndarray,
    ) -> Dict[str, Any]:
        """Analyze errors by target value range."""
        # Define ranges
        ranges = [
            ('bottom_10%', np.percentile(targets, 0), np.percentile(targets, 10)),
            ('bottom_25%', np.percentile(targets, 10), np.percentile(targets, 25)),
            ('middle_50%', np.percentile(targets, 25), np.percentile(targets, 75)),
            ('top_25%', np.percentile(targets, 75), np.percentile(targets, 90)),
            ('top_10%', np.percentile(targets, 90), np.percentile(targets, 100)),
        ]

        range_stats = {}
        for name, low, high in ranges:
            mask = (targets >= low) & (targets < high if name != 'top_10%' else targets <= high)
            if mask.sum() > 0:
                range_stats[name] = {
                    'count': int(mask.sum()),
                    'mean_error': float(errors[mask].mean()),
                    'std_error': float(errors[mask].std()),
                    'target_range': [float(low), float(high)],
                }

        return range_stats


class ArchitectureSimilarity:
    """
    Find and analyze similar architectures in embedding space.

    Uses the learned graph embeddings to find architectures
    with similar representations.
    """

    def __init__(
        self,
        model: BaseGNNPredictor,
        device: str = 'cpu',
    ):
        """
        Initialize similarity analyzer.

        Args:
            model: Trained GNN model
            device: Device to use
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()

        self.embeddings: Optional[np.ndarray] = None
        self.arch_hashes: List[str] = []
        self.targets: Optional[np.ndarray] = None
        self.nn_index: Optional[NearestNeighbors] = None

    def build_index(
        self,
        data_loader,
        batch_size: int = 256,
    ) -> None:
        """
        Build nearest neighbor index from dataset.

        Args:
            data_loader: Data loader with graphs
            batch_size: Not used (for API consistency)
        """
        logger.info("Building embedding index...")

        all_embeddings = []
        all_hashes = []
        all_targets = []

        with torch.no_grad():
            for batch in data_loader:
                batch = batch.to(self.device)

                # Get embeddings (before output head)
                embeddings = self.model.get_embeddings(batch)
                embeddings = embeddings.cpu().numpy()

                all_embeddings.append(embeddings)

                # Store hashes if available
                if hasattr(batch, 'arch_hash'):
                    if isinstance(batch.arch_hash, str):
                        all_hashes.append(batch.arch_hash)
                    else:
                        all_hashes.extend(batch.arch_hash)

                # Store targets
                targets = batch.y.squeeze().cpu().numpy()
                if targets.ndim == 0:
                    all_targets.append(targets.item())
                else:
                    all_targets.extend(targets.tolist())

        self.embeddings = np.vstack(all_embeddings)
        self.arch_hashes = all_hashes
        self.targets = np.array(all_targets)

        # Build nearest neighbor index
        self.nn_index = NearestNeighbors(n_neighbors=10, metric='cosine')
        self.nn_index.fit(self.embeddings)

        logger.info(f"Built index with {len(self.embeddings)} architectures")

    def find_similar(
        self,
        data: Data,
        k: int = 5,
    ) -> List[Tuple[int, float, Optional[float]]]:
        """
        Find k most similar architectures.

        Args:
            data: Query graph
            k: Number of neighbors

        Returns:
            List of (index, similarity, target) tuples
        """
        if self.nn_index is None:
            raise RuntimeError("Index not built. Call build_index first.")

        # Get embedding
        with torch.no_grad():
            data = data.to(self.device)
            embedding = self.model.get_embeddings(data).cpu().numpy()

        # Find neighbors
        distances, indices = self.nn_index.kneighbors(embedding, n_neighbors=k)

        # Convert distances to similarities (cosine)
        similarities = 1 - distances[0]

        results = []
        for idx, sim in zip(indices[0], similarities):
            target = self.targets[idx] if self.targets is not None else None
            results.append((int(idx), float(sim), target))

        return results

    def get_embedding_visualization(
        self,
        method: str = 'pca',
        n_components: int = 2,
        sample_size: int = 5000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get 2D visualization of embedding space.

        Args:
            method: Dimensionality reduction method ('pca' or 'tsne')
            n_components: Number of dimensions
            sample_size: Number of samples for visualization

        Returns:
            Tuple of (reduced_embeddings, targets)
        """
        if self.embeddings is None:
            raise RuntimeError("Index not built. Call build_index first.")

        # Sample if too large
        if len(self.embeddings) > sample_size:
            indices = np.random.choice(len(self.embeddings), sample_size, replace=False)
            embeddings = self.embeddings[indices]
            targets = self.targets[indices] if self.targets is not None else None
        else:
            embeddings = self.embeddings
            targets = self.targets

        # Reduce dimensions
        if method == 'pca':
            reducer = PCA(n_components=n_components)
        elif method == 'tsne':
            reducer = TSNE(n_components=n_components, perplexity=30)
        else:
            raise ValueError(f"Unknown method: {method}")

        reduced = reducer.fit_transform(embeddings)

        return reduced, targets


class PredictionExplainer:
    """
    High-level interface for explaining predictions.

    Combines multiple explainability tools into a unified API.
    """

    def __init__(
        self,
        model: BaseGNNPredictor,
        data_loader=None,
        device: str = 'cpu',
        feature_names: Optional[List[str]] = None,
    ):
        """
        Initialize prediction explainer.

        Args:
            model: Trained GNN model
            data_loader: Data loader for building similarity index
            device: Device to use
            feature_names: Names for input features
        """
        self.model = model.to(device)
        self.device = device
        self.feature_names = feature_names

        # Initialize components
        self.gradient_importance = GradientFeatureImportance(model, device)
        self.error_analyzer = ErrorAnalyzer(model, device)
        self.similarity = ArchitectureSimilarity(model, device)

        # Build similarity index if data provided
        if data_loader is not None:
            self.similarity.build_index(data_loader)

    def explain(
        self,
        data: Data,
        ground_truth: Optional[float] = None,
        include_similar: bool = True,
        num_similar: int = 5,
    ) -> PredictionExplanation:
        """
        Generate complete explanation for a prediction.

        Args:
            data: Input graph
            ground_truth: True target value (if known)
            include_similar: Whether to include similar architectures
            num_similar: Number of similar architectures to include

        Returns:
            PredictionExplanation object
        """
        data = data.to(self.device)

        # Get prediction
        with torch.no_grad():
            prediction = self.model(data).item()

        # Get feature importance
        importance = self.gradient_importance.compute_importance(
            data, self.feature_names
        )

        # Get similar architectures
        similar = []
        if include_similar and self.similarity.nn_index is not None:
            similar_results = self.similarity.find_similar(data, k=num_similar)
            similar = [(str(idx), float(sim)) for idx, sim, _ in similar_results]

        # Compute confidence (based on similarity to training data)
        confidence = self._estimate_confidence(data)

        # Determine error category if ground truth provided
        error_category = None
        if ground_truth is not None:
            error = abs(prediction - ground_truth)
            if error < 0.01:
                error_category = 'accurate'
            elif error < 0.05:
                error_category = 'small_error'
            elif error < 0.10:
                error_category = 'moderate_error'
            else:
                error_category = 'large_error'

        return PredictionExplanation(
            prediction=prediction,
            confidence=confidence,
            feature_importance=importance,
            similar_architectures=similar,
            error_category=error_category,
            ground_truth=ground_truth,
        )

    def _estimate_confidence(self, data: Data) -> float:
        """
        Estimate prediction confidence.

        Uses distance to nearest training examples as proxy for confidence.
        """
        if self.similarity.nn_index is None:
            return 0.5  # Default confidence

        # Get nearest neighbors
        similar = self.similarity.find_similar(data, k=5)

        # Use average similarity as confidence
        similarities = [sim for _, sim, _ in similar]
        confidence = float(np.mean(similarities))

        return confidence

    def batch_explain(
        self,
        data_loader,
    ) -> List[PredictionExplanation]:
        """
        Generate explanations for a batch of inputs.

        Args:
            data_loader: Data loader with graphs

        Returns:
            List of PredictionExplanation objects
        """
        explanations = []

        for batch in data_loader:
            # Process one at a time for individual explanations
            batch_list = batch.to_data_list() if hasattr(batch, 'to_data_list') else [batch]

            for data in batch_list:
                ground_truth = data.y.item() if hasattr(data, 'y') else None
                explanation = self.explain(data, ground_truth)
                explanations.append(explanation)

        return explanations
