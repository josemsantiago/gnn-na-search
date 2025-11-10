"""
Architecture Predictor wrapper for using trained GNN models in search.
"""

import torch
import torch.nn as nn
from typing import List, Tuple
import numpy as np

from gnn_nas.data.graph_converter import architecture_to_graph


class ArchitecturePredictor:
    """
    Wrapper for trained GNN predictor to evaluate architectures.

    This class provides a convenient interface for architecture search
    algorithms to query predicted performance without training.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'auto',
        denormalize_fn=None
    ):
        """
        Initialize predictor.

        Args:
            model: Trained GNN model
            device: Device to run predictions on
            denormalize_fn: Function to denormalize predictions
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()
        self.denormalize_fn = denormalize_fn

        self.prediction_cache = {}
        self.num_predictions = 0

    def predict(
        self,
        adjacency_matrix: np.ndarray,
        operations: List[str]
    ) -> float:
        """
        Predict performance for a single architecture.

        Args:
            adjacency_matrix: Architecture adjacency matrix
            operations: List of operations

        Returns:
            Predicted performance (higher is better)
        """
        # Check cache
        cache_key = self._get_cache_key(adjacency_matrix, operations)
        if cache_key in self.prediction_cache:
            return self.prediction_cache[cache_key]

        # Convert to graph
        graph = architecture_to_graph(adjacency_matrix, operations, target=None)
        graph = graph.to(self.device)

        # Predict
        with torch.no_grad():
            prediction = self.model(graph).item()

        # Denormalize if needed
        if self.denormalize_fn is not None:
            prediction = self.denormalize_fn(prediction)

        # Cache result
        self.prediction_cache[cache_key] = prediction
        self.num_predictions += 1

        return prediction

    def predict_batch(
        self,
        architectures: List[Tuple[np.ndarray, List[str]]]
    ) -> List[float]:
        """
        Predict performance for multiple architectures.

        Args:
            architectures: List of (adjacency_matrix, operations) tuples

        Returns:
            List of predicted performances
        """
        predictions = []

        # Separate cached and uncached
        uncached_indices = []
        uncached_architectures = []

        for i, (adj, ops) in enumerate(architectures):
            cache_key = self._get_cache_key(adj, ops)
            if cache_key in self.prediction_cache:
                predictions.append(self.prediction_cache[cache_key])
            else:
                predictions.append(None)
                uncached_indices.append(i)
                uncached_architectures.append((adj, ops))

        # Predict uncached in batch
        if uncached_architectures:
            from torch_geometric.data import Batch

            # Convert to graphs
            graphs = [
                architecture_to_graph(adj, ops, target=None)
                for adj, ops in uncached_architectures
            ]

            # Batch graphs
            batch = Batch.from_data_list(graphs).to(self.device)

            # Predict
            with torch.no_grad():
                batch_predictions = self.model(batch).cpu().numpy().flatten()

            # Denormalize if needed
            if self.denormalize_fn is not None:
                batch_predictions = [
                    self.denormalize_fn(p) for p in batch_predictions
                ]

            # Update results and cache
            for i, idx in enumerate(uncached_indices):
                pred = float(batch_predictions[i])
                predictions[idx] = pred

                # Cache
                adj, ops = architectures[idx]
                cache_key = self._get_cache_key(adj, ops)
                self.prediction_cache[cache_key] = pred

            self.num_predictions += len(uncached_architectures)

        return predictions

    def _get_cache_key(self, adjacency_matrix: np.ndarray, operations: List[str]) -> str:
        """Generate cache key for an architecture."""
        adj_str = adjacency_matrix.tobytes()
        ops_str = '-'.join(operations)
        return f"{adj_str}:{ops_str}"

    def get_num_predictions(self) -> int:
        """Get total number of predictions made."""
        return self.num_predictions

    def clear_cache(self):
        """Clear prediction cache."""
        self.prediction_cache.clear()

    def get_cache_size(self) -> int:
        """Get number of cached predictions."""
        return len(self.prediction_cache)
