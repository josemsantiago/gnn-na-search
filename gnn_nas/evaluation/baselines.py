"""
Baseline predictors for neural architecture performance prediction.

These baselines use flat feature vectors extracted from architecture graphs
and predict performance using classical ML models (Random Forest, XGBoost, MLP).
They serve as comparison points to evaluate the value of GNN-based predictors.

Author: Jose Santiago Echevarria
"""

import numpy as np
from typing import Dict, List, Optional, Union
from abc import ABC, abstractmethod

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from gnn_nas.training.metrics import compute_metrics


class FlatFeatureExtractor:
    """
    Extract flat numpy feature vectors from PyG Data objects.

    Converts graph-structured architecture representations into fixed-length
    feature vectors suitable for classical ML models. Features include:
      - Flattened adjacency matrix (upper triangle to avoid redundancy)
      - Node feature statistics: mean, sum, and max pooling across nodes

    Args:
        use_upper_triangle: If True, only extract upper triangle of adjacency
            matrix to avoid redundant symmetric entries.
    """

    def __init__(self, max_nodes: int = 7, use_upper_triangle: bool = True):
        self.max_nodes = max_nodes
        self.use_upper_triangle = use_upper_triangle

    def extract(self, data) -> np.ndarray:
        """
        Extract a fixed-length flat feature vector from a single PyG Data object.

        Pads adjacency to max_nodes x max_nodes to ensure consistent feature
        dimensions across graphs of different sizes (critical for NAS-Bench-101
        where architectures have 2-7 nodes).

        Args:
            data: A PyG Data object with attributes `edge_index`, `x`,
                and `num_nodes`.

        Returns:
            1-D numpy array of extracted features (fixed length).
        """
        num_nodes = data.num_nodes
        n = self.max_nodes

        # --- Adjacency features (padded to max_nodes x max_nodes) ---
        adj = np.zeros((n, n), dtype=np.float32)
        edge_index = data.edge_index.cpu().numpy()
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i], edge_index[1, i]
            if src < n and dst < n:
                adj[src, dst] = 1.0

        if self.use_upper_triangle:
            adj_features = adj[np.triu_indices(n)].flatten()
        else:
            adj_features = adj.flatten()

        # --- Node features (pooled to fixed length) ---
        if data.x is not None:
            x = data.x.cpu().numpy().astype(np.float32)
            node_mean = x.mean(axis=0)
            node_sum = x.sum(axis=0)
            node_max = x.max(axis=0)
            # Also include num_nodes as a feature
            node_features = np.concatenate([node_mean, node_sum, node_max, [num_nodes / n]])
        else:
            node_features = np.array([num_nodes / n], dtype=np.float32)

        return np.concatenate([adj_features, node_features])

    def extract_batch(self, graphs: List) -> np.ndarray:
        """
        Extract features for a list of PyG Data objects.

        Args:
            graphs: List of PyG Data objects.

        Returns:
            2-D numpy array of shape (n_graphs, n_features).
        """
        features = [self.extract(g) for g in graphs]
        return np.vstack(features)


class BaseBaseline(ABC):
    """
    Abstract base class for flat-feature baseline predictors.

    All baselines share the same interface: extract flat features from
    architecture graphs, then fit / predict using a scikit-learn estimator.
    """

    def __init__(self, normalize: bool = True, random_state: int = 42):
        self.extractor = FlatFeatureExtractor()
        self.normalize = normalize
        self.scaler = StandardScaler() if normalize else None
        self.random_state = random_state
        self.model = self._build_model()

    @abstractmethod
    def _build_model(self):
        """Return the underlying scikit-learn estimator."""
        ...

    def fit(self, train_graphs: List, train_targets: np.ndarray) -> "BaseBaseline":
        """
        Fit the baseline model on training architecture graphs.

        Args:
            train_graphs: List of PyG Data objects.
            train_targets: 1-D array of target performance values.

        Returns:
            self
        """
        X = self.extractor.extract_batch(train_graphs)
        y = np.asarray(train_targets).flatten()

        if self.normalize:
            X = self.scaler.fit_transform(X)

        self.model.fit(X, y)
        return self

    def predict(self, graphs: List) -> np.ndarray:
        """
        Predict performance for a list of architecture graphs.

        Args:
            graphs: List of PyG Data objects.

        Returns:
            1-D numpy array of predicted performance values.
        """
        X = self.extractor.extract_batch(graphs)

        if self.normalize:
            X = self.scaler.transform(X)

        return self.model.predict(X)

    def fit_and_evaluate(
        self,
        train_graphs: List,
        train_targets: np.ndarray,
        test_graphs: List,
        test_targets: np.ndarray,
        prefix: str = "",
    ) -> Dict[str, float]:
        """
        Fit on training data, predict on test data, and return metrics.

        Args:
            train_graphs: Training PyG Data objects.
            train_targets: Training target values.
            test_graphs: Test PyG Data objects.
            test_targets: Test target values.
            prefix: Optional prefix for metric keys.

        Returns:
            Dictionary of evaluation metrics (see `compute_metrics`).
        """
        self.fit(train_graphs, train_targets)
        predictions = self.predict(test_graphs)
        return compute_metrics(predictions, np.asarray(test_targets).flatten(), prefix=prefix)


class RandomForestBaseline(BaseBaseline):
    """
    Random Forest baseline for architecture performance prediction.

    Args:
        n_estimators: Number of trees in the forest.
        max_depth: Maximum tree depth (None for unlimited).
        normalize: Whether to standardise input features.
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        normalize: bool = True,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        super().__init__(normalize=normalize, random_state=random_state)

    def _build_model(self):
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
        )


class XGBoostBaseline(BaseBaseline):
    """
    Gradient Boosting baseline for architecture performance prediction.

    Uses XGBRegressor when xgboost is installed; falls back to scikit-learn's
    GradientBoostingRegressor otherwise.

    Args:
        n_estimators: Number of boosting rounds.
        max_depth: Maximum tree depth.
        learning_rate: Step-size shrinkage.
        normalize: Whether to standardise input features.
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        normalize: bool = True,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self._using_xgboost: bool = False
        super().__init__(normalize=normalize, random_state=random_state)

    def _build_model(self):
        try:
            from xgboost import XGBRegressor

            self._using_xgboost = True
            return XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=0,
            )
        except ImportError:
            self._using_xgboost = False
            return GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )

    @property
    def backend_name(self) -> str:
        """Return the name of the underlying boosting library."""
        return "xgboost" if self._using_xgboost else "sklearn.GradientBoosting"


class MLPBaseline(BaseBaseline):
    """
    Multi-Layer Perceptron baseline for architecture performance prediction.

    Args:
        hidden_layer_sizes: Tuple of hidden layer widths.
        max_iter: Maximum number of training iterations.
        normalize: Whether to standardise input features.
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple = (256, 128, 64),
        max_iter: int = 500,
        normalize: bool = True,
        random_state: int = 42,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        super().__init__(normalize=normalize, random_state=random_state)

    def _build_model(self):
        return MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )
