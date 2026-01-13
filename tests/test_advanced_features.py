"""
Comprehensive tests for advanced feature extraction.

Tests topological, spectral, information-theoretic, and NTK features.
Author: Jose Santiago Echevarria
"""

import pytest
import numpy as np
import torch
from gnn_nas.data.advanced_features import (
    TopologicalFeatureExtractor,
    SpectralFeatureExtractor,
    InformationTheoreticFeatureExtractor,
    NTKFeatureExtractor,
    UnifiedFeatureExtractor,
    compute_advanced_node_features,
)


class TestTopologicalFeatureExtractor:
    """Test suite for TopologicalFeatureExtractor."""

    @pytest.fixture
    def extractor(self):
        return TopologicalFeatureExtractor()

    @pytest.fixture
    def simple_dag(self):
        """Simple DAG: 0 -> 1 -> 2"""
        adj = np.array([
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0]
        ])
        return adj

    @pytest.fixture
    def dag_with_skip(self):
        """DAG with skip connection: 0 -> 1 -> 2, 0 -> 2"""
        adj = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ])
        return adj

    def test_betti_numbers_simple_dag(self, extractor, simple_dag):
        """Test Betti numbers for simple connected DAG."""
        betti = extractor.compute_betti_numbers(simple_dag)
        assert betti.shape == (3,)
        assert betti[0] == 1  # One connected component

    def test_betti_numbers_with_skip(self, extractor, dag_with_skip):
        """Test Betti numbers for DAG with skip connection (cycle)."""
        betti = extractor.compute_betti_numbers(dag_with_skip)
        assert betti.shape == (3,)
        assert betti[0] == 1  # One connected component
        assert betti[1] >= 1  # At least one cycle due to skip connection

    def test_euler_characteristic(self, extractor, simple_dag):
        """Test Euler characteristic computation."""
        euler = extractor.compute_euler_characteristic(simple_dag)
        betti = extractor.compute_betti_numbers(simple_dag)
        expected = betti[0] - betti[1] + betti[2]
        assert euler == expected

    def test_persistence_statistics(self, extractor, simple_dag):
        """Test persistence statistics shape."""
        stats = extractor.compute_persistence_statistics(simple_dag)
        assert stats.shape == (6,)
        assert np.all(np.isfinite(stats))

    def test_extract_all_features(self, extractor, simple_dag):
        """Test full feature extraction."""
        features = extractor.extract_all_features(simple_dag)
        assert features.shape == (12,)
        assert np.all(np.isfinite(features))


class TestSpectralFeatureExtractor:
    """Test suite for SpectralFeatureExtractor."""

    @pytest.fixture
    def extractor(self):
        return SpectralFeatureExtractor()

    @pytest.fixture
    def connected_graph(self):
        """Fully connected 4-node graph."""
        adj = np.array([
            [0, 1, 1, 1],
            [1, 0, 1, 1],
            [1, 1, 0, 1],
            [1, 1, 1, 0]
        ])
        return adj

    @pytest.fixture
    def path_graph(self):
        """Path graph: 0 - 1 - 2 - 3"""
        adj = np.array([
            [0, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0]
        ])
        return adj

    def test_laplacian_spectrum_shape(self, extractor, connected_graph):
        """Test Laplacian spectrum shape."""
        spectrum = extractor.compute_laplacian_spectrum(connected_graph)
        assert spectrum.shape == (5,)

    def test_fiedler_value_connected(self, extractor, connected_graph):
        """Test Fiedler value for connected graph is positive."""
        fiedler = extractor.compute_fiedler_value(connected_graph)
        assert fiedler > 0

    def test_spectral_gap_positive(self, extractor, connected_graph):
        """Test spectral gap is non-negative."""
        gap = extractor.compute_spectral_gap(connected_graph)
        assert gap >= 0

    def test_heat_kernel_trace(self, extractor, connected_graph):
        """Test heat kernel trace computation."""
        traces = extractor.compute_heat_kernel_trace(connected_graph)
        assert traces.shape == (3,)
        assert np.all(traces > 0)  # Trace should be positive

    def test_cheeger_constant(self, extractor, connected_graph):
        """Test Cheeger constant approximation."""
        cheeger = extractor.compute_cheeger_constant_approx(connected_graph)
        assert cheeger >= 0

    def test_extract_all_features(self, extractor, connected_graph):
        """Test full feature extraction."""
        features = extractor.extract_all_features(connected_graph)
        assert features.shape == (14,)
        assert np.all(np.isfinite(features))


class TestInformationTheoreticFeatureExtractor:
    """Test suite for InformationTheoreticFeatureExtractor."""

    @pytest.fixture
    def extractor(self):
        return InformationTheoreticFeatureExtractor()

    @pytest.fixture
    def simple_graph(self):
        adj = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0]
        ])
        return adj

    def test_graph_entropy_bounds(self, extractor, simple_graph):
        """Test graph entropy is bounded."""
        entropy = extractor.compute_graph_entropy(simple_graph)
        assert entropy >= 0
        # Entropy should be bounded by log(n)
        n = simple_graph.shape[0]
        assert entropy <= np.log(n) + 1  # Allow small tolerance

    def test_structural_entropy(self, extractor, simple_graph):
        """Test structural entropy computation."""
        entropy = extractor.compute_structural_entropy(simple_graph)
        assert entropy >= 0

    def test_redundancy_index(self, extractor, simple_graph):
        """Test redundancy index computation."""
        redundancy = extractor.compute_redundancy_index(simple_graph)
        assert redundancy >= 0
        assert redundancy <= 10.0  # Capped at 10

    def test_extract_all_features(self, extractor, simple_graph):
        """Test full feature extraction."""
        features = extractor.extract_all_features(simple_graph)
        assert features.shape == (5,)
        assert np.all(np.isfinite(features))


class TestNTKFeatureExtractor:
    """Test suite for NTKFeatureExtractor."""

    @pytest.fixture
    def extractor(self):
        return NTKFeatureExtractor()

    @pytest.fixture
    def dag(self):
        """Simple DAG for testing."""
        adj = np.array([
            [0, 1, 0, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0]
        ])
        return adj

    def test_condition_number_positive(self, extractor, dag):
        """Test condition number is positive."""
        kappa = extractor.compute_approximate_condition_number(dag)
        assert kappa >= 1.0

    def test_trainability_score_bounded(self, extractor, dag):
        """Test trainability score is in [0, 1]."""
        score = extractor.compute_trainability_score(dag)
        assert 0 <= score <= 1

    def test_effective_depth(self, extractor, dag):
        """Test effective depth computation with proper topological sort."""
        depth = extractor.compute_effective_depth(dag)
        assert depth >= 0
        # For our 5-node DAG, max depth should be at most n-1
        assert depth <= dag.shape[0] - 1

    def test_gradient_flow_efficiency(self, extractor, dag):
        """Test gradient flow efficiency is computed."""
        efficiency = extractor.compute_gradient_flow_efficiency(dag)
        assert np.isfinite(efficiency)

    def test_extract_all_features(self, extractor, dag):
        """Test full feature extraction."""
        features = extractor.extract_all_features(dag)
        assert features.shape == (5,)
        assert np.all(np.isfinite(features))


class TestUnifiedFeatureExtractor:
    """Test suite for UnifiedFeatureExtractor."""

    @pytest.fixture
    def dag(self):
        """Sample architecture DAG."""
        adj = np.array([
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 0]
        ])
        return adj

    def test_all_extractors_enabled(self, dag):
        """Test with all feature types enabled."""
        extractor = UnifiedFeatureExtractor(
            use_topological=True,
            use_spectral=True,
            use_information=True,
            use_ntk=True
        )
        features = extractor.extract_concatenated_features(dag)
        expected_dim = 12 + 14 + 5 + 5  # 36
        assert features.shape == (expected_dim,)

    def test_selective_extraction(self, dag):
        """Test with only some feature types enabled."""
        extractor = UnifiedFeatureExtractor(
            use_topological=True,
            use_spectral=False,
            use_information=False,
            use_ntk=False
        )
        features = extractor.extract_concatenated_features(dag)
        assert features.shape == (12,)

    def test_feature_dimension_method(self):
        """Test get_feature_dimension method."""
        extractor = UnifiedFeatureExtractor()
        dim = extractor.get_feature_dimension()
        assert dim == 36

    def test_feature_names_method(self):
        """Test get_feature_names method."""
        extractor = UnifiedFeatureExtractor()
        names = extractor.get_feature_names()
        assert len(names) == 36


class TestAdvancedNodeFeatures:
    """Test compute_advanced_node_features function."""

    def test_node_features_shape(self):
        """Test node feature tensor shape."""
        adj = np.array([
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0]
        ])
        operations = ['input', 'conv3x3-bn-relu', 'output']

        features = compute_advanced_node_features(adj, operations)

        assert isinstance(features, torch.Tensor)
        assert features.shape[0] == 3  # 3 nodes
        assert features.shape[1] > 0  # Has features

    def test_node_features_finite(self):
        """Test all node features are finite."""
        adj = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ])
        operations = ['input', 'conv1x1-bn-relu', 'output']

        features = compute_advanced_node_features(adj, operations)

        assert torch.all(torch.isfinite(features))
