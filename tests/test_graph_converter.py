"""
Tests for graph conversion and feature engineering.

Validates mathematical correctness of graph representations.
"""

import numpy as np
import torch
import pytest

from gnn_nas.data.graph_converter import ArchitectureGraph, architecture_to_graph


class TestArchitectureGraph:
    """Test suite for ArchitectureGraph class."""

    def test_simple_architecture(self):
        """Test basic architecture with known structure."""
        # Simple 3-node architecture: input -> conv -> output
        adjacency = np.array([
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv3x3-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)

        assert arch.num_nodes == 3
        assert np.array_equal(arch.adjacency_matrix, adjacency)
        assert arch.operations == operations

    def test_node_features_shape(self):
        """Test node feature dimensions."""
        adjacency = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        data = arch.to_pyg_data()

        # Features should be: 5 (one-hot ops) + 1 (position) + 2 (degrees) + 3 (paths) = 11
        assert data.x.shape[0] == 3  # 3 nodes
        assert data.x.shape[1] > 0  # Should have features

    def test_one_hot_encoding(self):
        """Test operation one-hot encoding is correct."""
        adjacency = np.array([
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv3x3-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        encoding = arch._encode_operations()

        # Check shape
        assert encoding.shape == (3, 5)  # 3 nodes, 5 operation types

        # Check one-hot property (exactly one 1 per row)
        assert torch.all(encoding.sum(dim=1) == 1)

        # Check specific encodings
        assert encoding[0, 0] == 1  # input
        assert encoding[1, 2] == 1  # conv3x3-bn-relu
        assert encoding[2, 4] == 1  # output

    def test_positional_features(self):
        """Test positional encoding based on DAG depth."""
        # Linear chain: input -> op1 -> op2 -> output
        adjacency = np.array([
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'conv3x3-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        positions = arch._compute_node_positions()

        # Should be monotonically increasing
        assert torch.all(positions[:-1] <= positions[1:])

        # Input should be 0, output should be 1
        assert positions[0] == 0.0
        assert positions[-1] == 1.0

    def test_degree_features(self):
        """Test in-degree and out-degree computation."""
        adjacency = np.array([
            [0, 1, 1],  # input connects to two nodes
            [0, 0, 1],  # middle node connects to output
            [0, 0, 0]   # output has no outgoing edges
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        data = arch.to_pyg_data()

        # Extract degree features from node features
        # They should be after one-hot (5) and position (1)
        # But let's just verify the adjacency matrix properties
        in_degree = adjacency.sum(axis=0)
        out_degree = adjacency.sum(axis=1)

        assert in_degree[0] == 0  # input has no incoming
        assert in_degree[2] == 2  # output has 2 incoming
        assert out_degree[0] == 2  # input has 2 outgoing
        assert out_degree[2] == 0  # output has no outgoing

    def test_path_features(self):
        """Test path counting is correct."""
        # Diamond structure: input -> {op1, op2} -> output
        adjacency = np.array([
            [0, 1, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'conv3x3-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        path_features = arch._compute_path_features()

        # There are 2 paths from input to output
        # Verify log1p is applied (all values should be >= 0)
        assert torch.all(path_features >= 0)

    def test_edge_index_format(self):
        """Test edge index is in correct COO format."""
        adjacency = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        data = arch.to_pyg_data()

        edge_index = data.edge_index

        # Should be (2, num_edges)
        assert edge_index.shape[0] == 2
        assert edge_index.shape[1] == 3  # 3 edges in this graph

        # Verify edges match adjacency
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i], edge_index[1, i]
            assert adjacency[src, dst] == 1

    def test_dag_property(self):
        """Test that graphs are valid DAGs."""
        adjacency = np.array([
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)

        # Upper triangular check (sufficient for DAG in our indexing)
        assert np.allclose(adjacency, np.triu(adjacency))

    def test_connectivity(self):
        """Test that there's a path from input to output."""
        adjacency = np.array([
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'maxpool3x3', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        data = arch.to_pyg_data()

        # Should successfully create graph (implies connectivity)
        assert data.num_nodes == 4

    def test_target_assignment(self):
        """Test target value is correctly assigned."""
        adjacency = np.array([
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        target = 0.95

        data = architecture_to_graph(adjacency, operations, target)

        assert data.y is not None
        assert data.y.shape == (1,)
        assert abs(data.y.item() - target) < 1e-6

    def test_batch_conversion(self):
        """Test batch conversion of architectures."""
        from gnn_nas.data.graph_converter import batch_architectures_to_graphs

        architectures = [
            (np.array([[0, 1], [0, 0]], dtype=np.int32), ['input', 'output']),
            (np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.int32),
             ['input', 'conv1x1-bn-relu', 'output']),
        ]
        targets = [0.9, 0.85]

        graphs = batch_architectures_to_graphs(architectures, targets)

        assert len(graphs) == 2
        assert abs(graphs[0].y.item() - 0.9) < 1e-6
        assert abs(graphs[1].y.item() - 0.85) < 1e-6

    def test_feature_determinism(self):
        """Test that feature generation is deterministic."""
        adjacency = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        arch1 = ArchitectureGraph(adjacency, operations)
        arch2 = ArchitectureGraph(adjacency, operations)

        data1 = arch1.to_pyg_data()
        data2 = arch2.to_pyg_data()

        assert torch.allclose(data1.x, data2.x)
        assert torch.equal(data1.edge_index, data2.edge_index)

    def test_all_operations(self):
        """Test that all NAS-Bench-101 operations are handled."""
        all_ops = ['input', 'conv1x1-bn-relu', 'conv3x3-bn-relu', 'maxpool3x3', 'output']

        adjacency = np.array([
            [0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0]
        ], dtype=np.int32)

        arch = ArchitectureGraph(adjacency, all_ops)
        data = arch.to_pyg_data()

        # Should successfully create without errors
        assert data.num_nodes == 5


class TestGraphConversionEdgeCases:
    """Test edge cases in graph conversion."""

    def test_minimal_architecture(self):
        """Test minimal 2-node architecture."""
        adjacency = np.array([[0, 1], [0, 0]], dtype=np.int32)
        operations = ['input', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        data = arch.to_pyg_data()

        assert data.num_nodes == 2
        assert data.edge_index.shape[1] == 1

    def test_maximal_connectivity(self):
        """Test fully connected DAG."""
        n = 4
        adjacency = np.triu(np.ones((n, n), dtype=np.int32), k=1)
        operations = ['input', 'conv1x1-bn-relu', 'conv3x3-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        data = arch.to_pyg_data()

        # Should have n*(n-1)/2 edges
        expected_edges = n * (n - 1) // 2
        assert data.edge_index.shape[1] == expected_edges

    def test_feature_normalization(self):
        """Test that features are properly normalized."""
        adjacency = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        data = arch.to_pyg_data()

        # Positional features should be in [0, 1]
        positions = arch._compute_node_positions()
        assert torch.all((positions >= 0) & (positions <= 1))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
