"""
Graph Converter: Transform neural architecture specifications into graph representations.

This module handles the conversion of NAS-Bench-101 architecture matrices and operations
into PyTorch Geometric Data objects suitable for GNN processing.
"""

import numpy as np
import torch
from torch_geometric.data import Data
from typing import List, Tuple, Dict, Optional
import networkx as nx


class ArchitectureGraph:
    """
    Represents a neural architecture as a directed acyclic graph (DAG).

    In NAS-Bench-101, architectures are represented as:
    - Adjacency matrix: Binary matrix indicating connections between operations
    - Operations list: List of operation types at each node

    This class converts these representations into graph structures suitable for GNNs.
    """

    # Operation vocabulary for NAS-Bench-101
    OPERATIONS = [
        'input',
        'conv1x1-bn-relu',
        'conv3x3-bn-relu',
        'maxpool3x3',
        'output'
    ]

    def __init__(self, adjacency_matrix: np.ndarray, operations: List[str]):
        """
        Initialize architecture graph.

        Args:
            adjacency_matrix: Binary adjacency matrix (N x N)
            operations: List of operation names (length N)
        """
        self.adjacency_matrix = adjacency_matrix
        self.operations = operations
        self.num_nodes = len(operations)

        # Validate
        if adjacency_matrix.shape[0] != adjacency_matrix.shape[1]:
            raise ValueError(
                f"Adjacency matrix must be square, got shape {adjacency_matrix.shape}"
            )
        if adjacency_matrix.shape[0] != len(operations):
            raise ValueError(
                f"Adjacency matrix size ({adjacency_matrix.shape[0]}) must match "
                f"number of operations ({len(operations)})"
            )
        if operations[0] != 'input' or operations[-1] != 'output':
            raise ValueError(
                f"Operations must start with 'input' and end with 'output', "
                f"got '{operations[0]}' and '{operations[-1]}'"
            )

    def to_pyg_data(self, target: Optional[float] = None) -> Data:
        """
        Convert to PyTorch Geometric Data object.

        Args:
            target: Optional target value (e.g., validation accuracy)

        Returns:
            PyTorch Geometric Data object
        """
        # Create node features
        node_features = self._create_node_features()

        # Create edge index and edge features
        edge_index, edge_attr = self._create_edges()

        # Create data object
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=self.num_nodes
        )

        if target is not None:
            data.y = torch.tensor([target], dtype=torch.float32)

        # Note: We don't add adjacency_matrix and operations as attributes
        # because they have variable sizes and can't be batched by PyG.
        # If needed, these can be accessed from the original ArchitectureGraph object.

        return data

    def _create_node_features(self) -> torch.Tensor:
        """
        Create node feature matrix.

        Features include:
        - One-hot encoding of operation type
        - Positional encoding (normalized depth in DAG)
        - In-degree and out-degree
        - Path-based features

        Returns:
            Node feature matrix (num_nodes x feature_dim)
        """
        features_list = []

        # One-hot encoding of operations
        operation_encoding = self._encode_operations()
        features_list.append(operation_encoding)

        # Positional features
        positions = self._compute_node_positions()
        features_list.append(positions.unsqueeze(1))

        # Degree features
        in_degree = self.adjacency_matrix.sum(axis=0)
        out_degree = self.adjacency_matrix.sum(axis=1)
        degrees = np.stack([in_degree, out_degree], axis=1)
        features_list.append(torch.from_numpy(degrees).float())

        # Path-based features
        path_features = self._compute_path_features()
        features_list.append(path_features)

        # Concatenate all features
        node_features = torch.cat(features_list, dim=1)

        return node_features

    def _encode_operations(self) -> torch.Tensor:
        """One-hot encode operation types."""
        encoding = torch.zeros(self.num_nodes, len(self.OPERATIONS))
        for i, op in enumerate(self.operations):
            op_idx = self.OPERATIONS.index(op)
            encoding[i, op_idx] = 1.0
        return encoding

    def _compute_node_positions(self) -> torch.Tensor:
        """
        Compute normalized positions based on topological ordering.
        This captures the depth of each node in the DAG.
        """
        # Topological sort to get depth
        G = nx.DiGraph(self.adjacency_matrix)

        # Compute longest path from input
        depths = np.zeros(self.num_nodes)
        for node in nx.topological_sort(G):
            if node == 0:  # input node
                depths[node] = 0
            else:
                # Maximum depth of predecessors + 1
                predecessors = list(G.predecessors(node))
                if predecessors:
                    depths[node] = max(depths[p] for p in predecessors) + 1

        # Normalize to [0, 1]
        if depths.max() > 0:
            depths = depths / depths.max()

        return torch.from_numpy(depths).float()

    def _compute_path_features(self) -> torch.Tensor:
        """
        Compute path-based features:
        - Number of paths from input to this node
        - Number of paths from this node to output
        - Total number of paths through this node
        """
        G = nx.DiGraph(self.adjacency_matrix)

        num_nodes = self.num_nodes
        input_node, output_node = 0, num_nodes - 1

        # Paths from input
        paths_from_input = np.zeros(num_nodes)
        paths_from_input[input_node] = 1

        for node in nx.topological_sort(G):
            if node == input_node:
                continue
            predecessors = list(G.predecessors(node))
            paths_from_input[node] = sum(paths_from_input[p] for p in predecessors)

        # Paths to output (reverse topological order)
        paths_to_output = np.zeros(num_nodes)
        paths_to_output[output_node] = 1

        for node in reversed(list(nx.topological_sort(G))):
            if node == output_node:
                continue
            successors = list(G.successors(node))
            paths_to_output[node] = sum(paths_to_output[s] for s in successors)

        # Total paths through node
        total_paths = paths_from_input * paths_to_output

        # Log transform and normalize
        paths_from_input = np.log1p(paths_from_input)
        paths_to_output = np.log1p(paths_to_output)
        total_paths = np.log1p(total_paths)

        path_features = np.stack([
            paths_from_input,
            paths_to_output,
            total_paths
        ], axis=1)

        return torch.from_numpy(path_features).float()

    def _create_edges(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create edge index and edge attributes.

        Returns:
            edge_index: Edge connectivity (2 x num_edges)
            edge_attr: Edge features (num_edges x feature_dim)
        """
        # Get edge list from adjacency matrix
        edges = np.argwhere(self.adjacency_matrix > 0)

        if len(edges) == 0:
            # No edges (shouldn't happen with valid architectures)
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 1), dtype=torch.float32)
            return edge_index, edge_attr

        # Create edge index (COO format)
        edge_index = torch.from_numpy(edges.T).long()

        # Create edge features
        # For now, simple features: edge type (all same in NAS-Bench-101)
        num_edges = edges.shape[0]
        edge_attr = torch.ones((num_edges, 1), dtype=torch.float32)

        return edge_index, edge_attr

    def visualize(self, save_path: Optional[str] = None) -> None:
        """
        Visualize the architecture graph.

        Args:
            save_path: Optional path to save the visualization
        """
        import matplotlib.pyplot as plt

        G = nx.DiGraph(self.adjacency_matrix)

        # Create layout
        pos = nx.spring_layout(G, seed=42)

        # Create figure
        plt.figure(figsize=(10, 8))

        # Draw nodes with operation labels
        node_colors = []
        for op in self.operations:
            if op == 'input':
                node_colors.append('lightgreen')
            elif op == 'output':
                node_colors.append('lightcoral')
            elif 'conv' in op:
                node_colors.append('lightblue')
            else:
                node_colors.append('lightyellow')

        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                              node_size=1000, alpha=0.9)
        nx.draw_networkx_edges(G, pos, edge_color='gray',
                              arrows=True, arrowsize=20, width=2)

        # Create labels with operation names
        labels = {i: f"{i}\n{op}" for i, op in enumerate(self.operations)}
        nx.draw_networkx_labels(G, pos, labels, font_size=8)

        plt.title("Neural Architecture Graph", fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()


def architecture_to_graph(
    adjacency_matrix: np.ndarray,
    operations: List[str],
    target: Optional[float] = None,
    compute_uart: bool = False,
    compute_reverse_edges: bool = False,
) -> Data:
    """
    Convenience function to convert architecture to PyG Data.

    Args:
        adjacency_matrix: Binary adjacency matrix
        operations: List of operation names
        target: Optional target value
        compute_uart: If True, compute and attach 36-dim UART graph features
        compute_reverse_edges: If True, attach reversed edge index for bidirectional encoding

    Returns:
        PyTorch Geometric Data object with optional uart_features and rev_edge_index
    """
    arch_graph = ArchitectureGraph(adjacency_matrix, operations)
    data = arch_graph.to_pyg_data(target)

    if compute_uart:
        from gnn_nas.data.advanced_features import UnifiedFeatureExtractor
        extractor = UnifiedFeatureExtractor()
        uart_vec = extractor.extract_concatenated_features(adjacency_matrix)
        # Replace any NaN/Inf with 0
        uart_vec = np.nan_to_num(uart_vec, nan=0.0, posinf=0.0, neginf=0.0)
        data.uart_features = torch.tensor(uart_vec, dtype=torch.float32)

    if compute_reverse_edges:
        # Reverse the edge direction: swap src and dst
        data.rev_edge_index = data.edge_index.flip(0)

    return data


def batch_architectures_to_graphs(
    architectures: List[Tuple[np.ndarray, List[str]]],
    targets: Optional[List[float]] = None
) -> List[Data]:
    """
    Convert multiple architectures to graphs in batch.

    Args:
        architectures: List of (adjacency_matrix, operations) tuples
        targets: Optional list of target values

    Returns:
        List of PyTorch Geometric Data objects
    """
    if targets is None:
        targets = [None] * len(architectures)

    graphs = []
    for (adj_matrix, ops), target in zip(architectures, targets):
        graph = architecture_to_graph(adj_matrix, ops, target)
        graphs.append(graph)

    return graphs
