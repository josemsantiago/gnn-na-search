"""
Advanced Feature Extraction for Neural Architecture Graphs.

This module implements cutting-edge feature extraction techniques based on:
1. Topological Data Analysis (Persistent Homology, Betti Numbers)
2. Spectral Graph Theory (Laplacian Eigenvalues, Fiedler Value)
3. Information Theory (Graph Entropy, Mutual Information)
4. Neural Tangent Kernel approximations

Author: Jose Santiago Echevarria
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from scipy.linalg import expm
from scipy.sparse.csgraph import floyd_warshall
import warnings


class TopologicalFeatureExtractor:
    """
    Extract topological features from architecture graphs using persistent homology.

    Novel Contribution: First application of persistent homology filtrations to
    neural architecture search, capturing multi-scale topological invariants.
    """

    def __init__(self, max_dimension: int = 2, use_gudhi: bool = False):
        """
        Initialize topological feature extractor.

        Args:
            max_dimension: Maximum homology dimension to compute
            use_gudhi: Whether to use GUDHI library (if available)
        """
        self.max_dimension = max_dimension
        self.use_gudhi = use_gudhi

        # Check for optional GUDHI library
        self._gudhi_available = False
        if use_gudhi:
            try:
                import gudhi
                self._gudhi_available = True
            except ImportError:
                warnings.warn("GUDHI not available, using simplified topology computation")

    def compute_betti_numbers(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute Betti numbers from graph adjacency matrix.

        Betti numbers capture:
        - β₀: Number of connected components (parallel pathways)
        - β₁: Number of independent cycles (skip connections)
        - β₂: Number of voids (hierarchical aggregation patterns)

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Array of Betti numbers [β₀, β₁, β₂]
        """
        n = adjacency_matrix.shape[0]

        # Make symmetric for undirected analysis
        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1)

        # β₀: Connected components using union-find
        visited = np.zeros(n, dtype=bool)
        components = 0

        for i in range(n):
            if not visited[i]:
                components += 1
                self._dfs(symmetric_adj, i, visited)

        beta_0 = components

        # β₁: Independent cycles = edges - nodes + components (Euler formula)
        num_edges = np.sum(symmetric_adj) // 2
        beta_1 = max(0, num_edges - n + beta_0)

        # β₂: Approximate via clique counting
        beta_2 = self._count_cliques(symmetric_adj, 4) if n > 3 else 0

        return np.array([beta_0, beta_1, beta_2], dtype=np.float32)

    def _dfs(self, adj: np.ndarray, node: int, visited: np.ndarray):
        """Depth-first search for connected components."""
        visited[node] = True
        for neighbor in range(len(adj)):
            if adj[node, neighbor] > 0 and not visited[neighbor]:
                self._dfs(adj, neighbor, visited)

    def _count_cliques(self, adj: np.ndarray, k: int) -> int:
        """Count k-cliques (simplified)."""
        n = adj.shape[0]
        count = 0

        if k == 4 and n >= 4:
            # Count 4-cliques (tetrahedra)
            for i in range(n):
                for j in range(i + 1, n):
                    if adj[i, j]:
                        for k_idx in range(j + 1, n):
                            if adj[i, k_idx] and adj[j, k_idx]:
                                for l in range(k_idx + 1, n):
                                    if adj[i, l] and adj[j, l] and adj[k_idx, l]:
                                        count += 1
        return count

    def compute_persistence_statistics(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute persistence diagram statistics.

        Novel: Uses graph distance-based filtration to capture multi-scale structure.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Array of persistence statistics [6 features]
        """
        n = adjacency_matrix.shape[0]

        # Compute shortest path distances
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dist_matrix = floyd_warshall(adjacency_matrix, directed=True)

        # Replace inf with large finite value
        max_dist = np.max(dist_matrix[np.isfinite(dist_matrix)])
        dist_matrix = np.where(np.isinf(dist_matrix), max_dist + 1, dist_matrix)

        # Approximate persistence via threshold filtration
        thresholds = np.linspace(0, max_dist, 10)
        component_counts = []

        for thresh in thresholds:
            binary = (dist_matrix <= thresh).astype(int)
            visited = np.zeros(n, dtype=bool)
            components = 0
            for i in range(n):
                if not visited[i]:
                    components += 1
                    self._dfs(binary, i, visited)
            component_counts.append(components)

        component_counts = np.array(component_counts)

        # Persistence statistics
        birth_times = np.diff(component_counts)
        lifetimes = thresholds[1:][birth_times != 0] if np.any(birth_times != 0) else [0]

        stats = np.array([
            np.mean(lifetimes) if len(lifetimes) > 0 else 0,  # Mean lifetime
            np.std(lifetimes) if len(lifetimes) > 1 else 0,   # Std lifetime
            np.max(lifetimes) if len(lifetimes) > 0 else 0,   # Max lifetime
            np.min(lifetimes) if len(lifetimes) > 0 else 0,   # Min lifetime
            len(lifetimes),                                     # Number of features
            np.sum(lifetimes) if len(lifetimes) > 0 else 0,   # Total persistence
        ], dtype=np.float32)

        return stats

    def compute_euler_characteristic(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute Euler characteristic χ = V - E + F.

        For graphs: χ = β₀ - β₁ + β₂

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Euler characteristic
        """
        betti = self.compute_betti_numbers(adjacency_matrix)
        return betti[0] - betti[1] + betti[2]

    def extract_all_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Extract all topological features.

        Returns:
            Feature vector of shape [12]
        """
        betti = self.compute_betti_numbers(adjacency_matrix)
        persistence = self.compute_persistence_statistics(adjacency_matrix)
        euler = self.compute_euler_characteristic(adjacency_matrix)

        # Persistence entropy (normalized)
        if np.sum(persistence) > 0:
            p = persistence / np.sum(persistence)
            p = p[p > 0]
            entropy = -np.sum(p * np.log(p + 1e-10))
        else:
            entropy = 0.0

        features = np.concatenate([
            betti,                    # 3 features
            persistence,              # 6 features
            [euler],                  # 1 feature
            [entropy],                # 1 feature
            [persistence.sum()],      # 1 feature: total persistence
        ])

        return features.astype(np.float32)


class SpectralFeatureExtractor:
    """
    Extract spectral features from architecture graphs using graph Laplacian.

    Novel Contribution: Linking spectral properties to neural network trainability
    through the spectral gap theorem.
    """

    def __init__(self, num_eigenvalues: int = 5):
        """
        Initialize spectral feature extractor.

        Args:
            num_eigenvalues: Number of eigenvalues to compute
        """
        self.num_eigenvalues = num_eigenvalues

    def compute_laplacian_spectrum(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute graph Laplacian eigenvalues.

        The Laplacian L = D - A, where D is the degree matrix.
        Eigenvalues encode graph connectivity and information flow.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Sorted eigenvalues [num_eigenvalues]
        """
        n = adjacency_matrix.shape[0]

        # Make symmetric for undirected Laplacian
        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1).astype(np.float64)

        # Degree matrix
        degrees = symmetric_adj.sum(axis=1)
        D = np.diag(degrees)

        # Laplacian
        L = D - symmetric_adj

        # Compute eigenvalues
        eigenvalues = np.linalg.eigvalsh(L)
        eigenvalues = np.sort(eigenvalues)

        # Pad or truncate to fixed size
        if len(eigenvalues) < self.num_eigenvalues:
            eigenvalues = np.pad(eigenvalues,
                                (0, self.num_eigenvalues - len(eigenvalues)),
                                mode='constant', constant_values=0)
        else:
            eigenvalues = eigenvalues[:self.num_eigenvalues]

        return eigenvalues.astype(np.float32)

    def compute_fiedler_value(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute Fiedler value (algebraic connectivity).

        The Fiedler value λ₂ (second smallest eigenvalue of Laplacian)
        measures graph connectivity. Higher values indicate better
        information flow through the architecture.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Fiedler value
        """
        eigenvalues = self.compute_laplacian_spectrum(adjacency_matrix)

        # Return second smallest eigenvalue (first non-zero)
        return eigenvalues[1] if len(eigenvalues) > 1 else 0.0

    def compute_spectral_gap(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute spectral gap (λ_n - λ_2).

        Spectral gap indicates mixing time and gradient flow efficiency.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Spectral gap
        """
        eigenvalues = self.compute_laplacian_spectrum(adjacency_matrix)

        if len(eigenvalues) > 1:
            return eigenvalues[-1] - eigenvalues[1]
        return 0.0

    def compute_heat_kernel_trace(self, adjacency_matrix: np.ndarray,
                                   times: List[float] = [0.1, 1.0, 10.0]) -> np.ndarray:
        """
        Compute heat kernel trace at multiple time scales.

        tr(e^{-tL}) captures multi-scale graph structure.

        Args:
            adjacency_matrix: Binary adjacency matrix
            times: Time parameters for heat diffusion

        Returns:
            Heat kernel traces at each time
        """
        n = adjacency_matrix.shape[0]

        # Symmetric Laplacian
        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1).astype(np.float64)
        degrees = symmetric_adj.sum(axis=1)
        D = np.diag(degrees)
        L = D - symmetric_adj

        traces = []
        for t in times:
            try:
                heat_kernel = expm(-t * L)
                traces.append(np.trace(heat_kernel) / n)  # Normalize by size
            except:
                traces.append(0.0)

        return np.array(traces, dtype=np.float32)

    def compute_cheeger_constant_approx(self, adjacency_matrix: np.ndarray) -> float:
        """
        Approximate Cheeger constant (isoperimetric number).

        h(G) measures the bottleneck in information flow.
        Cheeger inequality: λ₂/2 ≤ h(G) ≤ √(2λ₂)

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Cheeger constant approximation
        """
        fiedler = self.compute_fiedler_value(adjacency_matrix)

        # Use Cheeger inequality bounds
        # Return geometric mean of bounds
        lower = fiedler / 2
        upper = np.sqrt(2 * fiedler) if fiedler > 0 else 0

        return np.sqrt(lower * upper) if lower > 0 and upper > 0 else 0.0

    def compute_normalized_laplacian_spectrum(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute normalized Laplacian eigenvalues.

        L_norm = D^{-1/2} L D^{-1/2}

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Normalized eigenvalues [2 features: mean, std]
        """
        n = adjacency_matrix.shape[0]

        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1).astype(np.float64)
        degrees = symmetric_adj.sum(axis=1)

        # Avoid division by zero
        degrees[degrees == 0] = 1

        # Normalized Laplacian
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees))
        L = np.diag(degrees) - symmetric_adj
        L_norm = D_inv_sqrt @ L @ D_inv_sqrt

        eigenvalues = np.linalg.eigvalsh(L_norm)

        return np.array([np.mean(eigenvalues), np.std(eigenvalues)], dtype=np.float32)

    def extract_all_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Extract all spectral features.

        Returns:
            Feature vector of shape [14]
        """
        spectrum = self.compute_laplacian_spectrum(adjacency_matrix)
        fiedler = self.compute_fiedler_value(adjacency_matrix)
        spectral_gap = self.compute_spectral_gap(adjacency_matrix)
        heat_traces = self.compute_heat_kernel_trace(adjacency_matrix)
        cheeger = self.compute_cheeger_constant_approx(adjacency_matrix)
        norm_spectrum = self.compute_normalized_laplacian_spectrum(adjacency_matrix)

        features = np.concatenate([
            spectrum,                           # 5 features
            [fiedler],                          # 1 feature
            [spectral_gap],                     # 1 feature
            heat_traces,                        # 3 features
            [cheeger],                          # 1 feature
            norm_spectrum,                      # 2 features
            [spectrum[-1]],                     # 1 feature: spectral radius
        ])

        return features.astype(np.float32)


class InformationTheoreticFeatureExtractor:
    """
    Extract information-theoretic features from architecture graphs.

    Based on the Information Bottleneck principle and graph entropy.
    """

    def compute_graph_entropy(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute von Neumann graph entropy.

        H(G) = -tr(ρ log ρ) where ρ is the normalized Laplacian.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Graph entropy
        """
        n = adjacency_matrix.shape[0]

        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1).astype(np.float64)
        degrees = symmetric_adj.sum(axis=1)

        # Avoid division by zero
        degrees[degrees == 0] = 1

        # Normalized Laplacian eigenvalues
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees))
        L = np.diag(degrees) - symmetric_adj
        L_norm = D_inv_sqrt @ L @ D_inv_sqrt

        eigenvalues = np.linalg.eigvalsh(L_norm)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]

        if len(eigenvalues) == 0:
            return 0.0

        # Normalize to create density matrix
        rho = eigenvalues / eigenvalues.sum()

        # Von Neumann entropy
        entropy = -np.sum(rho * np.log(rho + 1e-10))

        return float(entropy)

    def compute_structural_entropy(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute structural entropy based on degree distribution.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Structural entropy
        """
        degrees = adjacency_matrix.sum(axis=1) + adjacency_matrix.sum(axis=0)

        if degrees.sum() == 0:
            return 0.0

        # Normalize to probability
        p = degrees / degrees.sum()
        p = p[p > 0]

        entropy = -np.sum(p * np.log(p + 1e-10))

        return float(entropy)

    def compute_redundancy_index(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute redundancy index (information overlap).

        High redundancy indicates multiple paths conveying similar information.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Redundancy index
        """
        n = adjacency_matrix.shape[0]

        # Count paths of length 2
        paths_2 = adjacency_matrix @ adjacency_matrix

        # Direct connections
        direct = adjacency_matrix.sum()

        if direct == 0:
            return 0.0

        # Redundancy = alternative paths / direct paths
        redundancy = (paths_2.sum() - np.trace(paths_2)) / (direct + 1e-10)

        return float(min(redundancy, 10.0))  # Cap at reasonable value

    def extract_all_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Extract all information-theoretic features.

        Returns:
            Feature vector of shape [5]
        """
        graph_entropy = self.compute_graph_entropy(adjacency_matrix)
        structural_entropy = self.compute_structural_entropy(adjacency_matrix)
        redundancy = self.compute_redundancy_index(adjacency_matrix)

        # Mutual information approximation (based on shared neighbors)
        n = adjacency_matrix.shape[0]
        shared_neighbors = adjacency_matrix @ adjacency_matrix.T
        mi_approx = np.mean(shared_neighbors) if n > 0 else 0.0

        # Compression ratio (edges / maximum possible edges)
        max_edges = n * (n - 1) / 2
        compression = adjacency_matrix.sum() / (max_edges + 1e-10)

        features = np.array([
            graph_entropy,
            structural_entropy,
            redundancy,
            mi_approx,
            compression,
        ], dtype=np.float32)

        return features


class NTKFeatureExtractor:
    """
    Extract Neural Tangent Kernel-inspired features.

    Approximates NTK properties from graph structure to predict trainability.
    """

    def compute_approximate_condition_number(self, adjacency_matrix: np.ndarray) -> float:
        """
        Approximate NTK condition number from graph structure.

        Based on the insight that NTK condition number correlates with
        Laplacian condition number for architecture graphs.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Approximate condition number
        """
        n = adjacency_matrix.shape[0]

        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1).astype(np.float64)
        degrees = symmetric_adj.sum(axis=1)
        D = np.diag(degrees)
        L = D - symmetric_adj

        eigenvalues = np.linalg.eigvalsh(L)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]

        if len(eigenvalues) < 2:
            return 1.0

        # Condition number
        kappa = eigenvalues[-1] / eigenvalues[0]

        return float(min(kappa, 1000.0))  # Cap at reasonable value

    def compute_trainability_score(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute trainability score based on graph properties.

        Higher score indicates easier training (better gradient flow).

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Trainability score in [0, 1]
        """
        condition_number = self.compute_approximate_condition_number(adjacency_matrix)

        # Trainability inversely related to condition number
        trainability = 1.0 / (1.0 + np.log(condition_number + 1))

        return float(trainability)

    def compute_effective_depth(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute effective depth of the architecture.

        Based on longest path in the DAG using proper topological sort.
        Uses Kahn's algorithm for topological ordering followed by DP.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Effective depth (longest path length)
        """
        n = adjacency_matrix.shape[0]
        if n == 0:
            return 0.0

        # Compute in-degrees for Kahn's algorithm
        in_degree = adjacency_matrix.sum(axis=0).astype(int)

        # Initialize distances and queue with nodes having no incoming edges
        distances = np.zeros(n)
        queue = [i for i in range(n) if in_degree[i] == 0]

        # Process nodes in topological order
        while queue:
            node = queue.pop(0)
            # Find all successors
            for successor in range(n):
                if adjacency_matrix[node, successor] > 0:
                    # Update distance to successor
                    distances[successor] = max(distances[successor], distances[node] + 1)
                    in_degree[successor] -= 1
                    if in_degree[successor] == 0:
                        queue.append(successor)

        return float(distances.max()) if n > 0 else 0.0

    def compute_gradient_flow_efficiency(self, adjacency_matrix: np.ndarray) -> float:
        """
        Estimate gradient flow efficiency.

        Based on spectral gap and average path length.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Gradient flow efficiency
        """
        n = adjacency_matrix.shape[0]

        # Spectral gap (from Laplacian)
        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1).astype(np.float64)
        degrees = symmetric_adj.sum(axis=1)
        D = np.diag(degrees)
        L = D - symmetric_adj

        eigenvalues = np.linalg.eigvalsh(L)
        spectral_gap = eigenvalues[-1] - eigenvalues[1] if len(eigenvalues) > 1 else 0

        # Average path length
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dist = floyd_warshall(adjacency_matrix, directed=True)

        finite_dists = dist[np.isfinite(dist) & (dist > 0)]
        avg_path_length = np.mean(finite_dists) if len(finite_dists) > 0 else 1.0

        # Efficiency = spectral_gap / path_length
        efficiency = spectral_gap / (avg_path_length + 1e-10)

        return float(min(efficiency, 10.0))

    def extract_all_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Extract all NTK-inspired features.

        Returns:
            Feature vector of shape [5]
        """
        condition = self.compute_approximate_condition_number(adjacency_matrix)
        trainability = self.compute_trainability_score(adjacency_matrix)
        depth = self.compute_effective_depth(adjacency_matrix)
        efficiency = self.compute_gradient_flow_efficiency(adjacency_matrix)

        # Log condition number for better scaling
        log_condition = np.log(condition + 1)

        features = np.array([
            log_condition,
            trainability,
            depth,
            efficiency,
            1.0 / (depth + 1),  # Depth reciprocal (shallower = easier training)
        ], dtype=np.float32)

        return features


class UnifiedFeatureExtractor:
    """
    Unified feature extractor combining all advanced feature types.

    Implements the Unified Architecture Representation Theory (UART)
    proposed by Jose Santiago Echevarria.
    """

    def __init__(self,
                 use_topological: bool = True,
                 use_spectral: bool = True,
                 use_information: bool = True,
                 use_ntk: bool = True):
        """
        Initialize unified feature extractor.

        Args:
            use_topological: Include topological features
            use_spectral: Include spectral features
            use_information: Include information-theoretic features
            use_ntk: Include NTK-inspired features
        """
        self.extractors = {}

        if use_topological:
            self.extractors['topological'] = TopologicalFeatureExtractor()
        if use_spectral:
            self.extractors['spectral'] = SpectralFeatureExtractor()
        if use_information:
            self.extractors['information'] = InformationTheoreticFeatureExtractor()
        if use_ntk:
            self.extractors['ntk'] = NTKFeatureExtractor()

    def extract_all_features(self, adjacency_matrix: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all features organized by type.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Dictionary mapping feature type to feature vector
        """
        features = {}

        for name, extractor in self.extractors.items():
            features[name] = extractor.extract_all_features(adjacency_matrix)

        return features

    def extract_concatenated_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Extract and concatenate all features into single vector.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Concatenated feature vector
        """
        feature_dict = self.extract_all_features(adjacency_matrix)

        all_features = []
        for name in sorted(feature_dict.keys()):
            all_features.append(feature_dict[name])

        return np.concatenate(all_features)

    def get_feature_dimension(self) -> int:
        """Get total feature dimension."""
        dims = {
            'topological': 12,
            'spectral': 14,
            'information': 5,
            'ntk': 5,
        }
        return sum(dims[name] for name in self.extractors.keys())

    def get_feature_names(self) -> List[str]:
        """Get names of all features."""
        names = []

        if 'topological' in self.extractors:
            names.extend([
                'betti_0', 'betti_1', 'betti_2',
                'persist_mean', 'persist_std', 'persist_max',
                'persist_min', 'persist_count', 'persist_total',
                'euler_char', 'persist_entropy', 'total_persistence'
            ])

        if 'spectral' in self.extractors:
            names.extend([
                'lambda_1', 'lambda_2', 'lambda_3', 'lambda_4', 'lambda_5',
                'fiedler_value', 'spectral_gap',
                'heat_trace_0.1', 'heat_trace_1.0', 'heat_trace_10.0',
                'cheeger_const', 'norm_lambda_mean', 'norm_lambda_std',
                'spectral_radius'
            ])

        if 'information' in self.extractors:
            names.extend([
                'graph_entropy', 'structural_entropy', 'redundancy',
                'mutual_info_approx', 'compression_ratio'
            ])

        if 'ntk' in self.extractors:
            names.extend([
                'log_condition_number', 'trainability_score',
                'effective_depth', 'gradient_flow_efficiency',
                'depth_reciprocal'
            ])

        return names


def compute_advanced_node_features(adjacency_matrix: np.ndarray,
                                    operations: List[str]) -> torch.Tensor:
    """
    Compute advanced node-level features for architecture graph.

    Extends basic node features with topological and spectral information.

    Args:
        adjacency_matrix: Binary adjacency matrix
        operations: List of operation names

    Returns:
        Node feature tensor of shape [num_nodes, feature_dim]
    """
    n = len(operations)

    # Initialize feature extractor
    extractor = UnifiedFeatureExtractor()
    graph_features = extractor.extract_concatenated_features(adjacency_matrix)

    # Compute node-specific features
    node_features = []

    for i in range(n):
        node_feat = []

        # Degree centrality
        in_degree = adjacency_matrix[:, i].sum()
        out_degree = adjacency_matrix[i, :].sum()
        node_feat.extend([in_degree, out_degree])

        # Closeness centrality approximation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dists = floyd_warshall(adjacency_matrix, directed=True)

        reachable = dists[i][np.isfinite(dists[i]) & (dists[i] > 0)]
        closeness = len(reachable) / (np.sum(reachable) + 1e-10) if len(reachable) > 0 else 0
        node_feat.append(closeness)

        # Betweenness centrality approximation (simplified)
        paths_through = (adjacency_matrix[:, i].sum() * adjacency_matrix[i, :].sum())
        node_feat.append(paths_through)

        # Graph-level features (shared across nodes)
        node_feat.extend(graph_features[:5])  # First 5 graph features

        node_features.append(node_feat)

    return torch.tensor(node_features, dtype=torch.float32)
