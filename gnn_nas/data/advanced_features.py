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
            return max(0.0, float(eigenvalues[-1] - eigenvalues[1]))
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


class BiologicalFeatureExtractor:
    """
    Extract biologically-inspired features from architecture graphs.

    Based on deep research into biological neural circuits, connectomics,
    and network neuroscience. Key biological inspirations:

    1. Bow-tie architecture (metabolic/signaling networks): information compression
    2. Effective resistance (brain communication efficiency): total flow capacity
    3. Rich-club organization (human connectome): hub interconnectivity
    4. Directed motif census (Drosophila/C. elegans): local circuit patterns
    5. Network controllability (C. elegans control theory): driver node analysis
    6. Communicability (brain functional connectivity): exponential path counting

    References:
        - Friedlander et al., "Evolution of Bow-Tie Architectures in Biology" (PLoS Comp Bio, 2015)
        - van den Heuvel & Sporns, "Rich-Club Organization of the Human Connectome" (J Neurosci, 2011)
        - Yan et al., "Network control principles predict neuron function in C. elegans" (Nature, 2017)
        - Schlegel et al., "Network statistics of Drosophila connectome" (Nature, 2024)

    Author: Jose Santiago Echevarria
    """

    def compute_effective_resistance(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute effective resistance between input (node 0) and output (last node).

        Effective resistance treats each edge as a unit resistor and measures
        total information flow capacity, accounting for ALL paths (not just shortest).
        Lower resistance = better information flow = typically better performance.

        In neuroscience, effective resistance between brain regions correlates with
        stronger functional connectivity (Gollo et al., 2018).

        R_eff(s,t) = L_pinv[s,s] + L_pinv[t,t] - 2*L_pinv[s,t]

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Array of [R_eff_input_output, R_eff_mean, R_eff_max, total_resistance]
        """
        n = adjacency_matrix.shape[0]

        # Make symmetric for undirected resistance analysis
        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1).astype(np.float64)

        # Laplacian
        degrees = symmetric_adj.sum(axis=1)
        L = np.diag(degrees) - symmetric_adj

        # Pseudoinverse of Laplacian
        try:
            L_pinv = np.linalg.pinv(L)
        except np.linalg.LinAlgError:
            return np.array([float('inf'), float('inf'), float('inf'), float('inf')],
                          dtype=np.float32)

        # Input-output effective resistance
        s, t = 0, n - 1
        r_io = L_pinv[s, s] + L_pinv[t, t] - 2 * L_pinv[s, t]

        # Mean and max effective resistance across all pairs
        r_values = []
        for i in range(n):
            for j in range(i + 1, n):
                r_ij = L_pinv[i, i] + L_pinv[j, j] - 2 * L_pinv[i, j]
                r_values.append(max(0, r_ij))

        r_mean = np.mean(r_values) if r_values else 0.0
        r_max = np.max(r_values) if r_values else 0.0

        # Total effective resistance (Kirchhoff index)
        # = n * sum(1/lambda_i) for nonzero eigenvalues
        eigenvalues = np.linalg.eigvalsh(L)
        nonzero_eigs = eigenvalues[eigenvalues > 1e-10]
        total_r = n * np.sum(1.0 / nonzero_eigs) if len(nonzero_eigs) > 0 else float('inf')

        return np.array([
            max(0, r_io),
            r_mean,
            r_max,
            min(total_r, 1000.0),  # Cap at reasonable value
        ], dtype=np.float32)

    def compute_bowtie_features(self, adjacency_matrix: np.ndarray,
                                 operations: Optional[List[str]] = None) -> np.ndarray:
        """
        Compute bow-tie decomposition features.

        Bow-tie architecture (many inputs -> narrow core -> many outputs) appears
        universally in biological networks: metabolism, signaling, gene regulation.
        A 2025 Frontiers paper showed non-negative connectivity CAUSES bow-tie
        structure -- directly applicable to NAS architectures.

        The bow-tie core width equals the information compression dimension.
        "Broken" architectures lack proper bow-tie structure.

        Args:
            adjacency_matrix: Binary adjacency matrix
            operations: Optional list of operation names

        Returns:
            Array of [input_output_connected, min_cut, core_fraction,
                      tube_fraction, conv_path_fraction, effective_width]
        """
        n = adjacency_matrix.shape[0]

        # 1. Check input-output connectivity
        reachable = self._reachable_nodes(adjacency_matrix, 0)
        input_output_connected = float(n - 1 in reachable)

        # 2. Compute min-cut between input and output (using max-flow = min-cut)
        min_cut = self._compute_min_cut(adjacency_matrix, 0, n - 1)

        # 3. Bow-tie decomposition
        # Forward reachable from input
        fwd_from_input = self._reachable_nodes(adjacency_matrix, 0)
        # Backward reachable from output (reachable in transposed graph)
        bwd_from_output = self._reachable_nodes(adjacency_matrix.T, n - 1)

        # Core: reachable from input AND can reach output
        core = fwd_from_input & bwd_from_output
        # Fan-in: can reach core but not in core (reached from input but can't reach output)
        fan_in = fwd_from_input - core
        # Fan-out: reachable from core but not in core
        fan_out = bwd_from_output - core
        # Tube/tendril: neither reachable from input nor can reach output
        all_nodes = set(range(n))
        tube = all_nodes - fwd_from_input - bwd_from_output

        core_fraction = len(core) / n if n > 0 else 0
        tube_fraction = len(tube) / n if n > 0 else 0

        # 4. Conv path fraction: what fraction of input->output paths include a conv?
        conv_path_fraction = 0.0
        if operations is not None and input_output_connected > 0:
            conv_ops = {'conv1x1-bn-relu', 'conv3x3-bn-relu'}
            total_paths = self._count_paths(adjacency_matrix, 0, n - 1)
            if total_paths > 0:
                conv_paths = self._count_paths_through_ops(
                    adjacency_matrix, operations, 0, n - 1, conv_ops)
                conv_path_fraction = conv_paths / total_paths

        # 5. Effective width: minimum number of nodes on any cut separating input from output
        # This is the min-cut value, already computed above
        effective_width = float(min_cut)

        return np.array([
            input_output_connected,
            float(min_cut),
            core_fraction,
            tube_fraction,
            conv_path_fraction,
            effective_width,
        ], dtype=np.float32)

    def compute_rich_club_coefficient(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute rich-club coefficients at multiple degree thresholds.

        Rich-club organization means high-degree nodes (hubs) are densely
        connected to each other. In the human brain, rich-club predicts
        cognitive function better than simple degree measures.

        For NAS: high rich-club = operations receiving many inputs are also
        connected to each other, forming an "information superhighway."

        phi(k) = E_>k / (N_>k * (N_>k - 1))
        where E_>k = edges among nodes with degree > k
              N_>k = number of nodes with degree > k

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Array of [phi_1, phi_2, phi_3, max_phi, phi_normalized]
        """
        n = adjacency_matrix.shape[0]
        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1)
        degrees = symmetric_adj.sum(axis=1)

        phis = []
        for k in [1, 2, 3]:
            high_deg_nodes = np.where(degrees > k)[0]
            n_k = len(high_deg_nodes)

            if n_k < 2:
                phis.append(0.0)
                continue

            # Count edges among high-degree nodes
            sub_adj = symmetric_adj[np.ix_(high_deg_nodes, high_deg_nodes)]
            e_k = sub_adj.sum() / 2  # undirected
            max_edges = n_k * (n_k - 1) / 2

            phi = e_k / max_edges if max_edges > 0 else 0.0
            phis.append(phi)

        max_phi = max(phis) if phis else 0.0

        # Normalized rich-club: compare to random graph with same degree sequence
        # Expected phi_random = mean_degree / (n-1) approximately
        mean_deg = degrees.mean()
        expected_phi = mean_deg / (n - 1) if n > 1 else 0
        phi_normalized = phis[0] / (expected_phi + 1e-10) if len(phis) > 0 else 0.0

        return np.array(phis + [max_phi, min(phi_normalized, 10.0)],
                       dtype=np.float32)

    def compute_motif_census(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute directed 3-node motif census.

        Circuit motifs are the functional building blocks of biological neural
        circuits. In the Drosophila connectome, motif prevalence correlates with
        neurotransmitter type and cell function. In gene regulatory networks,
        motifs "emerge from function" (PNAS, 2011).

        There are 13 distinct directed connected 3-node motifs (M1-M13).
        We count each and normalize by total triads.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Array of motif counts [13 features] + [motif_entropy, motif_diversity]
        """
        n = adjacency_matrix.shape[0]
        A = (adjacency_matrix > 0).astype(int)

        # Initialize motif counts for the 13 directed 3-node motifs
        motif_counts = np.zeros(13, dtype=np.float64)

        if n < 3:
            return np.zeros(15, dtype=np.float32)

        total_triads = 0

        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    # Get all 6 possible directed edges among (i,j,k)
                    edges = (
                        A[i, j], A[j, i],  # i<->j
                        A[i, k], A[k, i],  # i<->k
                        A[j, k], A[k, j],  # j<->k
                    )
                    edge_count = sum(edges)

                    if edge_count == 0:
                        continue

                    total_triads += 1

                    # Classify motif by edge pattern
                    # This is a simplified classification based on edge count
                    # and reciprocity pattern
                    ij, ji, ik, ki, jk, kj = edges
                    reciprocal = (ij and ji) + (ik and ki) + (jk and kj)

                    if edge_count == 1:
                        motif_counts[0] += 1  # M1: single edge
                    elif edge_count == 2:
                        if reciprocal == 1:
                            motif_counts[1] += 1  # M2: mutual dyad
                        elif (ij and jk) or (ij and ik) or (ji and jk) or \
                             (ji and ki) or (ki and kj) or (ik and kj):
                            motif_counts[2] += 1  # M3: chain/path
                        else:
                            motif_counts[3] += 1  # M4: other 2-edge
                    elif edge_count == 3:
                        if reciprocal == 0:
                            # Check for cycle vs fan patterns
                            if (ij and jk and ki) or (ji and ik and kj):
                                motif_counts[4] += 1  # M5: directed 3-cycle
                            else:
                                motif_counts[5] += 1  # M6: fan-in or fan-out
                        else:
                            motif_counts[6] += 1  # M7: 3 edges with 1 reciprocal
                    elif edge_count == 4:
                        if reciprocal == 1:
                            motif_counts[7] += 1  # M8
                        else:
                            motif_counts[8] += 1  # M9
                    elif edge_count == 5:
                        motif_counts[9] += 1  # M10
                    elif edge_count == 6:
                        motif_counts[10] += 1  # M11: fully connected
                    # Additional patterns
                    if reciprocal >= 2 and edge_count >= 4:
                        motif_counts[11] += 1  # M12: highly reciprocal
                    if edge_count >= 3 and reciprocal == 0:
                        # Check for feedforward motif (key for NAS!)
                        if (ij and ik and jk) or (ji and ki and kj):
                            motif_counts[12] += 1  # M13: feedforward triangle

        # Normalize by total triads
        if total_triads > 0:
            motif_counts = motif_counts / total_triads

        # Motif entropy (how diverse is the motif distribution?)
        p = motif_counts[motif_counts > 0]
        if len(p) > 0:
            p = p / p.sum()
            motif_entropy = -np.sum(p * np.log(p + 1e-10))
        else:
            motif_entropy = 0.0

        # Motif diversity (number of distinct motifs present)
        motif_diversity = np.sum(motif_counts > 0) / 13.0

        return np.concatenate([
            motif_counts,
            [motif_entropy, motif_diversity],
        ]).astype(np.float32)

    def compute_communicability(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute communicability features using matrix exponential.

        Communicability G_pq = (e^A)_{pq} counts weighted paths of all lengths
        between nodes p and q, giving higher weight to shorter paths.

        In brain network neuroscience, communicability predicts functional
        connectivity from structural connectivity (89% variance explained
        in Human Connectome Project data).

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Array of [comm_input_output, comm_mean, comm_ratio, comm_asymmetry]
        """
        n = adjacency_matrix.shape[0]
        A = adjacency_matrix.astype(np.float64)

        try:
            comm_matrix = expm(A)
        except Exception:
            return np.zeros(4, dtype=np.float32)

        # Input-output communicability
        comm_io = comm_matrix[0, n - 1]

        # Mean communicability (overall connectivity)
        comm_mean = (comm_matrix.sum() - np.trace(comm_matrix)) / (n * (n - 1)) if n > 1 else 0

        # Ratio of input-output to mean (how well does info flow specifically I->O?)
        comm_ratio = comm_io / (comm_mean + 1e-10) if comm_mean > 0 else 0

        # Asymmetry: forward vs backward communicability
        comm_oi = comm_matrix[n - 1, 0]
        comm_asymmetry = (comm_io - comm_oi) / (comm_io + comm_oi + 1e-10)

        return np.array([
            min(comm_io, 1000.0),
            min(comm_mean, 1000.0),
            min(comm_ratio, 100.0),
            comm_asymmetry,
        ], dtype=np.float32)

    def compute_controllability(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute network controllability features.

        From C. elegans neuroscience: network control principles predict
        neuron function from topology (Yan et al., Nature 2017).

        Controllability measures whether the input node can drive the
        entire network to arbitrary states. For NAS: can the input fully
        utilize all operations in the architecture?

        Minimum driver nodes = n - rank(A)

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Array of [controllability_fraction, driver_node_fraction, rank_ratio]
        """
        n = adjacency_matrix.shape[0]
        A = adjacency_matrix.astype(np.float64)

        rank_A = np.linalg.matrix_rank(A)

        # Minimum number of driver nodes needed
        min_drivers = n - rank_A

        # Controllability fraction (1 = fully controllable from 1 node)
        controllability = 1.0 - (min_drivers - 1) / max(n - 1, 1)

        # Driver node fraction (lower = more controllable)
        driver_fraction = min_drivers / n if n > 0 else 1.0

        # Rank ratio (higher = more structurally complex)
        rank_ratio = rank_A / n if n > 0 else 0.0

        return np.array([
            controllability,
            driver_fraction,
            rank_ratio,
        ], dtype=np.float32)

    def compute_small_world_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute small-world network features.

        Brain networks universally exhibit small-world topology: high clustering
        + short path lengths. Small-world networks balance efficiency and robustness.

        sigma = (C/C_rand) / (L/L_rand) > 1 indicates small-world.

        Args:
            adjacency_matrix: Binary adjacency matrix

        Returns:
            Array of [clustering_coeff, avg_path_length, small_world_sigma,
                      degree_entropy]
        """
        n = adjacency_matrix.shape[0]
        symmetric_adj = adjacency_matrix + adjacency_matrix.T
        symmetric_adj = np.clip(symmetric_adj, 0, 1).astype(np.float64)

        # Clustering coefficient
        clustering = 0.0
        for i in range(n):
            neighbors = np.where(symmetric_adj[i] > 0)[0]
            k = len(neighbors)
            if k < 2:
                continue
            # Count edges among neighbors
            sub = symmetric_adj[np.ix_(neighbors, neighbors)]
            triangles = sub.sum() / 2
            possible = k * (k - 1) / 2
            clustering += triangles / possible if possible > 0 else 0
        clustering /= max(n, 1)

        # Average path length (using directed distances)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dist = floyd_warshall(adjacency_matrix, directed=True)

        finite_dists = dist[np.isfinite(dist) & (dist > 0)]
        avg_path = np.mean(finite_dists) if len(finite_dists) > 0 else float('inf')

        # Random graph baselines (Erdos-Renyi with same density)
        num_edges = adjacency_matrix.sum()
        p = num_edges / (n * (n - 1)) if n > 1 else 0
        c_rand = p  # Expected clustering of random graph
        l_rand = np.log(n) / np.log(max(n * p, 2)) if p > 0 else float('inf')

        # Small-world sigma
        if c_rand > 0 and l_rand > 0 and np.isfinite(avg_path):
            gamma = clustering / (c_rand + 1e-10)
            lam = avg_path / (l_rand + 1e-10)
            sigma = gamma / (lam + 1e-10)
        else:
            sigma = 0.0

        # Degree distribution entropy
        degrees = symmetric_adj.sum(axis=1)
        if degrees.sum() > 0:
            p_deg = degrees / degrees.sum()
            p_deg = p_deg[p_deg > 0]
            degree_entropy = -np.sum(p_deg * np.log(p_deg + 1e-10))
        else:
            degree_entropy = 0.0

        return np.array([
            clustering,
            min(avg_path, 100.0),
            min(sigma, 100.0),
            degree_entropy,
        ], dtype=np.float32)

    def compute_viability_score(self, adjacency_matrix: np.ndarray,
                                 operations: Optional[List[str]] = None) -> float:
        """
        Compute architecture viability score (0 = certainly broken, 1 = viable).

        This is the key feature for detecting the bottom 20% broken architectures.
        Inspired by the biological principle that organisms must first be viable
        before they can be optimized.

        Args:
            adjacency_matrix: Binary adjacency matrix
            operations: Optional list of operation names

        Returns:
            Viability score in [0, 1]
        """
        n = adjacency_matrix.shape[0]

        # Check 1: Can input reach output?
        reachable = self._reachable_nodes(adjacency_matrix, 0)
        if n - 1 not in reachable:
            return 0.0  # Definitely broken

        # Check 2: Min-cut > 0?
        min_cut = self._compute_min_cut(adjacency_matrix, 0, n - 1)
        if min_cut == 0:
            return 0.0  # No flow possible

        # Check 3: Are there conv operations on the path?
        if operations is not None:
            conv_ops = {'conv1x1-bn-relu', 'conv3x3-bn-relu'}
            has_conv_on_path = False
            for node in reachable:
                if node < len(operations) and operations[node] in conv_ops:
                    # Check if this conv node can reach output
                    conv_reachable = self._reachable_nodes(adjacency_matrix, node)
                    if n - 1 in conv_reachable:
                        has_conv_on_path = True
                        break
            if not has_conv_on_path:
                return 0.1  # Very likely broken (no learnable params on path)

        # Check 4: Effective depth (should be > 1 for meaningful computation)
        bowtie = self.compute_bowtie_features(adjacency_matrix, operations)
        core_fraction = bowtie[2]
        tube_fraction = bowtie[3]

        # Score based on multiple indicators
        score = 0.5
        score += 0.2 * min(min_cut / 3.0, 1.0)  # More paths = better
        score += 0.15 * core_fraction  # Larger core = better
        score -= 0.3 * tube_fraction  # Disconnected nodes = bad

        return float(np.clip(score, 0.0, 1.0))

    def _reachable_nodes(self, adjacency_matrix: np.ndarray, source: int) -> set:
        """BFS to find all nodes reachable from source."""
        n = adjacency_matrix.shape[0]
        visited = {source}
        queue = [source]

        while queue:
            node = queue.pop(0)
            for neighbor in range(n):
                if adjacency_matrix[node, neighbor] > 0 and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return visited

    def _compute_min_cut(self, adjacency_matrix: np.ndarray,
                          source: int, sink: int) -> int:
        """
        Compute min-cut between source and sink using max-flow (Ford-Fulkerson).

        For small graphs (NAS-Bench-101 has max 7 nodes), this is fast.
        """
        n = adjacency_matrix.shape[0]
        # Use adjacency as capacity matrix
        capacity = adjacency_matrix.copy().astype(int)

        def bfs_path(cap, s, t):
            """Find augmenting path using BFS."""
            visited = {s}
            queue = [(s, [s])]
            while queue:
                node, path = queue.pop(0)
                for neighbor in range(n):
                    if cap[node, neighbor] > 0 and neighbor not in visited:
                        if neighbor == t:
                            return path + [neighbor]
                        visited.add(neighbor)
                        queue.append((neighbor, path + [neighbor]))
            return None

        max_flow = 0
        while True:
            path = bfs_path(capacity, source, sink)
            if path is None:
                break
            # Find bottleneck
            flow = min(capacity[path[i], path[i + 1]] for i in range(len(path) - 1))
            # Update capacities
            for i in range(len(path) - 1):
                capacity[path[i], path[i + 1]] -= flow
                capacity[path[i + 1], path[i]] += flow
            max_flow += flow

        return max_flow

    def _count_paths(self, adjacency_matrix: np.ndarray,
                      source: int, sink: int) -> int:
        """Count total number of paths from source to sink in DAG."""
        n = adjacency_matrix.shape[0]
        path_count = np.zeros(n)
        path_count[source] = 1

        # Topological order (BFS from source)
        in_degree = adjacency_matrix.sum(axis=0).astype(int)
        queue = [i for i in range(n) if in_degree[i] == 0]

        while queue:
            node = queue.pop(0)
            for successor in range(n):
                if adjacency_matrix[node, successor] > 0:
                    path_count[successor] += path_count[node]
                    in_degree[successor] -= 1
                    if in_degree[successor] == 0:
                        queue.append(successor)

        return int(path_count[sink])

    def _count_paths_through_ops(self, adjacency_matrix: np.ndarray,
                                   operations: List[str],
                                   source: int, sink: int,
                                   required_ops: set) -> int:
        """Count paths from source to sink that pass through at least one required op."""
        n = adjacency_matrix.shape[0]
        total_paths = self._count_paths(adjacency_matrix, source, sink)

        # Count paths that AVOID all required ops
        # Create modified graph with required op nodes removed
        mask = np.ones(n, dtype=bool)
        for i, op in enumerate(operations):
            if op in required_ops:
                mask[i] = False
        # Keep source and sink even if they match (they shouldn't for input/output)
        mask[source] = True
        mask[sink] = True

        if mask.all():
            return 0  # No required ops to go through

        reduced_indices = np.where(mask)[0]
        if len(reduced_indices) < 2:
            return total_paths

        reduced_adj = adjacency_matrix[np.ix_(reduced_indices, reduced_indices)]

        # Find source and sink in reduced graph
        src_idx = np.where(reduced_indices == source)[0]
        snk_idx = np.where(reduced_indices == sink)[0]

        if len(src_idx) == 0 or len(snk_idx) == 0:
            return total_paths

        paths_avoiding = self._count_paths(reduced_adj, src_idx[0], snk_idx[0])

        return max(0, total_paths - paths_avoiding)

    def extract_all_features(self, adjacency_matrix: np.ndarray,
                              operations: Optional[List[str]] = None) -> np.ndarray:
        """
        Extract all biologically-inspired features.

        Returns:
            Feature vector of shape [35]:
            - Effective resistance: 4 features
            - Bow-tie decomposition: 6 features
            - Rich-club coefficients: 5 features
            - Motif census: 15 features (13 motifs + entropy + diversity)
            - Communicability: 4 features
            - Controllability: 3 features
            - Small-world: 4 features
            - Viability score: 1 feature

        Note: When operations are not provided, some features will be
        approximate (conv_path_fraction = 0, viability may be less accurate).
        """
        eff_resistance = self.compute_effective_resistance(adjacency_matrix)
        bowtie = self.compute_bowtie_features(adjacency_matrix, operations)
        rich_club = self.compute_rich_club_coefficient(adjacency_matrix)

        # Motif census can be expensive for larger graphs but NAS-Bench-101
        # has max 7 nodes, so C(7,3) = 35 triads -- very fast
        motifs = self.compute_motif_census(adjacency_matrix)

        communicability = self.compute_communicability(adjacency_matrix)
        controllability = self.compute_controllability(adjacency_matrix)
        small_world = self.compute_small_world_features(adjacency_matrix)

        # Viability score (single most impactful feature for broken arch detection)
        viability = self.compute_viability_score(adjacency_matrix, operations)

        # Handle NaN/Inf
        features = np.concatenate([
            eff_resistance,       # 4
            bowtie,               # 6
            rich_club,            # 5
            motifs,               # 15
            communicability,      # 4
            controllability,      # 3
            small_world,          # 4
            [viability],          # 1
        ])

        features = np.nan_to_num(features, nan=0.0, posinf=100.0, neginf=-100.0)
        return features.astype(np.float32)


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
                 use_ntk: bool = True,
                 use_biological: bool = False):
        """
        Initialize unified feature extractor.

        Args:
            use_topological: Include topological features
            use_spectral: Include spectral features
            use_information: Include information-theoretic features
            use_ntk: Include NTK-inspired features
            use_biological: Include biologically-inspired features (new)
        """
        self.extractors = {}
        self.use_biological = use_biological

        if use_topological:
            self.extractors['topological'] = TopologicalFeatureExtractor()
        if use_spectral:
            self.extractors['spectral'] = SpectralFeatureExtractor()
        if use_information:
            self.extractors['information'] = InformationTheoreticFeatureExtractor()
        if use_ntk:
            self.extractors['ntk'] = NTKFeatureExtractor()
        if use_biological:
            self.extractors['biological'] = BiologicalFeatureExtractor()

    def extract_all_features(self, adjacency_matrix: np.ndarray,
                              operations: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Extract all features organized by type.

        Args:
            adjacency_matrix: Binary adjacency matrix
            operations: Optional list of operation names (needed for biological features)

        Returns:
            Dictionary mapping feature type to feature vector
        """
        features = {}

        for name, extractor in self.extractors.items():
            if name == 'biological':
                features[name] = extractor.extract_all_features(
                    adjacency_matrix, operations)
            else:
                features[name] = extractor.extract_all_features(adjacency_matrix)

        return features

    def extract_concatenated_features(self, adjacency_matrix: np.ndarray,
                                       operations: Optional[List[str]] = None) -> np.ndarray:
        """
        Extract and concatenate all features into single vector.

        Args:
            adjacency_matrix: Binary adjacency matrix
            operations: Optional list of operation names (needed for biological features)

        Returns:
            Concatenated feature vector
        """
        feature_dict = self.extract_all_features(adjacency_matrix, operations)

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
            'biological': 42,
        }
        return sum(dims[name] for name in self.extractors.keys())

    def get_feature_names(self) -> List[str]:
        """Get names of all features."""
        names = []

        # Note: features are concatenated in sorted key order
        if 'biological' in self.extractors:
            names.extend([
                # Effective resistance (4)
                'eff_resistance_io', 'eff_resistance_mean',
                'eff_resistance_max', 'total_resistance',
                # Bow-tie decomposition (6)
                'input_output_connected', 'min_cut',
                'core_fraction', 'tube_fraction',
                'conv_path_fraction', 'effective_width',
                # Rich-club coefficients (5)
                'rich_club_k1', 'rich_club_k2', 'rich_club_k3',
                'rich_club_max', 'rich_club_normalized',
                # Motif census (15)
                'motif_m1', 'motif_m2', 'motif_m3', 'motif_m4',
                'motif_m5', 'motif_m6', 'motif_m7', 'motif_m8',
                'motif_m9', 'motif_m10', 'motif_m11', 'motif_m12',
                'motif_m13', 'motif_entropy', 'motif_diversity',
                # Communicability (4)
                'comm_io', 'comm_mean', 'comm_ratio', 'comm_asymmetry',
                # Controllability (3)
                'controllability', 'driver_fraction', 'rank_ratio',
                # Small-world (4)
                'clustering_coeff', 'avg_path_length',
                'small_world_sigma', 'degree_entropy',
                # Viability (1)
                'viability_score',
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

        if 'spectral' in self.extractors:
            names.extend([
                'lambda_1', 'lambda_2', 'lambda_3', 'lambda_4', 'lambda_5',
                'fiedler_value', 'spectral_gap',
                'heat_trace_0.1', 'heat_trace_1.0', 'heat_trace_10.0',
                'cheeger_const', 'norm_lambda_mean', 'norm_lambda_std',
                'spectral_radius'
            ])

        if 'topological' in self.extractors:
            names.extend([
                'betti_0', 'betti_1', 'betti_2',
                'persist_mean', 'persist_std', 'persist_max',
                'persist_min', 'persist_count', 'persist_total',
                'euler_char', 'persist_entropy', 'total_persistence'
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
