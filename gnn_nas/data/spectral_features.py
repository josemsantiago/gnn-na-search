"""
Spectral Graph Theory Features for Neural Architecture Analysis

This module implements advanced spectral features based on graph Laplacian
eigenvalues for predicting neural architecture performance and trainability.

Key Features:
1. Graph Laplacian eigenvalue statistics
2. Algebraic connectivity (Fiedler value)
3. Cheeger constant bounds
4. Heat kernel signatures
5. Spectral clustering features
6. Random walk analysis

Reference: SPECTRAL_GRAPH_THEORY_RESEARCH.md
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
from scipy.linalg import eigh, expm
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import warnings


class SpectralFeatureExtractor:
    """
    Extracts spectral graph theory features from architecture graphs.

    Features are based on the eigenvalue decomposition of the graph Laplacian
    and capture structural properties related to trainability and performance.
    """

    def __init__(
        self,
        normalized: bool = True,
        heat_time_scales: List[float] = [1.0],
        epsilon: float = 1e-10,
        use_sparse: bool = False
    ):
        """
        Initialize spectral feature extractor.

        Args:
            normalized: Whether to use normalized Laplacian (recommended)
            heat_time_scales: Time scales for heat kernel features
            epsilon: Small constant for numerical stability
            use_sparse: Use sparse eigensolvers for large graphs (>100 nodes)
        """
        self.normalized = normalized
        self.heat_time_scales = heat_time_scales
        self.epsilon = epsilon
        self.use_sparse = use_sparse

    def extract_all_features(
        self,
        adjacency_matrix: np.ndarray,
        feature_set: str = 'basic'
    ) -> Dict[str, float]:
        """
        Extract all spectral features from an adjacency matrix.

        Args:
            adjacency_matrix: Binary adjacency matrix (n x n)
            feature_set: 'basic' (15-20 features), 'extended' (30-40), or 'full' (50+)

        Returns:
            Dictionary of spectral features
        """
        # Compute Laplacian and eigenvalues
        L, eigenvalues, eigenvectors = self._compute_laplacian_decomposition(
            adjacency_matrix
        )

        features = {}

        # Always include basic features
        features.update(self.basic_spectral_statistics(eigenvalues))
        features.update(self.fiedler_value_features(eigenvalues, adjacency_matrix))
        features.update(self.cheeger_constant_features(eigenvalues))
        features.update(self.heat_kernel_features(eigenvalues))

        if feature_set in ['extended', 'full']:
            features.update(self.eigenvalue_multiplicity_features(eigenvalues))
            features.update(self.spectral_density_moments(eigenvalues, k=4))
            features.update(self.spectral_clustering_features(
                adjacency_matrix, eigenvectors
            ))

        if feature_set == 'full':
            features.update(self.random_walk_features(adjacency_matrix))
            features.update(self.effective_resistance_features(
                eigenvalues, eigenvectors
            ))
            features.update(self.pagerank_features(adjacency_matrix))

        return features

    def _compute_laplacian_decomposition(
        self,
        adjacency_matrix: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Laplacian matrix and its eigendecomposition.

        Args:
            adjacency_matrix: Adjacency matrix

        Returns:
            (Laplacian, eigenvalues, eigenvectors)
        """
        n = len(adjacency_matrix)

        # For DAGs, symmetrize the adjacency matrix
        A_sym = adjacency_matrix + adjacency_matrix.T

        if self.normalized:
            # Normalized Laplacian: L = I - D^(-1/2) A D^(-1/2)
            degrees = np.sum(A_sym, axis=1) + self.epsilon
            D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees))
            L = np.eye(n) - D_inv_sqrt @ A_sym @ D_inv_sqrt
        else:
            # Unnormalized Laplacian: L = D - A
            degrees = np.sum(A_sym, axis=1)
            D = np.diag(degrees)
            L = D - A_sym

        # Eigendecomposition
        if self.use_sparse and n > 100:
            # Use sparse solver for large graphs
            L_sparse = csr_matrix(L)
            k = min(n - 1, 20)  # Compute only first k eigenvalues
            eigenvalues, eigenvectors = eigsh(L_sparse, k=k, which='SM')
        else:
            # Use dense solver for small graphs
            eigenvalues, eigenvectors = eigh(L)

        # Clean numerical noise
        eigenvalues[np.abs(eigenvalues) < self.epsilon] = 0.0
        eigenvalues = np.sort(eigenvalues)

        return L, eigenvalues, eigenvectors

    # ========================================================================
    # CATEGORY 1: Basic Spectral Statistics
    # ========================================================================

    def basic_spectral_statistics(self, eigenvalues: np.ndarray) -> Dict[str, float]:
        """
        Basic eigenvalue statistics.

        Features:
        - spectral_gap: λ₂ - λ₁ (related to mixing time)
        - spectral_radius: λ_max (largest eigenvalue)
        - eigenvalue_variance: Variance of eigenvalue distribution
        - eigenvalue_entropy: Shannon entropy of normalized eigenvalues
        - spectral_spread: λ_max - λ_min

        Args:
            eigenvalues: Sorted eigenvalues

        Returns:
            Dictionary of features
        """
        n = len(eigenvalues)

        # Normalize eigenvalues for entropy calculation
        eig_sum = np.sum(eigenvalues) + self.epsilon
        normalized_eigs = eigenvalues / eig_sum

        # Shannon entropy
        entropy = -np.sum(normalized_eigs * np.log(normalized_eigs + self.epsilon))

        return {
            'spectral_gap': eigenvalues[1] - eigenvalues[0] if n > 1 else 0.0,
            'spectral_radius': eigenvalues[-1],
            'eigenvalue_variance': np.var(eigenvalues),
            'eigenvalue_entropy': entropy,
            'spectral_spread': eigenvalues[-1] - eigenvalues[0],
        }

    # ========================================================================
    # CATEGORY 2: Fiedler Value (Algebraic Connectivity)
    # ========================================================================

    def fiedler_value_features(
        self,
        eigenvalues: np.ndarray,
        adjacency_matrix: np.ndarray
    ) -> Dict[str, float]:
        """
        Algebraic connectivity features based on Fiedler value (λ₂).

        The Fiedler value measures graph connectivity robustness.
        Higher values indicate better connectivity and gradient flow.

        Args:
            eigenvalues: Sorted eigenvalues
            adjacency_matrix: Adjacency matrix

        Returns:
            Dictionary of features
        """
        n = len(eigenvalues)
        fiedler = eigenvalues[1] if n > 1 else 0.0

        # Robustness score (sigmoid transformation)
        connectivity_robustness = 1.0 / (1.0 + np.exp(-10 * fiedler))

        return {
            'fiedler_value': fiedler,
            'normalized_fiedler': fiedler / n,
            'fiedler_to_max_ratio': fiedler / (eigenvalues[-1] + self.epsilon),
            'algebraic_connectivity_score': fiedler * n,
            'connectivity_robustness': connectivity_robustness,
        }

    # ========================================================================
    # CATEGORY 3: Cheeger Constant
    # ========================================================================

    def cheeger_constant_features(self, eigenvalues: np.ndarray) -> Dict[str, float]:
        """
        Cheeger constant bounds and expansion properties.

        The Cheeger constant measures graph bottlenecks.
        Related to λ₂ via: λ₂/2 ≤ h(G) ≤ √(2λ₂)

        Args:
            eigenvalues: Sorted eigenvalues

        Returns:
            Dictionary of features
        """
        n = len(eigenvalues)
        fiedler = eigenvalues[1] if n > 1 else 0.0

        cheeger_lower = fiedler / 2.0
        cheeger_upper = np.sqrt(2.0 * fiedler)

        return {
            'cheeger_lower_bound': cheeger_lower,
            'cheeger_upper_bound': cheeger_upper,
            'cheeger_midpoint': (cheeger_lower + cheeger_upper) / 2.0,
            'cheeger_bound_width': cheeger_upper - cheeger_lower,
        }

    # ========================================================================
    # CATEGORY 4: Heat Kernel Features
    # ========================================================================

    def heat_kernel_features(self, eigenvalues: np.ndarray) -> Dict[str, float]:
        """
        Heat kernel features at multiple time scales.

        Heat kernel: H(t) = exp(-tL) describes information diffusion.
        Trace(H(t)) = Σᵢ exp(-tλᵢ) measures total heat capacity.

        Args:
            eigenvalues: Sorted eigenvalues

        Returns:
            Dictionary of features
        """
        features = {}

        for t in self.heat_time_scales:
            # Heat kernel trace
            heat_trace = np.sum(np.exp(-t * eigenvalues))
            features[f'heat_trace_t{t}'] = heat_trace

            # Heat decay rate
            features[f'heat_decay_rate_t{t}'] = -np.log(heat_trace + self.epsilon) / t

        # Long-term heat kernel persistence (t=10)
        features['heat_kernel_persistence'] = np.sum(np.exp(-10.0 * eigenvalues))

        return features

    # ========================================================================
    # CATEGORY 5: Eigenvalue Multiplicity
    # ========================================================================

    def eigenvalue_multiplicity_features(
        self,
        eigenvalues: np.ndarray,
        tolerance: float = 1e-5
    ) -> Dict[str, float]:
        """
        Eigenvalue multiplicity analysis.

        Repeated eigenvalues indicate symmetries in the graph.
        Distinct eigenvalues → higher expressivity.

        Args:
            eigenvalues: Sorted eigenvalues
            tolerance: Tolerance for considering eigenvalues equal

        Returns:
            Dictionary of features
        """
        # Round eigenvalues to tolerance
        rounded = np.round(eigenvalues / tolerance) * tolerance
        unique_vals, counts = np.unique(rounded, return_counts=True)

        return {
            'num_distinct_eigenvalues': len(unique_vals),
            'max_eigenvalue_multiplicity': int(np.max(counts)),
            'eigenvalue_degeneracy_ratio': len(unique_vals) / len(eigenvalues),
            'mean_eigenvalue_multiplicity': float(np.mean(counts)),
        }

    # ========================================================================
    # CATEGORY 6: Spectral Density Moments
    # ========================================================================

    def spectral_density_moments(
        self,
        eigenvalues: np.ndarray,
        k: int = 4
    ) -> Dict[str, float]:
        """
        Statistical moments of eigenvalue distribution.

        Higher moments capture the shape of the spectral density.

        Args:
            eigenvalues: Sorted eigenvalues
            k: Number of moments to compute

        Returns:
            Dictionary of features
        """
        normalized = eigenvalues / (np.sum(eigenvalues) + self.epsilon)

        features = {}
        for i in range(1, k + 1):
            features[f'spectral_moment_{i}'] = np.sum(normalized ** i)

        return features

    # ========================================================================
    # CATEGORY 7: Spectral Clustering Features
    # ========================================================================

    def spectral_clustering_features(
        self,
        adjacency_matrix: np.ndarray,
        eigenvectors: np.ndarray,
        k_clusters: int = 2
    ) -> Dict[str, float]:
        """
        Features based on spectral clustering (Fiedler vector).

        The Fiedler vector (2nd eigenvector) reveals natural graph partitions.

        Args:
            adjacency_matrix: Adjacency matrix
            eigenvectors: Eigenvectors of Laplacian
            k_clusters: Number of clusters for k-way partitioning

        Returns:
            Dictionary of features
        """
        n = len(adjacency_matrix)
        if n < 2 or eigenvectors.shape[1] < 2:
            return {}

        # Fiedler vector (second eigenvector)
        fiedler_vector = eigenvectors[:, 1]

        # Count zero crossings (sign changes)
        zero_crossings = np.sum(np.diff(np.sign(fiedler_vector)) != 0)

        # Partition balance (how balanced is the bipartition)
        median_val = np.median(fiedler_vector)
        partition_sizes = [
            np.sum(fiedler_vector <= median_val),
            np.sum(fiedler_vector > median_val)
        ]
        balance = min(partition_sizes) / max(partition_sizes)

        features = {
            'fiedler_variance': np.var(fiedler_vector),
            'fiedler_range': np.max(fiedler_vector) - np.min(fiedler_vector),
            'fiedler_zero_crossings': zero_crossings,
            'fiedler_bipartition_balance': balance,
            'fiedler_gradient': np.mean(np.abs(np.diff(fiedler_vector))),
        }

        return features

    # ========================================================================
    # CATEGORY 8: Random Walk Features
    # ========================================================================

    def random_walk_features(
        self,
        adjacency_matrix: np.ndarray,
        num_steps: List[int] = [1, 3, 5, 10]
    ) -> Dict[str, float]:
        """
        Random walk diffusion features.

        Analyzes how information spreads via random walks on the graph.

        Args:
            adjacency_matrix: Adjacency matrix
            num_steps: List of walk lengths to analyze

        Returns:
            Dictionary of features
        """
        # Symmetrize for undirected random walk
        A_sym = adjacency_matrix + adjacency_matrix.T

        # Transition matrix: P = D^(-1) A
        degrees = np.sum(A_sym, axis=1) + self.epsilon
        P = A_sym / degrees[:, np.newaxis]

        features = {}

        for k in num_steps:
            # Random walk after k steps
            P_k = np.linalg.matrix_power(P, k)

            # Entropy of each row (spreading)
            entropies = []
            for i in range(len(P)):
                row = P_k[i] + self.epsilon
                row = row / np.sum(row)
                entropy = -np.sum(row * np.log(row))
                entropies.append(entropy)

            features[f'rw_entropy_step{k}'] = np.mean(entropies)
            features[f'rw_return_prob_step{k}'] = np.mean(np.diag(P_k))
            features[f'rw_spread_step{k}'] = np.mean(np.var(P_k, axis=1))

        return features

    # ========================================================================
    # CATEGORY 9: Effective Resistance
    # ========================================================================

    def effective_resistance_features(
        self,
        eigenvalues: np.ndarray,
        eigenvectors: np.ndarray
    ) -> Dict[str, float]:
        """
        Effective resistance features (electrical network interpretation).

        Effective resistance between nodes relates to commute time.

        Args:
            eigenvalues: Sorted eigenvalues
            eigenvectors: Eigenvectors of Laplacian

        Returns:
            Dictionary of features
        """
        n = len(eigenvalues)

        # Pseudoinverse of Laplacian (skip first eigenvalue/eigenvector)
        if n < 2:
            return {}

        # L⁺ = Σᵢ₌₂ⁿ (1/λᵢ) φᵢφᵢᵀ
        L_pinv = np.zeros((n, n))
        for i in range(1, min(n, len(eigenvalues))):
            if eigenvalues[i] > self.epsilon:
                phi = eigenvectors[:, i:i+1]
                L_pinv += (1.0 / eigenvalues[i]) * (phi @ phi.T)

        # Pairwise effective resistances
        resistances = []
        for i in range(n):
            for j in range(i + 1, n):
                R_ij = L_pinv[i, i] + L_pinv[j, j] - 2 * L_pinv[i, j]
                resistances.append(R_ij)

        if len(resistances) == 0:
            return {}

        return {
            'mean_effective_resistance': np.mean(resistances),
            'max_effective_resistance': np.max(resistances),
            'resistance_variance': np.var(resistances),
            'total_effective_resistance': np.sum(resistances),  # Kirchhoff index
        }

    # ========================================================================
    # CATEGORY 10: PageRank Features
    # ========================================================================

    def pagerank_features(
        self,
        adjacency_matrix: np.ndarray,
        damping: float = 0.85
    ) -> Dict[str, float]:
        """
        PageRank-based node importance features.

        PageRank captures node importance via random walk with teleportation.

        Args:
            adjacency_matrix: Adjacency matrix
            damping: Damping factor (default 0.85)

        Returns:
            Dictionary of features
        """
        try:
            G = nx.DiGraph(adjacency_matrix)
            pagerank = nx.pagerank(G, alpha=damping)
            pr_values = np.array(list(pagerank.values()))

            # Gini coefficient
            sorted_pr = np.sort(pr_values)
            n = len(sorted_pr)
            index = np.arange(1, n + 1)
            gini = (2 * np.sum(index * sorted_pr)) / (n * np.sum(sorted_pr)) - (n + 1) / n

            # Entropy
            pr_normalized = pr_values / (np.sum(pr_values) + self.epsilon)
            entropy = -np.sum(pr_normalized * np.log(pr_normalized + self.epsilon))

            return {
                'pagerank_entropy': entropy,
                'pagerank_gini': gini,
                'pagerank_concentration': np.sum(pr_values ** 2),
                'pagerank_max_ratio': np.max(pr_values) / (np.mean(pr_values) + self.epsilon),
            }
        except Exception as e:
            warnings.warn(f"PageRank computation failed: {e}")
            return {}


# =============================================================================
# Convenience Functions
# =============================================================================

def extract_basic_spectral_features(adjacency_matrix: np.ndarray) -> Dict[str, float]:
    """
    Extract basic spectral features (15-20 features, fast computation).

    Recommended for initial experiments and production use.

    Args:
        adjacency_matrix: Binary adjacency matrix (n x n)

    Returns:
        Dictionary of spectral features
    """
    extractor = SpectralFeatureExtractor(normalized=True, heat_time_scales=[1.0])
    return extractor.extract_all_features(adjacency_matrix, feature_set='basic')


def extract_extended_spectral_features(adjacency_matrix: np.ndarray) -> Dict[str, float]:
    """
    Extract extended spectral features (30-40 features, moderate computation).

    Includes clustering and multiplicity features.

    Args:
        adjacency_matrix: Binary adjacency matrix (n x n)

    Returns:
        Dictionary of spectral features
    """
    extractor = SpectralFeatureExtractor(
        normalized=True,
        heat_time_scales=[0.1, 1.0, 10.0]
    )
    return extractor.extract_all_features(adjacency_matrix, feature_set='extended')


def extract_full_spectral_features(adjacency_matrix: np.ndarray) -> Dict[str, float]:
    """
    Extract full spectral features (50+ features, comprehensive analysis).

    Includes all random walk and resistance features.

    Args:
        adjacency_matrix: Binary adjacency matrix (n x n)

    Returns:
        Dictionary of spectral features
    """
    extractor = SpectralFeatureExtractor(
        normalized=True,
        heat_time_scales=[0.1, 1.0, 10.0]
    )
    return extractor.extract_all_features(adjacency_matrix, feature_set='full')


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == '__main__':
    # Example: NAS-Bench-101 architecture
    print("Spectral Feature Extraction Example")
    print("=" * 70)

    # Sample 7-node architecture graph
    adjacency_matrix = np.array([
        [0, 1, 1, 0, 0, 0, 0],  # Input node
        [0, 0, 0, 1, 1, 0, 0],  # Conv 1x1
        [0, 0, 0, 0, 1, 1, 0],  # Conv 3x3
        [0, 0, 0, 0, 0, 1, 1],  # MaxPool
        [0, 0, 0, 0, 0, 0, 1],  # Conv 1x1
        [0, 0, 0, 0, 0, 0, 1],  # Conv 3x3
        [0, 0, 0, 0, 0, 0, 0],  # Output node
    ])

    # Extract basic features
    print("\n1. BASIC SPECTRAL FEATURES (15-20 features)")
    print("-" * 70)
    basic_features = extract_basic_spectral_features(adjacency_matrix)
    for name, value in sorted(basic_features.items()):
        print(f"  {name:40s}: {value:.6f}")

    # Extract extended features
    print("\n2. EXTENDED SPECTRAL FEATURES (30-40 features)")
    print("-" * 70)
    extended_features = extract_extended_spectral_features(adjacency_matrix)
    print(f"  Total features: {len(extended_features)}")
    print(f"  Example features:")
    for name, value in list(sorted(extended_features.items()))[:10]:
        print(f"    {name:38s}: {value:.6f}")

    # Extract full features
    print("\n3. FULL SPECTRAL FEATURES (50+ features)")
    print("-" * 70)
    full_features = extract_full_spectral_features(adjacency_matrix)
    print(f"  Total features: {len(full_features)}")

    # Feature importance analysis
    print("\n4. KEY INSIGHTS")
    print("-" * 70)
    print(f"  Fiedler Value (connectivity): {basic_features['fiedler_value']:.4f}")
    print(f"  Spectral Gap (mixing):        {basic_features['spectral_gap']:.4f}")
    print(f"  Cheeger Lower Bound:          {basic_features['cheeger_lower_bound']:.4f}")
    print(f"  Heat Kernel Persistence:      {basic_features['heat_kernel_persistence']:.4f}")

    print("\n" + "=" * 70)
    print("Feature extraction complete!")
