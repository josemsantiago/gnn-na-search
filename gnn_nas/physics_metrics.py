"""
Physics-Inspired Metrics for Neural Architecture Performance Prediction

This module implements statistical mechanics approaches to analyzing neural architectures,
including free energy landscapes, phase transitions, spin glass models, and mean field theory.

Based on 2025 research in statistical mechanics of deep learning.
"""

import numpy as np
import torch
import networkx as nx
from typing import Dict, Tuple, List, Optional
from scipy import stats
from scipy.linalg import eigh


class PhysicsMetrics:
    """
    Computes physics-inspired metrics for neural architectures.

    These metrics are based on statistical mechanics, thermodynamics, and
    quantum field theory applied to neural networks.
    """

    def __init__(self, arch_graph):
        """
        Initialize with an ArchitectureGraph object.

        Args:
            arch_graph: ArchitectureGraph instance
        """
        self.arch_graph = arch_graph
        self.adjacency = arch_graph.adjacency_matrix
        self.operations = arch_graph.operations
        self.num_nodes = arch_graph.num_nodes

        # Precompute graph properties
        self.G = nx.DiGraph(self.adjacency)
        self.depth = self._compute_depth()
        self.width = self._compute_width()

    # =============================================================================
    # 1. FREE ENERGY LANDSCAPE METRICS
    # =============================================================================

    def compute_free_energy(self, temperature: float = 0.1) -> float:
        """
        Compute architecture free energy: F = E - TS

        Lower free energy typically correlates with better trainability.

        Args:
            temperature: Temperature parameter (controls entropy weight)

        Returns:
            Free energy estimate
        """
        # Energy term: architecture complexity
        energy = self._compute_energy()

        # Entropy term: diversity and flexibility
        entropy = self._compute_entropy()

        # Free energy
        free_energy = energy - temperature * entropy

        return free_energy

    def _compute_energy(self) -> float:
        """Compute energy term (complexity cost)."""
        num_params = self._estimate_parameter_count()
        depth = self.depth
        width = self.width

        # Energy increases with complexity
        energy = depth * np.log(width + 1) + np.log(num_params + 1)

        return energy

    def _compute_entropy(self) -> float:
        """Compute entropy term (diversity/flexibility)."""
        # Path diversity
        num_paths = self._count_all_paths()
        path_entropy = np.log(num_paths + 1)

        # Operation diversity
        op_entropy = self._compute_operation_entropy()

        # Connectivity entropy
        num_edges = self.adjacency.sum()
        max_edges = self.num_nodes * (self.num_nodes - 1) / 2
        connectivity_entropy = -num_edges/max_edges * np.log(num_edges/max_edges + 1e-10)

        total_entropy = path_entropy + op_entropy + connectivity_entropy

        return total_entropy

    def _compute_operation_entropy(self) -> float:
        """Shannon entropy of operation distribution."""
        from collections import Counter

        op_counts = Counter(self.operations)
        total = len(self.operations)

        entropy = 0.0
        for count in op_counts.values():
            p = count / total
            entropy -= p * np.log(p + 1e-10)

        return entropy

    # =============================================================================
    # 2. PHASE TRANSITION METRICS
    # =============================================================================

    def compute_criticality_metrics(self) -> Dict[str, float]:
        """
        Compute metrics related to phase transitions and criticality.

        Networks near criticality (edge of chaos) exhibit optimal trainability.

        Returns:
            Dictionary of criticality metrics
        """
        # Expected Jacobian spectral norm (chi parameter)
        chi = self._compute_jacobian_norm_estimate()

        # Criticality score (1.0 = perfect, 0.0 = far from critical)
        criticality_score = np.exp(-abs(np.log(chi + 1e-10)))

        # Order parameter (magnetization-like)
        order_parameter = self._compute_order_parameter()

        return {
            'chi': chi,
            'criticality_score': criticality_score,
            'order_parameter': order_parameter,
            'distance_to_criticality': abs(np.log(chi + 1e-10)),
        }

    def _compute_jacobian_norm_estimate(self) -> float:
        """
        Estimate expected spectral norm of Jacobian.

        At edge of chaos: chi ≈ 1.0
        """
        # Operation-dependent variance factors
        var_factors = []
        for op in self.operations:
            if op == 'input' or op == 'output':
                continue
            elif 'conv3x3' in op:
                var_factors.append(1.0)  # Variance preserving
            elif 'conv1x1' in op:
                var_factors.append(0.9)
            elif 'maxpool' in op:
                var_factors.append(0.5)

        if len(var_factors) == 0:
            return 1.0

        # Geometric mean of factors
        chi_per_layer = np.prod(var_factors) ** (1.0 / len(var_factors))

        # Accumulate over depth
        chi = chi_per_layer ** self.depth

        return chi

    def _compute_order_parameter(self) -> float:
        """
        Compute order parameter distinguishing phases.

        In spin systems: magnetization
        In neural nets: activation correlation
        """
        # Use connectivity as proxy for order
        # Highly connected = ordered phase
        # Sparse = disordered phase

        num_edges = self.adjacency.sum()
        max_edges = self.num_nodes ** 2

        order = num_edges / max_edges

        return order

    # =============================================================================
    # 3. REPLICA METHOD / SPIN GLASS METRICS
    # =============================================================================

    def compute_spin_glass_metrics(self, num_replicas: int = 10) -> Dict[str, float]:
        """
        Compute spin glass characterization metrics.

        Based on replica method and Edwards-Anderson model.

        Args:
            num_replicas: Number of replicas for overlap computation

        Returns:
            Dictionary of spin glass metrics
        """
        # Convert to spin representation
        J = self._get_coupling_matrix()

        # Compute frustration
        frustration = self._compute_frustration(J)

        # Compute Edwards-Anderson order parameter
        q_EA = self._compute_edwards_anderson_parameter(J)

        # Energy landscape roughness
        roughness = self._compute_landscape_roughness(J)

        # Replica overlaps
        overlap_stats = self._compute_replica_overlaps(num_replicas)

        return {
            'frustration': frustration,
            'q_EA': q_EA,
            'roughness': roughness,
            'spin_glass_score': q_EA * roughness,
            'mean_overlap': overlap_stats['mean'],
            'overlap_variance': overlap_stats['variance'],
        }

    def _get_coupling_matrix(self) -> np.ndarray:
        """
        Convert architecture to spin glass coupling matrix.

        Adjacency matrix represents couplings between spins (nodes).
        """
        # Add small random perturbations (represents initialization uncertainty)
        J = self.adjacency.astype(float)
        J = J + 0.1 * np.random.randn(*J.shape) * (J > 0)

        # Make symmetric for Ising model
        J = (J + J.T) / 2

        return J

    def _compute_frustration(self, J: np.ndarray) -> float:
        """
        Compute frustration in coupling matrix.

        Frustration = number of unsatisfiable constraints
        High frustration → spin glass behavior
        """
        N = J.shape[0]
        frustration = 0

        # Count frustrated triangles
        for i in range(N):
            for j in range(i+1, N):
                for k in range(j+1, N):
                    if abs(J[i,j]) > 0 and abs(J[j,k]) > 0 and abs(J[i,k]) > 0:
                        # Triangle exists - check frustration
                        signs = np.sign([J[i,j], J[j,k], J[i,k]])
                        if np.prod(signs) < 0:
                            frustration += 1

        # Normalize
        max_triangles = N * (N-1) * (N-2) / 6
        normalized_frustration = frustration / max(max_triangles, 1)

        return normalized_frustration

    def _compute_edwards_anderson_parameter(self, J: np.ndarray) -> float:
        """
        Compute Edwards-Anderson order parameter.

        Measures frozen-ness of spins.
        """
        # Use eigenvalue spectrum as proxy
        eigenvalues = np.linalg.eigvalsh(J)

        # EA parameter related to spectral gap
        lambda_max = np.max(np.abs(eigenvalues))
        lambda_bulk = np.mean(np.abs(eigenvalues))

        q_EA = (lambda_max - lambda_bulk) / (lambda_max + 1e-10)

        return q_EA

    def _compute_landscape_roughness(self, J: np.ndarray) -> float:
        """
        Compute roughness of energy landscape.

        High roughness = many local minima (spin glass phase)
        """
        # Estimate from eigenvalue distribution
        eigenvalues = np.linalg.eigvalsh(J)

        # Roughness = variance of eigenvalues
        roughness = np.std(eigenvalues)

        return roughness

    def _compute_replica_overlaps(self, num_replicas: int) -> Dict[str, float]:
        """
        Compute overlap distribution between replicas.

        In NAS: different initializations/perturbations of architecture.
        """
        # Generate replicas by perturbing adjacency matrix
        replicas = []
        for _ in range(num_replicas):
            # Random perturbation
            perturbed = self.adjacency + 0.2 * np.random.randn(*self.adjacency.shape)
            replicas.append(perturbed.flatten())

        # Compute pairwise overlaps
        overlaps = []
        for i in range(num_replicas):
            for j in range(i+1, num_replicas):
                # Normalized dot product
                overlap = np.dot(replicas[i], replicas[j])
                overlap /= (np.linalg.norm(replicas[i]) * np.linalg.norm(replicas[j]) + 1e-10)
                overlaps.append(overlap)

        return {
            'mean': np.mean(overlaps),
            'variance': np.var(overlaps),
            'min': np.min(overlaps),
            'max': np.max(overlaps),
        }

    # =============================================================================
    # 4. MEAN FIELD THEORY METRICS
    # =============================================================================

    def compute_mean_field_metrics(self) -> Dict[str, float]:
        """
        Compute mean field theory metrics.

        Related to infinite-width limits and feature learning capacity.

        Returns:
            Dictionary of mean field metrics
        """
        # Effective width
        n_eff = self._compute_effective_width()

        # Feature learning capacity
        feature_capacity = self._estimate_feature_learning_capacity()

        # Kernel adaptation potential
        kernel_potential = self._estimate_kernel_adaptation()

        return {
            'effective_width': n_eff,
            'feature_learning_capacity': feature_capacity,
            'kernel_adaptation_potential': kernel_potential,
            'ntk_regime_score': 1.0 - feature_capacity,  # NTK = lazy learning
        }

    def _compute_effective_width(self) -> float:
        """
        Compute effective width (not actual width).

        Accounts for pooling, connectivity, depth.
        """
        actual_width = self.width
        depth = self.depth

        # Depth factor (information bottleneck effect)
        depth_factor = 1.0 / np.sqrt(depth)

        # Pooling factor
        pooling_ops = sum(1 for op in self.operations if 'pool' in op)
        pool_factor = np.exp(-0.1 * pooling_ops)

        # Connectivity factor
        num_edges = self.adjacency.sum()
        max_edges = self.num_nodes ** 2
        connectivity_factor = num_edges / max_edges

        n_eff = actual_width * depth_factor * pool_factor * connectivity_factor

        return n_eff

    def _estimate_feature_learning_capacity(self) -> float:
        """
        Estimate capacity for feature learning vs lazy learning.

        Returns score in [0, 1] where 1 = strong feature learning.
        """
        depth = self.depth

        # Optimal depth for feature learning: 5-20 layers
        if depth < 3:
            depth_score = 0.3
        elif depth < 10:
            depth_score = 1.0
        else:
            depth_score = np.exp(-(depth - 10) / 10)

        # Operation diversity
        unique_ops = len(set(self.operations))
        max_unique = 5  # Number of operation types in NAS-Bench-101
        diversity_score = unique_ops / max_unique

        return 0.6 * depth_score + 0.4 * diversity_score

    def _estimate_kernel_adaptation(self) -> float:
        """
        Estimate potential for kernel adaptation during training.

        Related to deviation from NTK regime.
        """
        # More diverse architectures → more adaptation
        op_entropy = self._compute_operation_entropy()
        max_entropy = np.log(5)  # Maximum possible

        # More paths → more adaptation potential
        num_paths = self._count_all_paths()
        path_score = np.tanh(num_paths / 100)

        return 0.5 * (op_entropy / max_entropy) + 0.5 * path_score

    # =============================================================================
    # 5. THERMODYNAMIC LIMITS / SCALING METRICS
    # =============================================================================

    def compute_scaling_metrics(self) -> Dict[str, float]:
        """
        Compute metrics related to scaling laws and thermodynamic limits.

        Returns:
            Dictionary of scaling metrics
        """
        # Estimate scaling exponents
        alpha, beta = self._estimate_scaling_exponents()

        # Thermodynamic depth
        thermo_depth = self._compute_thermodynamic_depth()

        # Critical dimension
        critical_dim = self._estimate_critical_dimension()

        return {
            'alpha': alpha,  # Parameter scaling exponent
            'beta': beta,   # Data scaling exponent
            'thermodynamic_depth': thermo_depth,
            'critical_dimension': critical_dim,
        }

    def _estimate_scaling_exponents(self) -> Tuple[float, float]:
        """
        Estimate neural scaling law exponents.

        Loss ~ P^(-alpha) * D^(-beta)

        Returns:
            (alpha, beta): Parameter and data scaling exponents
        """
        # Alpha: parameter scaling
        n_eff = self._compute_effective_width()
        feature_capacity = self._estimate_feature_learning_capacity()

        alpha = 0.1 + 0.1 * np.log(n_eff + 1) * feature_capacity
        alpha = np.clip(alpha, 0.05, 0.5)

        # Beta: data scaling
        expressivity = self._compute_expressivity_score()
        beta = 0.1 + 0.1 * expressivity
        beta = np.clip(beta, 0.05, 0.3)

        return alpha, beta

    def _compute_thermodynamic_depth(self) -> float:
        """
        Compute thermodynamic depth (separation of scales).

        Number of hierarchical levels in representation.
        """
        # Use actual depth as proxy
        # Could be refined with layer-wise analysis
        return np.log2(self.depth + 1)

    def _estimate_critical_dimension(self) -> float:
        """
        Estimate effective dimensionality at criticality.

        Predicts sample complexity.
        """
        # Related to number of parameters and depth
        num_params = self._estimate_parameter_count()
        depth = self.depth

        # Critical dimension
        d_c = np.log(num_params + 1) / np.log(depth + 1)

        return d_c

    # =============================================================================
    # 6. INFORMATION-THEORETIC METRICS
    # =============================================================================

    def compute_information_metrics(self) -> Dict[str, float]:
        """
        Compute information-theoretic metrics.

        Based on information bottleneck theory.

        Returns:
            Dictionary of information metrics
        """
        # Information bottleneck capacity
        ib_capacity = self._compute_ib_capacity()

        # Compression ratio
        compression = self._estimate_compression_ratio()

        return {
            'ib_capacity': ib_capacity,
            'compression_ratio': compression,
        }

    def _compute_ib_capacity(self) -> float:
        """
        Estimate information bottleneck capacity.

        Capacity = minimum width along depth (bits).
        """
        # Find bottleneck
        widths = self._compute_widths_per_layer()
        bottleneck_width = np.min(widths) if len(widths) > 0 else self.width

        # Information capacity (bits)
        capacity = bottleneck_width * np.log2(bottleneck_width + 1)

        # Normalize by depth
        normalized_capacity = capacity / (self.depth + 1)

        return normalized_capacity

    def _estimate_compression_ratio(self) -> float:
        """
        Estimate compression ratio (input dim / bottleneck dim).
        """
        widths = self._compute_widths_per_layer()

        if len(widths) > 1:
            input_width = widths[0]
            bottleneck = np.min(widths[1:-1]) if len(widths) > 2 else widths[-1]
            ratio = input_width / (bottleneck + 1e-10)
        else:
            ratio = 1.0

        return ratio

    # =============================================================================
    # 7. HESSIAN-BASED METRICS
    # =============================================================================

    def compute_landscape_metrics(self) -> Dict[str, float]:
        """
        Compute loss landscape metrics.

        Related to Hessian spectrum and sharpness.

        Returns:
            Dictionary of landscape metrics
        """
        # Expected sharpness
        sharpness = self._estimate_expected_sharpness()

        # Landscape flatness score
        flatness = 1.0 / (1.0 + sharpness)

        return {
            'expected_sharpness': sharpness,
            'flatness_score': flatness,
        }

    def _estimate_expected_sharpness(self) -> float:
        """
        Estimate expected sharpness of loss landscape.

        Sharpness predicts generalization:
        - Flat minima → good generalization
        - Sharp minima → poor generalization
        """
        num_params = self._estimate_parameter_count()
        depth = self.depth

        # Implicit regularization
        pooling_ops = sum(1 for op in self.operations if 'pool' in op)
        num_edges = self.adjacency.sum()
        max_edges = self.num_nodes ** 2

        regularization = pooling_ops / (depth + 1) + (1 - num_edges/max_edges)

        # Expected sharpness (log scale)
        sharpness = np.log(num_params + 1) * depth / (1 + regularization)

        return sharpness

    # =============================================================================
    # HELPER METHODS
    # =============================================================================

    def _compute_depth(self) -> int:
        """Compute network depth (longest path)."""
        if self.num_nodes == 0:
            return 0

        depths = {}
        for node in nx.topological_sort(self.G):
            if node == 0:  # Input
                depths[node] = 0
            else:
                preds = list(self.G.predecessors(node))
                if preds:
                    depths[node] = max(depths[p] for p in preds) + 1
                else:
                    depths[node] = 0

        return max(depths.values()) if depths else 0

    def _compute_width(self) -> int:
        """Estimate average width of network."""
        # Exclude input and output
        internal_nodes = self.num_nodes - 2
        return max(internal_nodes, 1)

    def _compute_widths_per_layer(self) -> List[int]:
        """Compute width at each layer (depth level)."""
        depths = {}
        for node in nx.topological_sort(self.G):
            if node == 0:
                depths[node] = 0
            else:
                preds = list(self.G.predecessors(node))
                if preds:
                    depths[node] = max(depths[p] for p in preds) + 1
                else:
                    depths[node] = 0

        # Count nodes at each depth
        max_depth = max(depths.values()) if depths else 0
        widths = [0] * (max_depth + 1)

        for node, depth in depths.items():
            widths[depth] += 1

        return widths

    def _estimate_parameter_count(self) -> int:
        """Rough estimate of number of parameters."""
        # Very rough estimate based on ops and connections
        num_edges = self.adjacency.sum()
        width = self.width

        # Assume each edge has ~width^2 parameters
        params = num_edges * width * width

        return int(params)

    def _count_all_paths(self) -> int:
        """Count all paths from input to output."""
        if self.num_nodes < 2:
            return 0

        input_node = 0
        output_node = self.num_nodes - 1

        # Use dynamic programming
        paths = [0] * self.num_nodes
        paths[input_node] = 1

        for node in nx.topological_sort(self.G):
            if node == input_node:
                continue
            preds = list(self.G.predecessors(node))
            paths[node] = sum(paths[p] for p in preds)

        return paths[output_node]

    def _compute_expressivity_score(self) -> float:
        """
        Compute expressivity score of architecture.

        Based on depth, width, operations, connectivity.
        """
        # Depth component
        depth_score = np.tanh(self.depth / 10)

        # Width component
        width_score = np.tanh(self.width / 10)

        # Operation diversity
        unique_ops = len(set(self.operations))
        diversity_score = unique_ops / 5

        # Path complexity
        num_paths = self._count_all_paths()
        path_score = np.tanh(num_paths / 100)

        # Weighted combination
        expressivity = (
            0.3 * depth_score +
            0.2 * width_score +
            0.2 * diversity_score +
            0.3 * path_score
        )

        return expressivity

    # =============================================================================
    # MAIN INTERFACE
    # =============================================================================

    def compute_all_metrics(self) -> Dict[str, float]:
        """
        Compute all physics-inspired metrics.

        Returns:
            Dictionary containing all 21+ metrics
        """
        all_metrics = {}

        # 1. Free energy metrics
        all_metrics['free_energy'] = self.compute_free_energy()

        # 2. Criticality metrics
        all_metrics.update(self.compute_criticality_metrics())

        # 3. Spin glass metrics
        all_metrics.update(self.compute_spin_glass_metrics())

        # 4. Mean field metrics
        all_metrics.update(self.compute_mean_field_metrics())

        # 5. Scaling metrics
        all_metrics.update(self.compute_scaling_metrics())

        # 6. Information metrics
        all_metrics.update(self.compute_information_metrics())

        # 7. Landscape metrics
        all_metrics.update(self.compute_landscape_metrics())

        return all_metrics

    def get_feature_vector(self) -> np.ndarray:
        """
        Get all metrics as a feature vector for ML models.

        Returns:
            Numpy array of physics-inspired features
        """
        metrics = self.compute_all_metrics()

        # Order matters for consistency
        feature_names = [
            'free_energy',
            'chi',
            'criticality_score',
            'order_parameter',
            'frustration',
            'q_EA',
            'roughness',
            'spin_glass_score',
            'effective_width',
            'feature_learning_capacity',
            'kernel_adaptation_potential',
            'alpha',
            'beta',
            'thermodynamic_depth',
            'critical_dimension',
            'ib_capacity',
            'compression_ratio',
            'expected_sharpness',
            'flatness_score',
        ]

        feature_vector = np.array([metrics.get(name, 0.0) for name in feature_names])

        return feature_vector


def compute_physics_features_batch(arch_graphs: List) -> np.ndarray:
    """
    Compute physics features for a batch of architectures.

    Args:
        arch_graphs: List of ArchitectureGraph objects

    Returns:
        Numpy array of shape (num_archs, num_features)
    """
    features = []

    for arch_graph in arch_graphs:
        physics = PhysicsMetrics(arch_graph)
        feature_vec = physics.get_feature_vector()
        features.append(feature_vec)

    return np.array(features)
