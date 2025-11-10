"""
Random Architecture Search baseline.

Randomly samples architectures and uses GNN predictor to evaluate them.
This serves as a baseline to compare against more sophisticated search methods.
"""

import numpy as np
import logging
from typing import List, Tuple, Dict, Optional, Any
from tqdm import tqdm
import random

try:
    from nasbench import api
except ImportError:
    api = None

from gnn_nas.search.predictor import ArchitecturePredictor


logger = logging.getLogger(__name__)


class RandomSearch:
    """
    Random search for neural architectures.

    Simple baseline that randomly samples valid architectures
    and evaluates them with the GNN predictor.
    """

    OPERATIONS = [
        'input',
        'conv1x1-bn-relu',
        'conv3x3-bn-relu',
        'maxpool3x3',
        'output'
    ]

    def __init__(
        self,
        predictor: ArchitecturePredictor,
        nasbench_path: Optional[str] = None,
        num_samples: int = 1000,
        max_nodes: int = 7,
        max_edges: int = 9,
        seed: int = 42,
    ):
        """
        Initialize random search.

        Args:
            predictor: Trained architecture predictor
            nasbench_path: Path to NAS-Bench-101 data (for validation)
            num_samples: Number of architectures to sample
            max_nodes: Maximum number of nodes
            max_edges: Maximum number of edges
            seed: Random seed
        """
        self.predictor = predictor
        self.num_samples = num_samples
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.seed = seed

        # NAS-Bench-101 API for validation (optional)
        self.nasbench = None
        if nasbench_path and api is not None:
            try:
                self.nasbench = api.NASBench(nasbench_path)
                logger.info("Loaded NAS-Bench-101 API for ground truth validation")
            except Exception as e:
                logger.warning(f"Failed to load NAS-Bench-101: {e}")

        # Set random seeds
        random.seed(seed)
        np.random.seed(seed)

        # History
        self.history = {
            'all_fitness': [],
            'all_architectures': [],
            'best_fitness': [],
            'num_evaluations': [],
        }

    def search(self) -> Tuple[np.ndarray, List[str], float, Dict[str, Any]]:
        """
        Run random search.

        Returns:
            best_adjacency: Best architecture adjacency matrix
            best_operations: Best architecture operations
            best_fitness: Best fitness score
            search_history: Dictionary of search statistics
        """
        logger.info(f"Starting random search with {self.num_samples} samples")

        sampled_architectures = []
        fitness_scores = []

        best_fitness = -float('inf')
        best_arch = None

        # Sample and evaluate architectures
        pbar = tqdm(total=self.num_samples, desc="Random search")

        attempts = 0
        max_attempts = self.num_samples * 100

        while len(sampled_architectures) < self.num_samples and attempts < max_attempts:
            # Generate random architecture
            arch = self._generate_random_architecture()

            # Check validity
            if self._is_valid_architecture(arch):
                sampled_architectures.append(arch)

                # Evaluate
                fitness = self.predictor.predict(arch[0], arch[1])
                fitness_scores.append(fitness)

                # Track best
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_arch = arch

                # Update history
                self.history['all_fitness'].append(fitness)
                self.history['all_architectures'].append(arch)
                self.history['best_fitness'].append(best_fitness)
                self.history['num_evaluations'].append(
                    self.predictor.get_num_predictions()
                )

                pbar.update(1)
                pbar.set_postfix({'best': f'{best_fitness:.4f}'})

            attempts += 1

        pbar.close()

        if best_arch is None:
            raise RuntimeError("Failed to find any valid architecture")

        best_adjacency, best_operations = best_arch

        logger.info(f"Search completed!")
        logger.info(f"Best predicted fitness: {best_fitness:.4f}")
        logger.info(f"Total evaluations: {self.predictor.get_num_predictions()}")
        logger.info(f"Total attempts: {attempts}")

        # Optionally validate with ground truth
        if self.nasbench:
            try:
                spec = api.ModelSpec(best_adjacency, best_operations)
                metrics = self.nasbench.get_metrics_from_spec(spec)
                true_accuracy = np.mean([
                    m[108][0]['final_validation_accuracy']
                    for m in metrics[1]
                ])
                logger.info(f"Ground truth validation accuracy: {true_accuracy:.4f}")
                self.history['true_best_accuracy'] = true_accuracy
            except Exception as e:
                logger.warning(f"Failed to get ground truth: {e}")

        return best_adjacency, best_operations, best_fitness, self.history

    def _generate_random_architecture(self) -> Tuple[np.ndarray, List[str]]:
        """Generate a random architecture."""
        num_nodes = random.randint(2, self.max_nodes)

        # Random adjacency matrix (upper triangular for DAG)
        adjacency = np.zeros((num_nodes, num_nodes), dtype=np.int32)

        for i in range(num_nodes - 1):
            for j in range(i + 1, num_nodes):
                if random.random() < 0.5:
                    adjacency[i, j] = 1

        # Ensure connectivity from input to output
        for i in range(num_nodes - 1):
            if adjacency[i, :].sum() == 0:
                adjacency[i, random.randint(i + 1, num_nodes - 1)] = 1

        for j in range(1, num_nodes):
            if adjacency[:, j].sum() == 0:
                adjacency[random.randint(0, j - 1), j] = 1

        # Random operations
        operations = ['input']
        for _ in range(num_nodes - 2):
            op = random.choice([
                'conv1x1-bn-relu',
                'conv3x3-bn-relu',
                'maxpool3x3'
            ])
            operations.append(op)
        operations.append('output')

        return adjacency, operations

    def _is_valid_architecture(self, architecture: Tuple[np.ndarray, List[str]]) -> bool:
        """Check if architecture is valid."""
        adjacency, operations = architecture

        # Check size constraints
        num_nodes = len(operations)
        if num_nodes < 2 or num_nodes > self.max_nodes:
            return False

        num_edges = adjacency.sum()
        if num_edges > self.max_edges:
            return False

        # Check operations
        if operations[0] != 'input' or operations[-1] != 'output':
            return False

        # Check if it's a DAG
        if not np.allclose(adjacency, np.triu(adjacency)):
            return False

        # Check connectivity
        if not self._is_connected(adjacency):
            return False

        # Optionally check with NAS-Bench-101 API
        if self.nasbench:
            try:
                spec = api.ModelSpec(adjacency, operations)
                return self.nasbench.is_valid(spec)
            except Exception:
                return False

        return True

    def _is_connected(self, adjacency: np.ndarray) -> bool:
        """Check if there's a path from input to output."""
        num_nodes = adjacency.shape[0]
        visited = np.zeros(num_nodes, dtype=bool)

        queue = [0]
        visited[0] = True

        while queue:
            node = queue.pop(0)
            for next_node in range(num_nodes):
                if adjacency[node, next_node] and not visited[next_node]:
                    visited[next_node] = True
                    queue.append(next_node)

        return visited[-1]
