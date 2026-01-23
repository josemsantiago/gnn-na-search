"""
Evolutionary Architecture Search using GNN predictor.

Uses evolutionary algorithms to search for high-performing architectures
by evaluating candidates with the trained GNN predictor instead of
actually training them.
"""

import os
import numpy as np
import logging
from typing import List, Tuple, Dict, Optional, Any
from tqdm import tqdm
import random
from copy import deepcopy


def _patch_tensorflow_for_nasbench():
    """Patch TensorFlow 2.x for nasbench compatibility."""
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf

        class DummyClass:
            pass

        class DummyException(Exception):
            pass

        if not hasattr(tf.train, 'SessionRunHook'):
            tf.train.SessionRunHook = DummyClass
        if not hasattr(tf.train, 'CheckpointSaverListener'):
            tf.train.CheckpointSaverListener = DummyClass
        if not hasattr(tf.train, 'NanLossDuringTrainingError'):
            tf.train.NanLossDuringTrainingError = DummyException
        if not hasattr(tf.train, 'SessionRunArgs'):
            tf.train.SessionRunArgs = DummyClass
    except Exception:
        pass


_patch_tensorflow_for_nasbench()

try:
    from nasbench import api
except (ImportError, AttributeError):
    api = None

from gnn_nas.search.predictor import ArchitecturePredictor


logger = logging.getLogger(__name__)


class EvolutionarySearch:
    """
    Evolutionary search for neural architectures.

    Uses mutation and crossover operations to evolve a population
    of architectures, using GNN predictions for fitness evaluation.
    """

    # NAS-Bench-101 operation vocabulary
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
        population_size: int = 100,
        num_generations: int = 50,
        num_parents: int = 20,
        num_offspring: int = 80,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.7,
        tournament_size: int = 5,
        max_nodes: int = 7,
        max_edges: int = 9,
        seed: int = 42,
    ):
        """
        Initialize evolutionary search.

        Args:
            predictor: Trained architecture predictor
            nasbench_path: Path to NAS-Bench-101 data (for validation)
            population_size: Size of population
            num_generations: Number of generations
            num_parents: Number of parents to select
            num_offspring: Number of offspring to generate
            mutation_rate: Probability of mutation
            crossover_rate: Probability of crossover
            tournament_size: Size of tournament for selection
            max_nodes: Maximum number of nodes in architecture
            max_edges: Maximum number of edges in architecture
            seed: Random seed
        """
        self.predictor = predictor
        self.population_size = population_size
        self.num_generations = num_generations
        self.num_parents = num_parents
        self.num_offspring = num_offspring
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.tournament_size = tournament_size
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

        # Population and history
        self.population = []
        self.fitness_scores = []
        self.history = {
            'best_fitness': [],
            'mean_fitness': [],
            'best_architecture': [],
            'num_evaluations': [],
        }

    def search(self) -> Tuple[np.ndarray, List[str], float, Dict[str, Any]]:
        """
        Run evolutionary search.

        Returns:
            best_adjacency: Best architecture adjacency matrix
            best_operations: Best architecture operations
            best_fitness: Best fitness score
            search_history: Dictionary of search statistics
        """
        logger.info("Starting evolutionary search")
        logger.info(f"Population: {self.population_size}, "
                   f"Generations: {self.num_generations}")

        # Initialize population
        self._initialize_population()

        best_fitness = max(self.fitness_scores)
        best_idx = self.fitness_scores.index(best_fitness)
        best_arch = self.population[best_idx]

        logger.info(f"Initial best fitness: {best_fitness:.4f}")

        # Evolution loop
        for generation in range(self.num_generations):
            # Selection
            parents = self._select_parents()

            # Generate offspring
            offspring = []
            while len(offspring) < self.num_offspring:
                if random.random() < self.crossover_rate and len(parents) >= 2:
                    # Crossover
                    parent1, parent2 = random.sample(parents, 2)
                    child = self._crossover(parent1, parent2)
                else:
                    # Just select a parent
                    child = deepcopy(random.choice(parents))

                # Mutation
                if random.random() < self.mutation_rate:
                    child = self._mutate(child)

                # Validate
                if self._is_valid_architecture(child):
                    offspring.append(child)

            # Evaluate offspring
            offspring_fitness = self._evaluate_population(offspring)

            # Combine population and offspring
            combined_population = self.population + offspring
            combined_fitness = self.fitness_scores + offspring_fitness

            # Select survivors (top individuals)
            sorted_indices = np.argsort(combined_fitness)[::-1]
            survivor_indices = sorted_indices[:self.population_size]

            self.population = [combined_population[i] for i in survivor_indices]
            self.fitness_scores = [combined_fitness[i] for i in survivor_indices]

            # Track best
            current_best_fitness = self.fitness_scores[0]
            current_best_arch = self.population[0]

            if current_best_fitness > best_fitness:
                best_fitness = current_best_fitness
                best_arch = current_best_arch

            # Log progress
            mean_fitness = np.mean(self.fitness_scores)
            self.history['best_fitness'].append(best_fitness)
            self.history['mean_fitness'].append(mean_fitness)
            self.history['best_architecture'].append(deepcopy(best_arch))
            self.history['num_evaluations'].append(
                self.predictor.get_num_predictions()
            )

            logger.info(
                f"Generation {generation}: "
                f"best={best_fitness:.4f}, "
                f"mean={mean_fitness:.4f}, "
                f"evals={self.predictor.get_num_predictions()}"
            )

        # Extract best architecture
        best_adjacency, best_operations = best_arch

        logger.info(f"Search completed!")
        logger.info(f"Best predicted fitness: {best_fitness:.4f}")
        logger.info(f"Total evaluations: {self.predictor.get_num_predictions()}")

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

    def _initialize_population(self):
        """Initialize population with random valid architectures."""
        logger.info("Initializing population...")

        self.population = []
        attempts = 0
        max_attempts = self.population_size * 100

        while len(self.population) < self.population_size and attempts < max_attempts:
            arch = self._generate_random_architecture()
            if self._is_valid_architecture(arch):
                self.population.append(arch)
            attempts += 1

        if len(self.population) < self.population_size:
            raise RuntimeError(
                f"Failed to generate {self.population_size} valid architectures"
            )

        # Evaluate initial population
        self.fitness_scores = self._evaluate_population(self.population)

        logger.info(f"Initialized population of {len(self.population)} architectures")

    def _generate_random_architecture(self) -> Tuple[np.ndarray, List[str]]:
        """Generate a random architecture."""
        num_nodes = random.randint(2, self.max_nodes)

        # Random adjacency matrix (upper triangular for DAG)
        adjacency = np.zeros((num_nodes, num_nodes), dtype=np.int32)

        for i in range(num_nodes - 1):
            for j in range(i + 1, num_nodes):
                if random.random() < 0.5:
                    adjacency[i, j] = 1

        # Ensure connectivity
        # Make sure there's a path from input to output
        for i in range(num_nodes - 1):
            if adjacency[i, :].sum() == 0:  # No outgoing edges
                adjacency[i, random.randint(i + 1, num_nodes - 1)] = 1

        for j in range(1, num_nodes):
            if adjacency[:, j].sum() == 0:  # No incoming edges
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
        """Check if architecture is valid according to NAS-Bench-101 constraints."""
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

        # Check if it's a valid DAG
        if not self._is_dag(adjacency):
            return False

        # Check connectivity (path from input to output)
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

    def _is_dag(self, adjacency: np.ndarray) -> bool:
        """Check if adjacency matrix represents a directed acyclic graph."""
        # Check if upper triangular (sufficient for DAG in our case)
        return np.allclose(adjacency, np.triu(adjacency))

    def _is_connected(self, adjacency: np.ndarray) -> bool:
        """Check if there's a path from input (0) to output (last node)."""
        num_nodes = adjacency.shape[0]
        visited = np.zeros(num_nodes, dtype=bool)

        # BFS from input
        queue = [0]
        visited[0] = True

        while queue:
            node = queue.pop(0)
            for next_node in range(num_nodes):
                if adjacency[node, next_node] and not visited[next_node]:
                    visited[next_node] = True
                    queue.append(next_node)

        # Check if output is reachable
        return visited[-1]

    def _evaluate_population(self, population: List[Tuple]) -> List[float]:
        """Evaluate fitness for a population."""
        return self.predictor.predict_batch(population)

    def _select_parents(self) -> List[Tuple]:
        """Select parents using tournament selection."""
        parents = []

        for _ in range(self.num_parents):
            # Tournament
            tournament_indices = random.sample(
                range(len(self.population)),
                self.tournament_size
            )
            tournament_fitness = [self.fitness_scores[i] for i in tournament_indices]

            # Select best from tournament
            winner_idx = tournament_indices[np.argmax(tournament_fitness)]
            parents.append(deepcopy(self.population[winner_idx]))

        return parents

    def _crossover(
        self,
        parent1: Tuple[np.ndarray, List[str]],
        parent2: Tuple[np.ndarray, List[str]]
    ) -> Tuple[np.ndarray, List[str]]:
        """Perform crossover between two parents."""
        adj1, ops1 = parent1
        adj2, ops2 = parent2

        # Uniform crossover for operations (excluding input/output)
        child_ops = ['input']
        max_inner_nodes = max(len(ops1) - 2, len(ops2) - 2)

        for i in range(max_inner_nodes):
            if i < len(ops1) - 2 and i < len(ops2) - 2:
                child_ops.append(random.choice([ops1[i + 1], ops2[i + 1]]))
            elif i < len(ops1) - 2:
                child_ops.append(ops1[i + 1])
            else:
                child_ops.append(ops2[i + 1])

        child_ops.append('output')

        # Crossover for adjacency matrix
        num_nodes = len(child_ops)
        child_adj = np.zeros((num_nodes, num_nodes), dtype=np.int32)

        # Ensure we don't exceed size constraints
        if num_nodes > self.max_nodes:
            num_nodes = self.max_nodes
            child_ops = child_ops[:num_nodes]

        # Combine adjacency matrices
        for i in range(min(num_nodes, adj1.shape[0], adj2.shape[0])):
            for j in range(i + 1, min(num_nodes, adj1.shape[1], adj2.shape[1])):
                if i < adj1.shape[0] and j < adj1.shape[1] and adj1[i, j]:
                    if random.random() < 0.5:
                        child_adj[i, j] = 1
                if i < adj2.shape[0] and j < adj2.shape[1] and adj2[i, j]:
                    if random.random() < 0.5:
                        child_adj[i, j] = 1

        return child_adj, child_ops

    def _mutate(
        self,
        architecture: Tuple[np.ndarray, List[str]]
    ) -> Tuple[np.ndarray, List[str]]:
        """Mutate an architecture."""
        adjacency, operations = architecture
        adjacency = adjacency.copy()
        operations = operations.copy()

        mutation_type = random.choice(['operation', 'edge_add', 'edge_remove'])

        if mutation_type == 'operation':
            # Change a random operation (excluding input/output)
            if len(operations) > 2:
                idx = random.randint(1, len(operations) - 2)
                operations[idx] = random.choice([
                    'conv1x1-bn-relu',
                    'conv3x3-bn-relu',
                    'maxpool3x3'
                ])

        elif mutation_type == 'edge_add':
            # Add a random edge
            num_nodes = len(operations)
            attempts = 0
            while attempts < 10:
                i = random.randint(0, num_nodes - 2)
                j = random.randint(i + 1, num_nodes - 1)
                if adjacency[i, j] == 0 and adjacency.sum() < self.max_edges:
                    adjacency[i, j] = 1
                    break
                attempts += 1

        elif mutation_type == 'edge_remove':
            # Remove a random edge
            edges = np.argwhere(adjacency > 0)
            if len(edges) > 0:
                edge_to_remove = edges[random.randint(0, len(edges) - 1)]
                adjacency[edge_to_remove[0], edge_to_remove[1]] = 0

        return adjacency, operations
