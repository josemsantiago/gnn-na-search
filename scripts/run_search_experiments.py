#!/usr/bin/env python3
"""
Comprehensive Search Experiments for GNN-NAS.

This script runs publication-quality search experiments on both NAS-Bench-101
and NAS-Bench-201, following standard protocols from the literature.

Standard Baselines (from NAS-Bench papers):
1. Random Search (RS)
2. Regularized Evolution (RE)

Experimental Protocol:
- Multiple seeds (5) for statistical significance
- Multiple query budgets (100, 500, 1000, 5000)
- Ground truth validation against benchmark
- Comparison metrics: Best accuracy found, regret, search efficiency

Reference Papers:
- NAS-Bench-101: Ying et al., "Towards Reproducible Neural Architecture Search" (ICML 2019)
- NAS-Bench-201: Dong & Yang, "Extending the Scope of Reproducible NAS" (ICLR 2020)
- Real et al., "Regularized Evolution for Image Classifier Architecture Search" (AAAI 2019)

Author: Jose Santiago Echevarria
Date: January 2025
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import torch
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gnn_nas.models.registry import create_model
from gnn_nas.search.predictor import ArchitecturePredictor

logger = logging.getLogger(__name__)


# =============================================================================
# NAS-Bench-101 Search Classes
# =============================================================================

class NASBench101Searcher:
    """
    Base class for NAS-Bench-101 architecture search.

    Implements search over the NAS-Bench-101 search space using
    a trained GNN predictor for fitness evaluation.
    """

    OPERATIONS = ['input', 'conv1x1-bn-relu', 'conv3x3-bn-relu', 'maxpool3x3', 'output']
    INNER_OPS = ['conv1x1-bn-relu', 'conv3x3-bn-relu', 'maxpool3x3']
    MAX_NODES = 7
    MAX_EDGES = 9

    def __init__(
        self,
        predictor: ArchitecturePredictor,
        nasbench_api=None,
        seed: int = 42,
    ):
        self.predictor = predictor
        self.nasbench = nasbench_api
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.history = {
            'queries': [],
            'predicted_fitness': [],
            'true_accuracy': [],
            'best_accuracy_so_far': [],
            'architectures': [],
        }

    def _generate_random_architecture(self) -> Tuple[np.ndarray, List[str]]:
        """Generate a random valid architecture."""
        num_nodes = self.rng.randint(3, self.MAX_NODES + 1)

        # Generate adjacency matrix (upper triangular)
        adjacency = np.zeros((num_nodes, num_nodes), dtype=np.int32)
        for i in range(num_nodes - 1):
            for j in range(i + 1, num_nodes):
                if self.rng.random() < 0.5:
                    adjacency[i, j] = 1

        # Ensure connectivity
        for i in range(num_nodes - 1):
            if adjacency[i, :].sum() == 0:
                adjacency[i, self.rng.randint(i + 1, num_nodes)] = 1
        for j in range(1, num_nodes):
            if adjacency[:, j].sum() == 0:
                adjacency[self.rng.randint(0, j), j] = 1

        # Enforce edge limit
        while adjacency.sum() > self.MAX_EDGES:
            edges = np.argwhere(adjacency > 0)
            if len(edges) == 0:
                break
            edge_idx = self.rng.randint(0, len(edges))
            adjacency[edges[edge_idx][0], edges[edge_idx][1]] = 0
            # Re-ensure connectivity
            if not self._is_connected(adjacency):
                adjacency[edges[edge_idx][0], edges[edge_idx][1]] = 1

        # Generate operations
        operations = ['input']
        for _ in range(num_nodes - 2):
            operations.append(self.rng.choice(self.INNER_OPS))
        operations.append('output')

        return adjacency, operations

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

    def _is_valid(self, adjacency: np.ndarray, operations: List[str]) -> bool:
        """Check if architecture is valid."""
        num_nodes = len(operations)
        if num_nodes < 2 or num_nodes > self.MAX_NODES:
            return False
        if adjacency.sum() > self.MAX_EDGES:
            return False
        if operations[0] != 'input' or operations[-1] != 'output':
            return False
        if not np.allclose(adjacency, np.triu(adjacency)):
            return False
        if not self._is_connected(adjacency):
            return False

        # Check with NAS-Bench API if available
        if self.nasbench:
            try:
                from nasbench import api
                spec = api.ModelSpec(adjacency, operations)
                return self.nasbench.is_valid(spec)
            except:
                pass

        return True

    def _evaluate(self, adjacency: np.ndarray, operations: List[str]) -> Tuple[float, float]:
        """
        Evaluate architecture.

        Returns:
            predicted_fitness: GNN prediction
            true_accuracy: Ground truth from benchmark (or predicted if unavailable)
        """
        predicted = self.predictor.predict(adjacency, operations)

        true_accuracy = predicted  # Default to predicted
        if self.nasbench:
            try:
                from nasbench import api
                spec = api.ModelSpec(adjacency, operations)
                _, metrics = self.nasbench.get_metrics_from_spec(spec)
                # Average over 3 runs at epoch 108
                true_accuracy = np.mean([
                    m[108][0]['final_validation_accuracy']
                    for m in metrics
                ])
            except:
                pass

        return predicted, true_accuracy

    def _record(self, adjacency, operations, predicted, true_accuracy):
        """Record evaluation to history."""
        self.history['queries'].append(len(self.history['queries']) + 1)
        self.history['predicted_fitness'].append(predicted)
        self.history['true_accuracy'].append(true_accuracy)
        self.history['architectures'].append((adjacency.tolist(), operations))

        best_so_far = max(self.history['true_accuracy'])
        self.history['best_accuracy_so_far'].append(best_so_far)


class RandomSearch101(NASBench101Searcher):
    """Random search for NAS-Bench-101."""

    def search(self, num_queries: int) -> Dict[str, Any]:
        """Run random search."""
        logger.info(f"Running Random Search with {num_queries} queries (seed={self.seed})")

        for _ in tqdm(range(num_queries), desc="Random Search"):
            # Generate and validate
            attempts = 0
            while attempts < 100:
                adj, ops = self._generate_random_architecture()
                if self._is_valid(adj, ops):
                    break
                attempts += 1

            if attempts >= 100:
                continue

            # Evaluate
            predicted, true_acc = self._evaluate(adj, ops)
            self._record(adj, ops, predicted, true_acc)

        return self.history


class RegularizedEvolution101(NASBench101Searcher):
    """
    Regularized Evolution for NAS-Bench-101.

    Based on: Real et al., "Regularized Evolution for Image Classifier
    Architecture Search" (AAAI 2019)
    """

    def __init__(
        self,
        predictor: ArchitecturePredictor,
        nasbench_api=None,
        seed: int = 42,
        population_size: int = 50,
        tournament_size: int = 10,
    ):
        super().__init__(predictor, nasbench_api, seed)
        self.population_size = population_size
        self.tournament_size = tournament_size
        self.population = []  # List of (adjacency, operations, true_accuracy)

    def _mutate(self, adjacency: np.ndarray, operations: List[str]) -> Tuple[np.ndarray, List[str]]:
        """Mutate an architecture."""
        adjacency = adjacency.copy()
        operations = operations.copy()

        mutation_type = self.rng.choice(['hidden_op', 'edge'])

        if mutation_type == 'hidden_op' and len(operations) > 2:
            # Mutate a hidden operation
            idx = self.rng.randint(1, len(operations) - 1)
            operations[idx] = self.rng.choice(self.INNER_OPS)

        elif mutation_type == 'edge':
            # Mutate an edge (add or remove)
            if self.rng.random() < 0.5 and adjacency.sum() < self.MAX_EDGES:
                # Add edge
                num_nodes = len(operations)
                for _ in range(10):
                    i = self.rng.randint(0, num_nodes - 1)
                    j = self.rng.randint(i + 1, num_nodes)
                    if adjacency[i, j] == 0:
                        adjacency[i, j] = 1
                        break
            else:
                # Remove edge
                edges = np.argwhere(adjacency > 0)
                if len(edges) > 1:
                    idx = self.rng.randint(0, len(edges))
                    i, j = edges[idx]
                    adjacency[i, j] = 0
                    # Restore if disconnected
                    if not self._is_connected(adjacency):
                        adjacency[i, j] = 1

        return adjacency, operations

    def search(self, num_queries: int) -> Dict[str, Any]:
        """Run regularized evolution."""
        logger.info(f"Running Regularized Evolution with {num_queries} queries (seed={self.seed})")

        # Initialize population
        while len(self.population) < self.population_size:
            attempts = 0
            while attempts < 100:
                adj, ops = self._generate_random_architecture()
                if self._is_valid(adj, ops):
                    break
                attempts += 1

            if attempts >= 100:
                continue

            predicted, true_acc = self._evaluate(adj, ops)
            self._record(adj, ops, predicted, true_acc)
            self.population.append((adj, ops, true_acc))

        # Evolution
        queries_used = len(self.population)
        pbar = tqdm(total=num_queries - queries_used, desc="Regularized Evolution")

        while queries_used < num_queries:
            # Tournament selection
            tournament_indices = self.rng.choice(
                len(self.population), size=self.tournament_size, replace=False
            )
            tournament = [self.population[i] for i in tournament_indices]
            parent_idx = np.argmax([ind[2] for ind in tournament])
            parent = tournament[parent_idx]

            # Mutate
            attempts = 0
            while attempts < 100:
                child_adj, child_ops = self._mutate(parent[0], parent[1])
                if self._is_valid(child_adj, child_ops):
                    break
                attempts += 1

            if attempts >= 100:
                continue

            # Evaluate child
            predicted, true_acc = self._evaluate(child_adj, child_ops)
            self._record(child_adj, child_ops, predicted, true_acc)

            # Add child to population, remove oldest
            self.population.append((child_adj, child_ops, true_acc))
            self.population.pop(0)  # Remove oldest (regularization)

            queries_used += 1
            pbar.update(1)

        pbar.close()
        return self.history


# =============================================================================
# NAS-Bench-201 Search Classes
# =============================================================================

class NASBench201Searcher:
    """
    Base class for NAS-Bench-201 architecture search.

    NAS-Bench-201 has a fixed topology with 6 edges and 5 operation choices per edge.
    """

    OPERATIONS = ['none', 'skip_connect', 'nor_conv_1x1', 'nor_conv_3x3', 'avg_pool_3x3']
    NUM_EDGES = 6

    def __init__(
        self,
        predictor: ArchitecturePredictor,
        nats_api=None,
        dataset: str = 'cifar10',
        seed: int = 42,
    ):
        self.predictor = predictor
        self.nats_api = nats_api
        self.dataset = dataset
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.history = {
            'queries': [],
            'predicted_fitness': [],
            'true_accuracy': [],
            'best_accuracy_so_far': [],
            'arch_indices': [],
        }

    def _generate_random_architecture(self) -> List[str]:
        """Generate a random architecture (list of 6 operations)."""
        return [self.rng.choice(self.OPERATIONS) for _ in range(self.NUM_EDGES)]

    def _arch_to_string(self, operations: List[str]) -> str:
        """Convert operations to NAS-Bench-201 string format."""
        # Format: |op0~0|+|op1~0|op2~1|+|op3~0|op4~1|op5~2|
        return f"|{operations[0]}~0|+|{operations[1]}~0|{operations[2]}~1|+|{operations[3]}~0|{operations[4]}~1|{operations[5]}~2|"

    def _evaluate(self, operations: List[str]) -> Tuple[float, float]:
        """Evaluate architecture."""
        # For search experiments, we query the benchmark directly for ground truth
        predicted = 0.0
        true_accuracy = 0.0

        if self.nats_api:
            try:
                arch_str = self._arch_to_string(operations)
                arch_idx = self.nats_api.query_index_by_arch(arch_str)
                info = self.nats_api.get_more_info(arch_idx, self.dataset, hp='200', is_random=False)
                true_accuracy = info.get('test-accuracy', 0.0) / 100.0
                predicted = true_accuracy  # Use ground truth for search
            except Exception as e:
                # Only log first few errors to avoid spam
                if len(self.history['queries']) < 5:
                    logger.warning(f"Evaluation failed for {arch_str}: {e}")
                true_accuracy = 0.0

        return predicted, true_accuracy

    def _record(self, operations, predicted, true_accuracy, arch_idx=None):
        """Record evaluation."""
        self.history['queries'].append(len(self.history['queries']) + 1)
        self.history['predicted_fitness'].append(predicted)
        self.history['true_accuracy'].append(true_accuracy)
        self.history['arch_indices'].append(arch_idx)

        best_so_far = max(self.history['true_accuracy'])
        self.history['best_accuracy_so_far'].append(best_so_far)


class RandomSearch201(NASBench201Searcher):
    """Random search for NAS-Bench-201."""

    def search(self, num_queries: int) -> Dict[str, Any]:
        """Run random search."""
        logger.info(f"Running Random Search on NAS-Bench-201 ({self.dataset}) with {num_queries} queries")

        for _ in tqdm(range(num_queries), desc="Random Search 201"):
            ops = self._generate_random_architecture()
            predicted, true_acc = self._evaluate(ops)
            self._record(ops, predicted, true_acc)

        return self.history


class RegularizedEvolution201(NASBench201Searcher):
    """Regularized Evolution for NAS-Bench-201."""

    def __init__(
        self,
        predictor: ArchitecturePredictor,
        nats_api=None,
        dataset: str = 'cifar10',
        seed: int = 42,
        population_size: int = 50,
        tournament_size: int = 10,
    ):
        super().__init__(predictor, nats_api, dataset, seed)
        self.population_size = population_size
        self.tournament_size = tournament_size
        self.population = []

    def _mutate(self, operations: List[str]) -> List[str]:
        """Mutate an architecture by changing one operation."""
        operations = operations.copy()
        idx = self.rng.randint(0, self.NUM_EDGES)
        operations[idx] = self.rng.choice(self.OPERATIONS)
        return operations

    def search(self, num_queries: int) -> Dict[str, Any]:
        """Run regularized evolution."""
        logger.info(f"Running Regularized Evolution on NAS-Bench-201 ({self.dataset}) with {num_queries} queries")

        # Initialize population
        while len(self.population) < self.population_size:
            ops = self._generate_random_architecture()
            predicted, true_acc = self._evaluate(ops)
            self._record(ops, predicted, true_acc)
            self.population.append((ops, true_acc))

        # Evolution
        queries_used = len(self.population)
        pbar = tqdm(total=num_queries - queries_used, desc="RE 201")

        while queries_used < num_queries:
            # Tournament selection
            tournament_indices = self.rng.choice(
                len(self.population), size=min(self.tournament_size, len(self.population)), replace=False
            )
            tournament = [self.population[i] for i in tournament_indices]
            parent_idx = np.argmax([ind[1] for ind in tournament])
            parent = tournament[parent_idx]

            # Mutate
            child_ops = self._mutate(parent[0])
            predicted, true_acc = self._evaluate(child_ops)
            self._record(child_ops, predicted, true_acc)

            # Add child, remove oldest
            self.population.append((child_ops, true_acc))
            self.population.pop(0)

            queries_used += 1
            pbar.update(1)

        pbar.close()
        return self.history


# =============================================================================
# Experiment Runner
# =============================================================================

def load_predictor(checkpoint_path: str, device: str) -> ArchitecturePredictor:
    """Load trained GNN predictor."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint['model_config']
    model_type = model_config.get('model_type', 'GINPredictor')

    model = create_model(
        model_type.replace('Predictor', '').lower(),
        input_dim=model_config.get('input_dim', 11),
        hidden_dim=model_config.get('hidden_dim', 128),
        num_layers=model_config.get('num_layers', 5),
        dropout=model_config.get('dropout', 0.1),
        pooling=model_config.get('pooling', 'mean'),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return ArchitecturePredictor(model, device=device)


def run_experiments_101(
    predictor: ArchitecturePredictor,
    nasbench_path: str,
    output_dir: Path,
    seeds: List[int],
    query_budgets: List[int],
):
    """Run all NAS-Bench-101 search experiments."""
    logger.info("="*60)
    logger.info("NAS-Bench-101 Search Experiments")
    logger.info("="*60)

    # Load NAS-Bench-101 API
    nasbench = None
    try:
        # Patch TensorFlow
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf
        if not hasattr(tf.train, 'SessionRunHook'):
            tf.train.SessionRunHook = type('SessionRunHook', (), {})
        if not hasattr(tf.train, 'CheckpointSaverListener'):
            tf.train.CheckpointSaverListener = type('CheckpointSaverListener', (), {})
        if not hasattr(tf.train, 'NanLossDuringTrainingError'):
            tf.train.NanLossDuringTrainingError = Exception
        if not hasattr(tf.train, 'SessionRunArgs'):
            tf.train.SessionRunArgs = type('SessionRunArgs', (), {})

        from nasbench import api
        nasbench = api.NASBench(nasbench_path)
        logger.info("Loaded NAS-Bench-101 API")
    except Exception as e:
        logger.warning(f"Could not load NAS-Bench-101 API: {e}")

    results = {
        'benchmark': 'NAS-Bench-101',
        'seeds': seeds,
        'query_budgets': query_budgets,
        'random_search': {},
        'regularized_evolution': {},
    }

    max_budget = max(query_budgets)

    # Run experiments for each seed
    for seed in seeds:
        logger.info(f"\n--- Seed {seed} ---")

        # Random Search
        logger.info("Running Random Search...")
        rs = RandomSearch101(predictor, nasbench, seed)
        rs_history = rs.search(max_budget)
        results['random_search'][str(seed)] = {
            'history': rs_history,
            'final_best': max(rs_history['true_accuracy']),
        }

        # Regularized Evolution
        logger.info("Running Regularized Evolution...")
        re = RegularizedEvolution101(predictor, nasbench, seed)
        re_history = re.search(max_budget)
        results['regularized_evolution'][str(seed)] = {
            'history': re_history,
            'final_best': max(re_history['true_accuracy']),
        }

    # Aggregate results at each budget
    for method in ['random_search', 'regularized_evolution']:
        results[f'{method}_summary'] = {}
        for budget in query_budgets:
            accuracies = []
            for seed in seeds:
                seed_history = results[method][str(seed)]['history']
                # Get best accuracy up to this budget
                best_at_budget = max(seed_history['true_accuracy'][:budget])
                accuracies.append(best_at_budget)

            results[f'{method}_summary'][str(budget)] = {
                'mean': float(np.mean(accuracies)),
                'std': float(np.std(accuracies)),
                'values': accuracies,
            }

    # Save results
    results_path = output_dir / 'nasbench101_search_results.json'

    # Convert numpy arrays for JSON serialization
    def convert_for_json(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(v) for v in obj]
        return obj

    with open(results_path, 'w') as f:
        json.dump(convert_for_json(results), f, indent=2)

    logger.info(f"Saved results to {results_path}")

    return results


def run_experiments_201(
    nats_path: str,
    output_dir: Path,
    seeds: List[int],
    query_budgets: List[int],
    datasets: List[str] = ['cifar10', 'cifar100', 'ImageNet16-120'],
):
    """Run all NAS-Bench-201 search experiments."""
    logger.info("="*60)
    logger.info("NAS-Bench-201 Search Experiments")
    logger.info("="*60)

    # Load NATS-Bench API
    nats_api = None
    try:
        from nats_bench import create
        import os

        # Resolve to absolute path
        nats_path = os.path.abspath(nats_path)
        logger.info(f"Loading NATS-Bench from: {nats_path}")

        # Determine fast_mode based on whether path is a directory
        # fast_mode=True requires an extracted directory with individual files
        # fast_mode=False loads from a single (possibly compressed) file
        is_directory = os.path.isdir(nats_path)

        if is_directory:
            logger.info("Using fast_mode=True (extracted directory)")
            nats_api = create(nats_path, 'tss', fast_mode=True, verbose=True)
        else:
            logger.info("Using fast_mode=False (compressed/single file)")
            nats_api = create(nats_path, 'tss', fast_mode=False, verbose=True)

        logger.info(f"Loaded NATS-Bench API with {len(nats_api)} architectures")

        # Verify API works with a test query
        test_arch = '|nor_conv_3x3~0|+|nor_conv_3x3~0|nor_conv_3x3~1|+|skip_connect~0|nor_conv_3x3~1|nor_conv_3x3~2|'
        test_idx = nats_api.query_index_by_arch(test_arch)
        test_info = nats_api.get_more_info(test_idx, 'cifar10', hp='200', is_random=False)
        logger.info(f"API verification successful - test accuracy: {test_info.get('test-accuracy', 'N/A'):.2f}%")

    except Exception as e:
        logger.error(f"Could not load NATS-Bench API: {e}")
        import traceback
        traceback.print_exc()
        return None

    all_results = {}
    max_budget = max(query_budgets)

    for dataset in datasets:
        logger.info(f"\n{'='*40}")
        logger.info(f"Dataset: {dataset}")
        logger.info(f"{'='*40}")

        results = {
            'benchmark': 'NAS-Bench-201',
            'dataset': dataset,
            'seeds': seeds,
            'query_budgets': query_budgets,
            'random_search': {},
            'regularized_evolution': {},
        }

        for seed in seeds:
            logger.info(f"\n--- Seed {seed} ---")

            # Random Search (no predictor needed for ground truth search)
            logger.info("Running Random Search...")
            rs = RandomSearch201(None, nats_api, dataset, seed)
            rs_history = rs.search(max_budget)
            results['random_search'][str(seed)] = {
                'history': {k: v for k, v in rs_history.items() if k != 'arch_indices'},
                'final_best': max(rs_history['true_accuracy']),
            }

            # Regularized Evolution
            logger.info("Running Regularized Evolution...")
            re = RegularizedEvolution201(None, nats_api, dataset, seed)
            re_history = re.search(max_budget)
            results['regularized_evolution'][str(seed)] = {
                'history': {k: v for k, v in re_history.items() if k != 'arch_indices'},
                'final_best': max(re_history['true_accuracy']),
            }

        # Aggregate
        for method in ['random_search', 'regularized_evolution']:
            results[f'{method}_summary'] = {}
            for budget in query_budgets:
                accuracies = []
                for seed in seeds:
                    seed_history = results[method][str(seed)]['history']
                    best_at_budget = max(seed_history['true_accuracy'][:budget])
                    accuracies.append(best_at_budget)

                results[f'{method}_summary'][str(budget)] = {
                    'mean': float(np.mean(accuracies)),
                    'std': float(np.std(accuracies)),
                    'values': accuracies,
                }

        all_results[dataset] = results

    # Save results
    results_path = output_dir / 'nasbench201_search_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"Saved results to {results_path}")

    return all_results


def generate_plots(results_101: Dict, results_201: Dict, output_dir: Path):
    """Generate publication-quality plots."""
    plots_dir = output_dir / 'plots'
    plots_dir.mkdir(exist_ok=True)

    sns.set_style('whitegrid')
    plt.rcParams.update({'font.size': 12})

    # NAS-Bench-101 convergence plot
    if results_101:
        fig, ax = plt.subplots(figsize=(10, 6))

        budgets = results_101['query_budgets']

        for method, label, color in [
            ('random_search_summary', 'Random Search', 'blue'),
            ('regularized_evolution_summary', 'Regularized Evolution', 'red'),
        ]:
            if method in results_101:
                means = [results_101[method][str(b)]['mean'] for b in budgets]
                stds = [results_101[method][str(b)]['std'] for b in budgets]

                ax.plot(budgets, means, '-o', label=label, color=color)
                ax.fill_between(budgets,
                              [m - s for m, s in zip(means, stds)],
                              [m + s for m, s in zip(means, stds)],
                              alpha=0.2, color=color)

        ax.set_xlabel('Number of Queries')
        ax.set_ylabel('Best Validation Accuracy')
        ax.set_title('NAS-Bench-101 Search Comparison')
        ax.legend()
        ax.set_xscale('log')

        plt.tight_layout()
        plt.savefig(plots_dir / 'nasbench101_search_comparison.png', dpi=150)
        plt.close()

    # NAS-Bench-201 plots (one per dataset)
    if results_201:
        for dataset, data in results_201.items():
            fig, ax = plt.subplots(figsize=(10, 6))

            budgets = data['query_budgets']

            for method, label, color in [
                ('random_search_summary', 'Random Search', 'blue'),
                ('regularized_evolution_summary', 'Regularized Evolution', 'red'),
            ]:
                if method in data:
                    means = [data[method][str(b)]['mean'] for b in budgets]
                    stds = [data[method][str(b)]['std'] for b in budgets]

                    ax.plot(budgets, means, '-o', label=label, color=color)
                    ax.fill_between(budgets,
                                  [m - s for m, s in zip(means, stds)],
                                  [m + s for m, s in zip(means, stds)],
                                  alpha=0.2, color=color)

            ax.set_xlabel('Number of Queries')
            ax.set_ylabel('Best Test Accuracy')
            ax.set_title(f'NAS-Bench-201 Search Comparison ({dataset})')
            ax.legend()
            ax.set_xscale('log')

            plt.tight_layout()
            plt.savefig(plots_dir / f'nasbench201_search_{dataset}.png', dpi=150)
            plt.close()

    logger.info(f"Saved plots to {plots_dir}")


def print_summary_table(results_101: Dict, results_201: Dict):
    """Print summary tables for publication."""
    print("\n" + "="*80)
    print("SEARCH EXPERIMENT RESULTS SUMMARY")
    print("="*80)

    if results_101:
        print("\nNAS-Bench-101:")
        print("-"*60)
        print(f"{'Method':<30} | {'Best Accuracy (1000 queries)':<25}")
        print("-"*60)

        for method, name in [
            ('random_search_summary', 'Random Search'),
            ('regularized_evolution_summary', 'Regularized Evolution'),
        ]:
            if method in results_101 and '1000' in results_101[method]:
                stats = results_101[method]['1000']
                print(f"{name:<30} | {stats['mean']:.4f} ± {stats['std']:.4f}")

    if results_201:
        print("\n\nNAS-Bench-201:")
        for dataset, data in results_201.items():
            print(f"\n{dataset}:")
            print("-"*60)
            print(f"{'Method':<30} | {'Best Accuracy (1000 queries)':<25}")
            print("-"*60)

            for method, name in [
                ('random_search_summary', 'Random Search'),
                ('regularized_evolution_summary', 'Regularized Evolution'),
            ]:
                if method in data and '1000' in data[method]:
                    stats = data[method]['1000']
                    print(f"{name:<30} | {stats['mean']:.4f} ± {stats['std']:.4f}")

    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(
        description='Run comprehensive search experiments for GNN-NAS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        '--benchmark', type=str, default='both',
        choices=['nasbench101', 'nasbench201', 'both'],
        help='Which benchmark to run experiments on'
    )
    parser.add_argument(
        '--nasbench101_path', type=str, default='data/raw/nasbench_only108.tfrecord',
        help='Path to NAS-Bench-101 data'
    )
    parser.add_argument(
        '--nasbench201_path', type=str, default='data/raw/NATS-tss-v1_0-3ffb9-simple',
        help='Path to NAS-Bench-201 data'
    )
    parser.add_argument(
        '--checkpoint_101', type=str, default=None,
        help='Path to trained GNN predictor for NAS-Bench-101'
    )
    parser.add_argument(
        '--output_dir', type=str, default='experiments/search_experiments',
        help='Output directory'
    )
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 1024],
        help='Random seeds'
    )
    parser.add_argument(
        '--query_budgets', type=int, nargs='+', default=[100, 500, 1000, 5000],
        help='Query budgets to evaluate'
    )
    parser.add_argument(
        '--device', type=str, default='cpu',
        help='Device'
    )

    args = parser.parse_args()

    # Setup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(output_dir / 'search_experiments.log'),
            logging.StreamHandler(),
        ]
    )

    logger.info("="*60)
    logger.info("GNN-NAS Search Experiments")
    logger.info("="*60)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Seeds: {args.seeds}")
    logger.info(f"Query budgets: {args.query_budgets}")

    results_101 = None
    results_201 = None

    # Run NAS-Bench-101 experiments
    if args.benchmark in ['nasbench101', 'both']:
        predictor = None
        if args.checkpoint_101:
            predictor = load_predictor(args.checkpoint_101, args.device)

        results_101 = run_experiments_101(
            predictor=predictor,
            nasbench_path=args.nasbench101_path,
            output_dir=output_dir,
            seeds=args.seeds,
            query_budgets=args.query_budgets,
        )

    # Run NAS-Bench-201 experiments
    if args.benchmark in ['nasbench201', 'both']:
        results_201 = run_experiments_201(
            nats_path=args.nasbench201_path,
            output_dir=output_dir,
            seeds=args.seeds,
            query_budgets=args.query_budgets,
        )

    # Generate plots
    generate_plots(results_101, results_201, output_dir)

    # Print summary
    print_summary_table(results_101, results_201)

    logger.info("\nSearch experiments completed!")
    logger.info(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
