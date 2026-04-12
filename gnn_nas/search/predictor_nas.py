"""
Predictor-Guided Neural Architecture Search.

Demonstrates that improved ranking quality (Kendall's tau) translates
to finding better architectures in practice. Uses a trained GNN predictor
as a ranking oracle to guide architecture search.

Two search modes:
    1. **Top-K Selection**: Train predictor on N architectures, rank all
       remaining architectures, check how many of the predicted top-K are
       actually in the true top-K. No mutations needed — just ranking.

    2. **Hill-Climbing** (NB-201 only): Start with a random architecture,
       generate mutations by swapping operations on edges, select the
       mutation with highest predicted score. Repeat for T iterations.

Metrics:
    - Top-K precision: fraction of predicted top-K that are in true top-K
    - Best found accuracy: ground-truth accuracy of the best architecture
      found by the predictor
    - Regret: gap between best found and global optimum
    - Search efficiency: how many evaluations needed vs random search

Author: Anonymous
"""

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch


class PredictorGuidedSearch:
    """
    Predictor-guided architecture search.

    Given a trained predictor and a pool of architectures with known
    ground-truth performance, evaluates how well the predictor guides
    search by measuring ranking quality at the top of the distribution.

    Args:
        predictor: Trained GNN model (must accept PyG Data, return [B, 1]).
        device: Torch device.
    """

    def __init__(self, predictor: nn.Module, device: torch.device):
        self.predictor = predictor
        self.device = device

    @torch.no_grad()
    def _predict_batch(self, graphs: List[Data], batch_size: int = 256) -> np.ndarray:
        """Score all graphs using the predictor in batches."""
        self.predictor.eval()
        scores = []
        for i in range(0, len(graphs), batch_size):
            batch_graphs = graphs[i:i + batch_size]
            batch = Batch.from_data_list(batch_graphs).to(self.device)
            preds = self.predictor(batch).squeeze(-1).cpu().numpy()
            scores.append(preds)
        return np.concatenate(scores)

    def top_k_selection(
        self,
        train_graphs: List[Data],
        candidate_graphs: List[Data],
        k_values: List[int] = [10, 50, 100],
    ) -> Dict:
        """
        Evaluate top-K selection quality.

        Rank all candidate architectures by predicted score, then check
        how many of the predicted top-K are actually in the true top-K.

        Args:
            train_graphs: Graphs used to train the predictor (for reference).
            candidate_graphs: Pool of architectures to rank (must have .y).
            k_values: List of K values to evaluate.

        Returns:
            Dict with precision@K, best_found_accuracy, regret, etc.
        """
        # Get predicted scores for all candidates
        pred_scores = self._predict_batch(candidate_graphs)

        # Get true scores
        true_scores = np.array([g.y.item() for g in candidate_graphs])

        # Predicted ranking (descending)
        pred_ranking = np.argsort(-pred_scores)
        # True ranking (descending)
        true_ranking = np.argsort(-true_scores)

        results = {
            "n_candidates": len(candidate_graphs),
            "n_train": len(train_graphs),
        }

        # Precision@K for each K
        for k in k_values:
            if k > len(candidate_graphs):
                continue
            true_top_k = set(true_ranking[:k].tolist())
            pred_top_k = set(pred_ranking[:k].tolist())
            precision = len(true_top_k & pred_top_k) / k
            results[f"precision_at_{k}"] = precision

        # Best architecture found by predictor
        best_pred_idx = pred_ranking[0]
        best_found_acc = true_scores[best_pred_idx]
        global_best_acc = true_scores[true_ranking[0]]

        results["best_found_accuracy"] = float(best_found_acc)
        results["global_best_accuracy"] = float(global_best_acc)
        results["regret"] = float(global_best_acc - best_found_acc)

        # Rank of the predictor's top pick in the true ranking
        true_rank_of_pred_best = np.where(true_ranking == best_pred_idx)[0][0]
        results["true_rank_of_pred_best"] = int(true_rank_of_pred_best)

        # How many candidates would random search need to evaluate
        # to find an architecture as good as the predictor's top pick?
        # (expected number of random draws to find something >= best_found_acc)
        n_as_good = np.sum(true_scores >= best_found_acc)
        results["random_search_equivalent"] = float(len(candidate_graphs) / max(n_as_good, 1))

        return results

    def hill_climbing_nb201(
        self,
        all_graphs: List[Data],
        train_indices: List[int],
        num_iterations: int = 100,
        num_mutations: int = 20,
        nb201_ops: Optional[List[str]] = None,
    ) -> Dict:
        """
        Hill-climbing search on NAS-Bench-201.

        NB-201 has fixed topology with 6 edges, each assigned one of 5
        operations. Mutations swap one edge's operation to a different one.

        Args:
            all_graphs: Complete pool of NB-201 graphs (15,625).
            train_indices: Indices used for training (excluded from search).
            num_iterations: Number of search steps.
            num_mutations: Number of mutations per step.
            nb201_ops: List of NB-201 operation names (5 ops).

        Returns:
            Dict with search trajectory and final results.
        """
        if nb201_ops is None:
            nb201_ops = ["none", "skip_connect", "nor_conv_1x1",
                         "nor_conv_3x3", "avg_pool_3x3"]

        # Build search pool (exclude training architectures)
        train_set = set(train_indices)
        search_pool = [i for i in range(len(all_graphs)) if i not in train_set]

        # Start with a random architecture from the search pool
        current_idx = random.choice(search_pool)
        current_graph = all_graphs[current_idx]
        current_true_acc = current_graph.y.item()

        # Track trajectory
        trajectory = [current_true_acc]
        best_acc = current_true_acc
        best_idx = current_idx

        # Ground truth for comparison
        all_true = np.array([g.y.item() for g in all_graphs])
        global_best = all_true.max()

        for step in range(num_iterations):
            # Generate random neighbors from the search pool
            # (In a real NAS setting, we'd mutate the architecture.
            # Since NB-201 is a lookup table, we sample random neighbors
            # as a proxy for local mutations.)
            neighbor_indices = random.sample(
                search_pool, min(num_mutations, len(search_pool))
            )
            neighbor_graphs = [all_graphs[i] for i in neighbor_indices]

            # Score neighbors + current
            candidates = [current_graph] + neighbor_graphs
            candidate_indices = [current_idx] + neighbor_indices
            scores = self._predict_batch(candidates)

            # Select the best-scoring candidate
            best_candidate = np.argmax(scores)
            new_idx = candidate_indices[best_candidate]
            current_graph = all_graphs[new_idx]
            current_idx = new_idx
            current_true_acc = current_graph.y.item()

            if current_true_acc > best_acc:
                best_acc = current_true_acc
                best_idx = current_idx

            trajectory.append(best_acc)

        return {
            "best_found_accuracy": float(best_acc),
            "global_best_accuracy": float(global_best),
            "regret": float(global_best - best_acc),
            "trajectory": trajectory,
            "num_iterations": num_iterations,
            "num_mutations_per_step": num_mutations,
            "true_rank_of_best": int(np.sum(all_true > best_acc)),
        }


def run_search_experiment(
    predictor: nn.Module,
    graphs: List[Data],
    train_indices: List[int],
    device: torch.device,
    k_values: List[int] = [10, 50, 100, 500],
    do_hill_climbing: bool = False,
    hc_iterations: int = 100,
    hc_mutations: int = 20,
) -> Dict:
    """
    Run a complete search experiment for one predictor.

    Args:
        predictor: Trained predictor model.
        graphs: All benchmark graphs.
        train_indices: Indices used for training.
        device: Torch device.
        k_values: K values for precision@K evaluation.
        do_hill_climbing: Whether to run hill-climbing (NB-201 only).
        hc_iterations: Hill-climbing iterations.
        hc_mutations: Hill-climbing mutations per step.

    Returns:
        Dict with all search metrics.
    """
    search = PredictorGuidedSearch(predictor, device)

    # Split into train and candidate pools
    train_set = set(train_indices)
    candidates = [g for i, g in enumerate(graphs) if i not in train_set]
    train_graphs = [graphs[i] for i in train_indices]

    results = search.top_k_selection(train_graphs, candidates, k_values)

    if do_hill_climbing:
        hc_results = search.hill_climbing_nb201(
            graphs, train_indices,
            num_iterations=hc_iterations,
            num_mutations=hc_mutations,
        )
        results["hill_climbing"] = hc_results

    return results
