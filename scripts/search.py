#!/usr/bin/env python3
"""
Architecture search script using trained GNN predictor.

Example usage:
    python scripts/search.py --checkpoint experiments/checkpoints/gnn_nas_experiment/best_model.pt
    python scripts/search.py --checkpoint path/to/model.pt --search_method evolutionary --num_generations 100
    python scripts/search.py --checkpoint path/to/model.pt --search_method random --num_samples 1000
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from gnn_nas.models import GINPredictor, GATPredictor, GCNPredictor
from gnn_nas.search import EvolutionarySearch, RandomSearch, ArchitecturePredictor
from gnn_nas.utils import setup_logging
from gnn_nas.evaluation import plot_search_history


logger = logging.getLogger(__name__)


def load_trained_model(checkpoint_path: str, device: str) -> torch.nn.Module:
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_config = checkpoint['model_config']
    model_type = model_config['model_type']

    # Create model
    if model_type == 'GINPredictor':
        model = GINPredictor(**{k: v for k, v in model_config.items() if k != 'model_type' and k != 'num_parameters'})
    elif model_type == 'GATPredictor':
        model = GATPredictor(**{k: v for k, v in model_config.items() if k != 'model_type' and k != 'num_parameters'})
    elif model_type == 'GCNPredictor':
        model = GCNPredictor(**{k: v for k, v in model_config.items() if k != 'model_type' and k != 'num_parameters'})
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    logger.info(f"Loaded {model_type} from {checkpoint_path}")
    logger.info(f"Model has {model.count_parameters():,} parameters")

    return model


def main():
    parser = argparse.ArgumentParser(description='Architecture search using GNN predictor')

    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--search_method', type=str, default='evolutionary',
                       choices=['evolutionary', 'random'],
                       help='Search method to use')
    parser.add_argument('--nasbench_path', type=str, default='data/raw/nasbench_only108.tfrecord',
                       help='Path to NAS-Bench-101 data for validation')

    # Evolutionary search parameters
    parser.add_argument('--population_size', type=int, default=100,
                       help='Population size for evolutionary search')
    parser.add_argument('--num_generations', type=int, default=50,
                       help='Number of generations for evolutionary search')
    parser.add_argument('--mutation_rate', type=float, default=0.3,
                       help='Mutation rate')
    parser.add_argument('--crossover_rate', type=float, default=0.7,
                       help='Crossover rate')

    # Random search parameters
    parser.add_argument('--num_samples', type=int, default=1000,
                       help='Number of samples for random search')

    # General parameters
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cuda, cpu)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--output_dir', type=str, default='experiments/results/search',
                       help='Output directory for results')

    args = parser.parse_args()

    # Setup logging
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(
        log_file=output_dir / 'search.log',
        level=logging.INFO
    )

    logger.info("="*80)
    logger.info("GNN-NAS Architecture Search")
    logger.info("="*80)
    logger.info(f"Search method: {args.search_method}")
    logger.info(f"Checkpoint: {args.checkpoint}")

    # Setup device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    logger.info(f"Using device: {device}")

    # Load model
    logger.info("Loading trained model...")
    model = load_trained_model(args.checkpoint, device)

    # Create predictor
    predictor = ArchitecturePredictor(model, device=device)

    # Run search
    logger.info(f"Starting {args.search_method} search...")

    if args.search_method == 'evolutionary':
        searcher = EvolutionarySearch(
            predictor=predictor,
            nasbench_path=args.nasbench_path if os.path.exists(args.nasbench_path) else None,
            population_size=args.population_size,
            num_generations=args.num_generations,
            mutation_rate=args.mutation_rate,
            crossover_rate=args.crossover_rate,
            seed=args.seed,
        )
    else:  # random
        searcher = RandomSearch(
            predictor=predictor,
            nasbench_path=args.nasbench_path if os.path.exists(args.nasbench_path) else None,
            num_samples=args.num_samples,
            seed=args.seed,
        )

    best_adj, best_ops, best_fitness, history = searcher.search()

    # Save results
    logger.info("Saving results...")

    def convert_to_json_serializable(obj):
        """Convert numpy types to JSON-serializable Python types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_json_serializable(v) for v in obj]
        return obj

    results = {
        'search_method': args.search_method,
        'best_fitness': float(best_fitness),
        'best_adjacency': best_adj.tolist(),
        'best_operations': best_ops,
        'num_evaluations': predictor.get_num_predictions(),
        'history': convert_to_json_serializable({
            k: v for k, v in history.items()
            if k != 'best_architecture'  # Skip architecture objects
        })
    }

    results_path = output_dir / f'{args.search_method}_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Saved results to {results_path}")

    # Visualize search history
    logger.info("Creating visualizations...")
    plot_save_path = output_dir / f'{args.search_method}_history.png'
    plot_search_history(history, save_path=str(plot_save_path))

    # Print summary
    logger.info("="*80)
    logger.info("Search Summary")
    logger.info("="*80)
    logger.info(f"Best predicted fitness: {best_fitness:.4f}")
    logger.info(f"Total evaluations: {predictor.get_num_predictions()}")
    logger.info(f"Best architecture:")
    logger.info(f"  Nodes: {len(best_ops)}")
    logger.info(f"  Edges: {best_adj.sum()}")
    logger.info(f"  Operations: {best_ops}")

    if 'true_best_accuracy' in history:
        logger.info(f"Ground truth accuracy: {history['true_best_accuracy']:.4f}")

    logger.info("="*80)
    logger.info("Search completed successfully!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
