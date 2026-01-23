#!/usr/bin/env python3
"""
Multi-Seed Training Script for GNN-NAS.

This script trains the same model configuration across multiple random seeds
to establish statistical significance of results. This is essential for:
- Reproducibility: Results should be consistent across runs
- Statistical rigor: Report mean ± std instead of single-run results
- Publication readiness: Reviewers expect multiple seed experiments

Usage:
    # Train GIN model with 5 seeds
    python scripts/train_multi_seed.py --model gin --seeds 5

    # Train with specific seeds
    python scripts/train_multi_seed.py --model gin --seed_list 42,123,456,789,1000

    # Compare multiple models
    python scripts/train_multi_seed.py --model gin,gat,gcn --seeds 3

Output:
    - Individual checkpoints for each seed
    - Aggregated results with confidence intervals
    - Publication-ready summary table

Author: Jose Santiago Echevarria
Date: January 2025
"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import numpy as np
from scipy import stats
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gnn_nas.data import create_data_loaders
from gnn_nas.models.registry import ModelRegistry, create_model
from gnn_nas.training import Trainer
from gnn_nas.training.metrics import compute_metrics
from gnn_nas.constants import (
    NASBench101,
    TrainingDefaults,
    MetricNames,
)


logger = logging.getLogger(__name__)


def setup_logging(output_dir: Path, verbose: bool = False) -> None:
    """Configure logging for the experiment."""
    log_level = logging.DEBUG if verbose else logging.INFO

    # Create log file
    log_file = output_dir / 'multi_seed_training.log'

    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


def compute_confidence_interval(
    values: List[float],
    confidence: float = 0.95
) -> Tuple[float, float, float]:
    """
    Compute mean and confidence interval for a list of values.

    Args:
        values: List of metric values from different seeds
        confidence: Confidence level (default 0.95 for 95% CI)

    Returns:
        Tuple of (mean, ci_lower, ci_upper)
    """
    n = len(values)
    mean = np.mean(values)
    std = np.std(values, ddof=1)  # Sample std

    if n < 2:
        return mean, mean, mean

    # Use t-distribution for small samples
    t_critical = stats.t.ppf((1 + confidence) / 2, df=n-1)
    margin = t_critical * std / np.sqrt(n)

    return mean, mean - margin, mean + margin


def train_single_seed(
    model_name: str,
    seed: int,
    data_path: str,
    output_dir: Path,
    config: Dict[str, Any],
    device: str,
) -> Dict[str, float]:
    """
    Train a model with a single seed.

    Args:
        model_name: Name of the model (gin, gat, gcn)
        seed: Random seed for this run
        data_path: Path to NAS-Bench-101 data
        output_dir: Directory for outputs
        config: Training configuration
        device: Device to use

    Returns:
        Dictionary of test metrics
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Training {model_name.upper()} with seed {seed}")
    logger.info(f"{'='*60}")

    # Set seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Create data loaders with this seed
    train_loader, val_loader, test_loader, metadata = create_data_loaders(
        data_path=data_path,
        batch_size=config.get('batch_size', TrainingDefaults.batch_size),
        num_workers=config.get('num_workers', 0),
        seed=seed,
    )

    logger.info(f"Data splits: train={len(train_loader.dataset)}, "
               f"val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    # Create model
    input_dim = train_loader.dataset[0].x.shape[1]
    model = create_model(
        model_name,
        input_dim=input_dim,
        hidden_dim=config.get('hidden_dim', 128),
        num_layers=config.get('num_layers', 5),
        dropout=config.get('dropout', 0.1),
        pooling=config.get('pooling', 'mean'),
    )

    logger.info(f"Model: {model}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        lr=config.get('learning_rate', TrainingDefaults.learning_rate),
        weight_decay=config.get('weight_decay', TrainingDefaults.weight_decay),
        early_stopping_patience=config.get('patience', TrainingDefaults.early_stopping_patience),
    )

    # Train
    epochs = config.get('epochs', TrainingDefaults.epochs)
    history = trainer.train(num_epochs=epochs)

    # Evaluate on test set
    test_metrics = trainer.evaluate(test_loader, prefix='test')

    # Save checkpoint for this seed
    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = seed_dir / f"{model_name}_seed{seed}.pt"
    trainer.save_checkpoint(str(checkpoint_path))

    # Save training history
    history_path = seed_dir / "training_history.json"
    with open(history_path, 'w') as f:
        # Convert numpy arrays to lists for JSON
        history_serializable = {}
        for key, value in history.items():
            if isinstance(value, np.ndarray):
                history_serializable[key] = value.tolist()
            elif isinstance(value, list):
                history_serializable[key] = [
                    float(v) if isinstance(v, (np.floating, float)) else v
                    for v in value
                ]
            else:
                history_serializable[key] = value
        json.dump(history_serializable, f, indent=2)

    logger.info(f"Seed {seed} results: Spearman={test_metrics['test_spearman']:.4f}, "
               f"Kendall={test_metrics['test_kendall_tau']:.4f}")

    return test_metrics


def aggregate_results(
    all_results: Dict[str, List[Dict[str, float]]],
    output_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """
    Aggregate results across all seeds and models.

    Args:
        all_results: Dictionary mapping model_name -> list of seed results
        output_dir: Output directory

    Returns:
        Aggregated statistics for each model
    """
    aggregated = {}

    for model_name, seed_results in all_results.items():
        # Extract metrics from each seed
        metrics_by_seed = {}
        for result in seed_results:
            for key, value in result.items():
                if key.startswith('test_'):
                    metric_name = key.replace('test_', '')
                    if metric_name not in metrics_by_seed:
                        metrics_by_seed[metric_name] = []
                    metrics_by_seed[metric_name].append(value)

        # Compute statistics for each metric
        model_stats = {
            'num_seeds': len(seed_results),
            'metrics': {},
        }

        for metric_name, values in metrics_by_seed.items():
            mean, ci_lower, ci_upper = compute_confidence_interval(values)
            model_stats['metrics'][metric_name] = {
                'mean': float(mean),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'ci_95_lower': float(ci_lower),
                'ci_95_upper': float(ci_upper),
                'values': [float(v) for v in values],
            }

        aggregated[model_name] = model_stats

    return aggregated


def print_summary_table(
    aggregated: Dict[str, Dict[str, Any]],
    primary_metrics: List[str] = None,
) -> str:
    """
    Print publication-ready summary table.

    Args:
        aggregated: Aggregated results
        primary_metrics: Metrics to include in summary

    Returns:
        Formatted table string
    """
    if primary_metrics is None:
        primary_metrics = ['spearman', 'kendall_tau', 'pearson', 'mse']

    lines = []
    lines.append("\n" + "="*80)
    lines.append("MULTI-SEED TRAINING RESULTS SUMMARY")
    lines.append("="*80 + "\n")

    # Header
    header = f"{'Model':<12} | {'Seeds':<6}"
    for metric in primary_metrics:
        header += f" | {metric.capitalize():<20}"
    lines.append(header)
    lines.append("-" * len(header))

    # Data rows
    for model_name, stats in aggregated.items():
        row = f"{model_name.upper():<12} | {stats['num_seeds']:<6}"
        for metric in primary_metrics:
            if metric in stats['metrics']:
                m = stats['metrics'][metric]
                # Format as mean ± std
                row += f" | {m['mean']:.4f} ± {m['std']:.4f}   "
            else:
                row += f" | {'N/A':<20}"
        lines.append(row)

    lines.append("\n" + "="*80)

    # Detailed statistics
    lines.append("\nDetailed Statistics (95% Confidence Intervals):")
    lines.append("-" * 50)

    for model_name, stats in aggregated.items():
        lines.append(f"\n{model_name.upper()} ({stats['num_seeds']} seeds):")
        for metric_name, m in stats['metrics'].items():
            lines.append(
                f"  {metric_name}: {m['mean']:.4f} "
                f"[{m['ci_95_lower']:.4f}, {m['ci_95_upper']:.4f}] "
                f"(range: {m['min']:.4f} - {m['max']:.4f})"
            )

    lines.append("\n" + "="*80)

    table_str = "\n".join(lines)
    print(table_str)
    return table_str


def run_statistical_tests(
    aggregated: Dict[str, Dict[str, Any]],
    metric: str = 'spearman',
) -> Dict[str, Any]:
    """
    Run statistical tests comparing models.

    Args:
        aggregated: Aggregated results
        metric: Metric to use for comparison

    Returns:
        Statistical test results
    """
    model_names = list(aggregated.keys())
    test_results = {}

    if len(model_names) < 2:
        return test_results

    # Pairwise t-tests
    test_results['pairwise_ttest'] = {}
    for i, model1 in enumerate(model_names):
        for model2 in model_names[i+1:]:
            if metric not in aggregated[model1]['metrics']:
                continue
            if metric not in aggregated[model2]['metrics']:
                continue

            values1 = aggregated[model1]['metrics'][metric]['values']
            values2 = aggregated[model2]['metrics'][metric]['values']

            # Paired t-test (if same number of seeds)
            if len(values1) == len(values2):
                t_stat, p_value = stats.ttest_rel(values1, values2)
                test_name = 'paired_ttest'
            else:
                t_stat, p_value = stats.ttest_ind(values1, values2)
                test_name = 'independent_ttest'

            test_results['pairwise_ttest'][f"{model1}_vs_{model2}"] = {
                'test': test_name,
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'significant_0.05': p_value < 0.05,
                'significant_0.01': p_value < 0.01,
            }

    return test_results


def main():
    parser = argparse.ArgumentParser(
        description='Multi-seed training for GNN-NAS models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train GIN with 5 random seeds
    python scripts/train_multi_seed.py --model gin --seeds 5

    # Train multiple models with specific seeds
    python scripts/train_multi_seed.py --model gin,gat --seed_list 42,123,456

    # Quick test with fewer epochs
    python scripts/train_multi_seed.py --model gin --seeds 3 --epochs 10
        """
    )

    parser.add_argument(
        '--model', type=str, default='gin',
        help='Model(s) to train (comma-separated for multiple)'
    )
    parser.add_argument(
        '--seeds', type=int, default=5,
        help='Number of random seeds to use'
    )
    parser.add_argument(
        '--seed_list', type=str, default=None,
        help='Specific seeds to use (comma-separated, overrides --seeds)'
    )
    parser.add_argument(
        '--data_path', type=str,
        default=NASBench101.DEFAULT_DATA_PATH,
        help='Path to NAS-Bench-101 data'
    )
    parser.add_argument(
        '--output_dir', type=str,
        default='experiments/nasbench101/multi_seed',
        help='Output directory'
    )

    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=15)

    parser.add_argument(
        '--device', type=str, default='auto',
        help='Device (auto, cuda, cpu)'
    )
    parser.add_argument('--verbose', action='store_true')

    args = parser.parse_args()

    # Setup output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(output_dir, args.verbose)

    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    logger.info(f"Device: {device}")
    logger.info(f"Output directory: {output_dir}")

    # Parse models
    models = [m.strip() for m in args.model.split(',')]

    # Parse seeds
    if args.seed_list:
        seeds = [int(s.strip()) for s in args.seed_list.split(',')]
    else:
        # Generate random seeds
        np.random.seed(42)  # For reproducibility of seed selection
        seeds = np.random.randint(0, 10000, size=args.seeds).tolist()

    logger.info(f"Models: {models}")
    logger.info(f"Seeds: {seeds}")

    # Training config
    config = {
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'hidden_dim': args.hidden_dim,
        'num_layers': args.num_layers,
        'dropout': args.dropout,
        'patience': args.patience,
    }

    # Save experiment config
    exp_config = {
        'models': models,
        'seeds': seeds,
        'config': config,
        'data_path': args.data_path,
        'device': device,
        'timestamp': timestamp,
    }
    with open(output_dir / 'experiment_config.json', 'w') as f:
        json.dump(exp_config, f, indent=2)

    # Train each model with each seed
    all_results = {model: [] for model in models}

    for model_name in models:
        logger.info(f"\n\n{'#'*60}")
        logger.info(f"TRAINING MODEL: {model_name.upper()}")
        logger.info(f"{'#'*60}\n")

        model_dir = output_dir / model_name
        model_dir.mkdir(exist_ok=True)

        for seed in seeds:
            try:
                metrics = train_single_seed(
                    model_name=model_name,
                    seed=seed,
                    data_path=args.data_path,
                    output_dir=model_dir,
                    config=config,
                    device=device,
                )
                all_results[model_name].append(metrics)

            except Exception as e:
                logger.error(f"Training failed for {model_name} seed {seed}: {e}")
                import traceback
                traceback.print_exc()

    # Aggregate results
    aggregated = aggregate_results(all_results, output_dir)

    # Save aggregated results
    with open(output_dir / 'aggregated_results.json', 'w') as f:
        json.dump(aggregated, f, indent=2)

    # Print and save summary table
    table_str = print_summary_table(aggregated)
    with open(output_dir / 'summary_table.txt', 'w') as f:
        f.write(table_str)

    # Run statistical tests
    stat_tests = run_statistical_tests(aggregated)
    if stat_tests:
        with open(output_dir / 'statistical_tests.json', 'w') as f:
            json.dump(stat_tests, f, indent=2)

        logger.info("\nStatistical Tests:")
        for test_name, result in stat_tests.get('pairwise_ttest', {}).items():
            sig = "**" if result['significant_0.01'] else ("*" if result['significant_0.05'] else "")
            logger.info(f"  {test_name}: p={result['p_value']:.4f} {sig}")

    logger.info(f"\nResults saved to: {output_dir}")
    logger.info("Multi-seed training complete!")


if __name__ == '__main__':
    main()
