#!/usr/bin/env python3
"""
Cross-benchmark validation script for GNN-NAS.

This script validates your trained model on multiple NAS benchmarks
to test generalization and measure transfer learning capabilities.

Usage:
    # First, install additional benchmarks:
    pip install nats_bench nasbench301

    # Then run validation:
    python scripts/validate_cross_benchmark.py \
        --checkpoint experiments/results/gnn_nas_v2_weighted_mse/best_model.pt \
        --benchmarks nasbench101 nasbench201

Example outputs:
    - Cross-benchmark correlation comparison
    - Transfer learning analysis
    - Publication-ready results table
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from tqdm import tqdm


logger = logging.getLogger(__name__)


def setup_logging(output_dir: Path):
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(output_dir / 'cross_validation.log'),
            logging.StreamHandler()
        ]
    )


def load_model(checkpoint_path: str, device: str):
    """Load trained GNN model from checkpoint."""
    from gnn_nas.models import GINPredictor, GATPredictor, GCNPredictor

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint['model_config']
    model_type = model_config['model_type']

    # Create model
    model_classes = {
        'GINPredictor': GINPredictor,
        'GATPredictor': GATPredictor,
        'GCNPredictor': GCNPredictor,
    }

    if model_type not in model_classes:
        raise ValueError(f"Unknown model type: {model_type}")

    model = model_classes[model_type](
        **{k: v for k, v in model_config.items()
           if k not in ['model_type', 'num_parameters']}
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    logger.info(f"Loaded {model_type} with {model.count_parameters():,} parameters")
    return model, checkpoint.get('data_metadata', {})


def validate_nasbench101(model, device: str, data_path: str = 'data/raw/nasbench_only108.tfrecord') -> Dict:
    """Validate on NAS-Bench-101 test set."""
    from gnn_nas.data import create_data_loaders
    from gnn_nas.training.metrics import compute_metrics

    logger.info("Validating on NAS-Bench-101...")

    if not os.path.exists(data_path):
        logger.warning(f"NAS-Bench-101 data not found at {data_path}")
        return {'error': 'Data not found'}

    # Load test set
    _, _, test_loader, metadata = create_data_loaders(
        data_path=data_path,
        batch_size=256,
        num_workers=0,
    )

    # Predict
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="NAS-Bench-101"):
            batch = batch.to(device)
            pred = model(batch).squeeze()
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(batch.y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Compute metrics
    spearman, _ = stats.spearmanr(all_preds, all_targets)
    kendall, _ = stats.kendalltau(all_preds, all_targets)
    pearson, _ = stats.pearsonr(all_preds, all_targets)

    results = {
        'benchmark': 'NAS-Bench-101',
        'num_samples': len(all_preds),
        'spearman': float(spearman),
        'kendall': float(kendall),
        'pearson': float(pearson),
    }

    logger.info(f"NAS-Bench-101 Results: Spearman={spearman:.4f}, Kendall={kendall:.4f}")
    return results


def validate_nasbench201(model, device: str, data_path: str = None, dataset: str = 'cifar10') -> Dict:
    """
    Validate on NAS-Bench-201 (zero-shot transfer).

    Note: This requires adapting the graph representation, as NAS-Bench-201
    uses a different cell structure than NAS-Bench-101.
    """
    logger.info(f"Validating on NAS-Bench-201 ({dataset})...")

    try:
        from nats_bench import create
    except ImportError:
        logger.warning("nats_bench not installed. Run: pip install nats_bench")
        return {'error': 'nats_bench not installed'}

    # Try to find NATS-Bench data
    possible_paths = [
        data_path,
        os.path.expanduser('~/.torch/NATS-tss-v1_0-3ffb9-simple'),
        'data/raw/NATS-tss-v1_0-3ffb9-simple',
    ]

    api = None
    for path in possible_paths:
        if path and os.path.exists(path):
            try:
                api = create(path, 'tss', fast_mode=True, verbose=False)
                logger.info(f"Loaded NATS-Bench from {path}")
                break
            except Exception as e:
                logger.warning(f"Failed to load from {path}: {e}")

    if api is None:
        logger.warning("NATS-Bench data not found. Download from: https://github.com/D-X-Y/NATS-Bench")
        return {
            'error': 'NATS-Bench data not found',
            'instructions': 'Download NATS-tss-v1_0-3ffb9-simple from https://github.com/D-X-Y/NATS-Bench'
        }

    # Note: Direct zero-shot transfer would require adapting the graph representation
    # This is a placeholder showing the approach
    logger.info("Note: Zero-shot transfer requires graph representation adaptation")
    logger.info("The cell structures differ between NAS-Bench-101 and NAS-Bench-201")

    return {
        'benchmark': 'NAS-Bench-201',
        'dataset': dataset,
        'status': 'requires_adaptation',
        'note': 'Graph representation needs adaptation for different cell structure',
        'recommendation': 'Implement NAS-Bench-201 graph converter for proper evaluation'
    }


def validate_consistency(model, device: str, data_path: str, num_seeds: int = 3) -> Dict:
    """
    Validate result consistency across multiple random splits.
    """
    from gnn_nas.data import create_data_loaders

    logger.info(f"Validating consistency across {num_seeds} random seeds...")

    spearman_scores = []

    for seed in [42, 123, 456][:num_seeds]:
        _, _, test_loader, _ = create_data_loaders(
            data_path=data_path,
            batch_size=256,
            num_workers=0,
            seed=seed,
        )

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                pred = model(batch).squeeze()
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(batch.y.cpu().numpy())

        spearman, _ = stats.spearmanr(all_preds, all_targets)
        spearman_scores.append(spearman)
        logger.info(f"Seed {seed}: Spearman = {spearman:.4f}")

    return {
        'num_seeds': num_seeds,
        'spearman_mean': float(np.mean(spearman_scores)),
        'spearman_std': float(np.std(spearman_scores)),
        'spearman_min': float(np.min(spearman_scores)),
        'spearman_max': float(np.max(spearman_scores)),
        'scores': spearman_scores,
    }


def compute_topk_accuracy(predictions: np.ndarray, targets: np.ndarray, k_percent: float) -> float:
    """Compute top-k% accuracy."""
    k = max(1, int(len(predictions) * k_percent / 100))

    pred_topk = set(np.argsort(predictions)[-k:])
    true_topk = set(np.argsort(targets)[-k:])

    overlap = len(pred_topk.intersection(true_topk))
    return overlap / k


def run_ablation_topk(model, device: str, data_path: str) -> Dict:
    """Compute top-k accuracy for various k values."""
    from gnn_nas.data import create_data_loaders

    logger.info("Computing top-k accuracy metrics...")

    _, _, test_loader, _ = create_data_loaders(
        data_path=data_path,
        batch_size=256,
        num_workers=0,
    )

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predictions"):
            batch = batch.to(device)
            pred = model(batch).squeeze()
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(batch.y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    k_values = [0.1, 0.5, 1.0, 5.0, 10.0]
    results = {}

    for k in k_values:
        acc = compute_topk_accuracy(all_preds, all_targets, k)
        results[f'top_{k}%'] = float(acc)
        logger.info(f"Top-{k}% accuracy: {acc:.4f}")

    return results


def print_summary_table(results: Dict):
    """Print publication-ready results table."""
    print("\n" + "="*70)
    print("VALIDATION RESULTS SUMMARY")
    print("="*70)

    if 'nasbench101' in results:
        nb101 = results['nasbench101']
        if 'error' not in nb101:
            print(f"\nNAS-Bench-101 (Test Set):")
            print(f"  Samples: {nb101['num_samples']:,}")
            print(f"  Spearman ρ: {nb101['spearman']:.4f}")
            print(f"  Kendall τ:  {nb101['kendall']:.4f}")
            print(f"  Pearson r:  {nb101['pearson']:.4f}")

    if 'consistency' in results:
        cons = results['consistency']
        print(f"\nConsistency (across {cons['num_seeds']} seeds):")
        print(f"  Spearman: {cons['spearman_mean']:.4f} ± {cons['spearman_std']:.4f}")

    if 'topk' in results:
        print(f"\nTop-k Accuracy:")
        for k, acc in results['topk'].items():
            print(f"  {k}: {acc:.4f}")

    if 'nasbench201' in results:
        nb201 = results['nasbench201']
        if nb201.get('status') == 'requires_adaptation':
            print(f"\nNAS-Bench-201: Requires graph representation adaptation")
            print(f"  {nb201.get('recommendation', '')}")

    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description='Cross-benchmark validation')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--benchmarks', nargs='+',
                       default=['nasbench101'],
                       choices=['nasbench101', 'nasbench201', 'consistency', 'topk'],
                       help='Benchmarks to validate on')
    parser.add_argument('--nasbench101_path', type=str,
                       default='data/raw/nasbench_only108.tfrecord',
                       help='Path to NAS-Bench-101 data')
    parser.add_argument('--nasbench201_path', type=str, default=None,
                       help='Path to NATS-Bench data')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device (auto, cuda, cpu)')
    parser.add_argument('--output_dir', type=str,
                       default='experiments/results/cross_validation',
                       help='Output directory')

    args = parser.parse_args()

    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir)

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    logger.info(f"Device: {device}")
    logger.info(f"Checkpoint: {args.checkpoint}")

    # Load model
    model, metadata = load_model(args.checkpoint, device)

    # Run validations
    results = {}

    if 'nasbench101' in args.benchmarks:
        results['nasbench101'] = validate_nasbench101(
            model, device, args.nasbench101_path
        )

    if 'nasbench201' in args.benchmarks:
        results['nasbench201'] = validate_nasbench201(
            model, device, args.nasbench201_path
        )

    if 'consistency' in args.benchmarks:
        results['consistency'] = validate_consistency(
            model, device, args.nasbench101_path
        )

    if 'topk' in args.benchmarks:
        results['topk'] = run_ablation_topk(
            model, device, args.nasbench101_path
        )

    # Save results
    results_path = output_dir / 'cross_validation_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")

    # Print summary
    print_summary_table(results)

    logger.info("Cross-benchmark validation complete!")


if __name__ == '__main__':
    main()
