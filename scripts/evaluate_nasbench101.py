#!/usr/bin/env python3
"""
Comprehensive NAS-Bench-101 Evaluation Script.

This script performs a complete evaluation of a trained GNN predictor
using the new GNN-NAS framework (v0.3.0), including:

1. Standard metrics (MSE, MAE, correlations)
2. Ranking quality (Spearman, Kendall, Top-K accuracy)
3. Uncertainty quantification (MC Dropout)
4. Error analysis and categorization
5. Feature importance analysis

Author: Jose Santiago Echevarria
"""

import os
import sys
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

import torch
import numpy as np
from scipy import stats
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Use the new framework
from gnn_nas import (
    # Data
    create_data_loaders,
    NASBench101,
    # Models
    create_model,
    ModelRegistry,
    # Training
    compute_metrics,
    # Evaluation
    MCDropoutUncertainty,
    CalibrationAnalyzer,
    ErrorAnalyzer,
    GradientFeatureImportance,
)
from gnn_nas.training.metrics import compute_metrics as compute_all_metrics


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def load_model(checkpoint_path: str, device: torch.device):
    """Load trained model from checkpoint."""
    logger.info(f"Loading model from {checkpoint_path}")
    # weights_only=False needed for checkpoints with numpy arrays (PyTorch 2.6+)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Get model config
    config = checkpoint.get('model_config', {})
    model_name = config.get('name', 'gin')

    # Create model using registry
    model = create_model(
        model_name,
        input_dim=config.get('input_dim', 11),
        hidden_dim=config.get('hidden_dim', 128),
        output_dim=config.get('output_dim', 1),
        num_layers=config.get('num_layers', 5),
        dropout=config.get('dropout', 0.1),
        pooling=config.get('pooling', 'mean'),
    )

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    logger.info(f"Loaded {model_name.upper()} model with {model.count_parameters():,} parameters")

    return model, config, checkpoint


@torch.no_grad()
def evaluate_standard_metrics(model, test_loader, device):
    """Compute standard evaluation metrics."""
    logger.info("Computing standard metrics...")

    all_preds = []
    all_targets = []

    for data in tqdm(test_loader, desc="Evaluating"):
        data = data.to(device)
        preds = model(data)
        all_preds.append(preds.cpu())
        all_targets.append(data.y.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Compute metrics
    metrics = compute_all_metrics(all_preds, all_targets, prefix='test_')

    return metrics, all_preds.numpy(), all_targets.numpy()


def compute_top_k_accuracy(predictions, targets, k_percentages=[0.1, 0.5, 1.0, 5.0, 10.0]):
    """Compute Top-K accuracy at various percentages."""
    # Ensure 1D arrays
    predictions = np.array(predictions).flatten()
    targets = np.array(targets).flatten()
    n = len(predictions)
    top_k_results = {}

    for k_pct in k_percentages:
        k = max(1, int(n * k_pct / 100))

        # Get indices of top-k predictions and targets
        pred_top_k = set(np.argsort(predictions)[-k:].tolist())
        true_top_k = set(np.argsort(targets)[-k:].tolist())

        # Compute overlap
        overlap = len(pred_top_k & true_top_k)
        accuracy = overlap / k * 100

        top_k_results[f'top_{k_pct}_pct'] = {
            'k': k,
            'overlap': overlap,
            'accuracy': accuracy
        }

    return top_k_results


def compute_ndcg(predictions, targets, k=None):
    """Compute Normalized Discounted Cumulative Gain."""
    predictions = np.array(predictions).flatten()
    targets = np.array(targets).flatten()
    n = len(predictions)
    if k is None:
        k = n
    k = min(k, n)

    # Get ranking from predictions
    pred_ranks = np.argsort(predictions)[::-1][:k]

    # Compute DCG
    dcg = 0.0
    for i, idx in enumerate(pred_ranks):
        rel = targets[idx]
        dcg += (2**rel - 1) / np.log2(i + 2)

    # Compute ideal DCG
    ideal_order = np.argsort(targets)[::-1][:k]
    idcg = 0.0
    for i, idx in enumerate(ideal_order):
        rel = targets[idx]
        idcg += (2**rel - 1) / np.log2(i + 2)

    if idcg == 0:
        return 1.0

    return dcg / idcg


def evaluate_uncertainty(model, test_loader, device, n_samples=30):
    """Evaluate uncertainty quantification."""
    logger.info(f"Evaluating uncertainty with {n_samples} MC samples...")

    mc_dropout = MCDropoutUncertainty(model, n_samples=n_samples)
    means, stds, targets = mc_dropout.batch_predict(test_loader, show_progress=True)

    # Analyze calibration
    analyzer = CalibrationAnalyzer(n_bins=10)
    calibration = analyzer.compute_calibration_metrics(means, stds, targets)

    # Compute conformal scaling
    n_cal = len(means) // 2
    cal_scale = analyzer.compute_conformal_interval(
        means[:n_cal], stds[:n_cal], targets[:n_cal], alpha=0.05
    )

    # Apply calibration and check coverage
    calibrated_stds = stds * cal_scale
    lower = means - 1.96 * calibrated_stds
    upper = means + 1.96 * calibrated_stds
    calibrated_coverage = np.mean((targets >= lower) & (targets <= upper))

    return {
        'ece': calibration.ece,
        'mce': calibration.mce,
        'coverage_rate': calibration.coverage_rate,
        'calibrated_coverage': calibrated_coverage,
        'sharpness': calibration.sharpness,
        'conformal_scale': cal_scale,
        'mean_uncertainty': float(np.mean(stds)),
        'uncertainty_correlation_with_error': float(
            stats.spearmanr(stds, np.abs(means - targets))[0]
        ),
    }


def analyze_errors(model, test_loader, device, metadata):
    """Analyze prediction errors."""
    logger.info("Analyzing errors...")

    # Get all predictions
    all_preds = []
    all_targets = []

    model.eval()
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            preds = model(data)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(data.y.cpu().numpy())

    predictions = np.concatenate(all_preds).flatten()
    targets = np.concatenate(all_targets).flatten()
    errors = np.abs(predictions - targets)

    # Error statistics
    error_stats = {
        'mean_absolute_error': float(np.mean(errors)),
        'median_absolute_error': float(np.median(errors)),
        'std_absolute_error': float(np.std(errors)),
        'max_absolute_error': float(np.max(errors)),
        'error_percentile_90': float(np.percentile(errors, 90)),
        'error_percentile_95': float(np.percentile(errors, 95)),
        'error_percentile_99': float(np.percentile(errors, 99)),
    }

    # Error by target range (quintiles)
    target_quintiles = np.percentile(targets, [0, 20, 40, 60, 80, 100])
    error_by_range = {}
    for i in range(5):
        mask = (targets >= target_quintiles[i]) & (targets < target_quintiles[i+1] + 1e-6)
        if mask.sum() > 0:
            error_by_range[f'quintile_{i+1}'] = {
                'target_range': [float(target_quintiles[i]), float(target_quintiles[i+1])],
                'count': int(mask.sum()),
                'mean_error': float(np.mean(errors[mask])),
            }

    error_stats['error_by_target_quintile'] = error_by_range

    return error_stats




def main():
    """Main evaluation function."""
    # Configuration
    checkpoint_path = 'experiments/nasbench101/checkpoints/gin_predictor.pt'
    data_path = 'data/raw/nasbench_only108.tfrecord'
    output_dir = Path('experiments/nasbench101/results')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load model
    model, config, checkpoint = load_model(checkpoint_path, device)

    # Load data
    logger.info("Loading data...")
    train_loader, val_loader, test_loader, metadata = create_data_loaders(
        data_path=data_path,
        batch_size=64,
        seed=42,
    )

    logger.info(f"Test set size: {metadata['test_size']}")

    # =========================================================================
    # 1. Standard Metrics
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("STANDARD METRICS")
    logger.info("="*60)

    metrics, predictions, targets = evaluate_standard_metrics(model, test_loader, device)

    logger.info(f"Test Spearman: {metrics['test_spearman']:.4f}")
    logger.info(f"Test Kendall:  {metrics['test_kendall_tau']:.4f}")
    logger.info(f"Test Pearson:  {metrics['test_pearson']:.4f}")
    logger.info(f"Test MSE:      {metrics['test_mse']:.6f}")
    logger.info(f"Test MAE:      {metrics['test_mae']:.6f}")

    # =========================================================================
    # 2. Top-K Accuracy
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("TOP-K ACCURACY")
    logger.info("="*60)

    top_k = compute_top_k_accuracy(predictions, targets)

    for k_name, result in top_k.items():
        logger.info(f"{k_name}: {result['accuracy']:.2f}% ({result['overlap']}/{result['k']})")

    # =========================================================================
    # 3. NDCG
    # =========================================================================
    ndcg_10 = compute_ndcg(predictions, targets, k=int(len(predictions) * 0.01))
    ndcg_100 = compute_ndcg(predictions, targets, k=int(len(predictions) * 0.1))
    ndcg_full = compute_ndcg(predictions, targets)

    logger.info(f"\nNDCG@1%:   {ndcg_10:.4f}")
    logger.info(f"NDCG@10%:  {ndcg_100:.4f}")
    logger.info(f"NDCG@full: {ndcg_full:.4f}")

    # =========================================================================
    # 4. Uncertainty Quantification
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("UNCERTAINTY QUANTIFICATION")
    logger.info("="*60)

    uncertainty = evaluate_uncertainty(model, test_loader, device, n_samples=30)

    logger.info(f"ECE:                    {uncertainty['ece']:.4f}")
    logger.info(f"MCE:                    {uncertainty['mce']:.4f}")
    logger.info(f"Raw Coverage (95%):     {uncertainty['coverage_rate']:.4f}")
    logger.info(f"Calibrated Coverage:    {uncertainty['calibrated_coverage']:.4f}")
    logger.info(f"Conformal Scale:        {uncertainty['conformal_scale']:.4f}")
    logger.info(f"Uncertainty-Error Corr: {uncertainty['uncertainty_correlation_with_error']:.4f}")

    # =========================================================================
    # 5. Error Analysis
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("ERROR ANALYSIS")
    logger.info("="*60)

    error_analysis = analyze_errors(model, test_loader, device, metadata)

    logger.info(f"Mean Absolute Error:   {error_analysis['mean_absolute_error']:.6f}")
    logger.info(f"Median Absolute Error: {error_analysis['median_absolute_error']:.6f}")
    logger.info(f"90th Percentile Error: {error_analysis['error_percentile_90']:.6f}")
    logger.info(f"95th Percentile Error: {error_analysis['error_percentile_95']:.6f}")

    logger.info("\nError by target quintile:")
    for q, stats in error_analysis['error_by_target_quintile'].items():
        logger.info(f"  {q}: MAE={stats['mean_error']:.6f} (n={stats['count']})")

    # =========================================================================
    # Compile Results
    # =========================================================================
    results = {
        'timestamp': datetime.now().isoformat(),
        'framework_version': '0.3.0',
        'model': {
            'name': config.get('name', 'gin'),
            'parameters': model.count_parameters(),
            'config': config,
        },
        'data': {
            'benchmark': 'NAS-Bench-101',
            'train_size': metadata['train_size'],
            'val_size': metadata['val_size'],
            'test_size': metadata['test_size'],
        },
        'metrics': {
            'spearman': metrics['test_spearman'],
            'kendall_tau': metrics['test_kendall_tau'],
            'pearson': metrics['test_pearson'],
            'mse': metrics['test_mse'],
            'mae': metrics['test_mae'],
            'r2': metrics.get('test_r2', None),
        },
        'top_k_accuracy': {k: v['accuracy'] for k, v in top_k.items()},
        'ndcg': {
            'ndcg_1_pct': ndcg_10,
            'ndcg_10_pct': ndcg_100,
            'ndcg_full': ndcg_full,
        },
        'uncertainty': uncertainty,
        'error_analysis': error_analysis,
    }

    # Save results
    results_path = output_dir / 'comprehensive_evaluation.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    logger.info(f"\nResults saved to {results_path}")

    # =========================================================================
    # Print Summary
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("SUMMARY")
    logger.info("="*60)
    logger.info(f"""
NAS-Bench-101 GNN Predictor Evaluation
Framework Version: 0.3.0

Model: {config.get('name', 'GIN').upper()} ({model.count_parameters():,} parameters)

RANKING PERFORMANCE:
  Spearman Correlation: {metrics['test_spearman']:.4f}
  Kendall Tau:          {metrics['test_kendall_tau']:.4f}

TOP-K ACCURACY:
  Top 0.1%: {top_k['top_0.1_pct']['accuracy']:.1f}%
  Top 1%:   {top_k['top_1.0_pct']['accuracy']:.1f}%
  Top 5%:   {top_k['top_5.0_pct']['accuracy']:.1f}%
  Top 10%:  {top_k['top_10.0_pct']['accuracy']:.1f}%

UNCERTAINTY:
  Calibrated Coverage (95%): {uncertainty['calibrated_coverage']:.1%}
  Uncertainty-Error Corr:    {uncertainty['uncertainty_correlation_with_error']:.4f}
""")


if __name__ == '__main__':
    main()
