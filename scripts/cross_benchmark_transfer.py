#!/usr/bin/env python3
"""
Cross-Benchmark Transfer Learning Experiments.

This script evaluates the generalization capabilities of GNN-based NAS predictors
across different search spaces:

1. Zero-shot transfer: Evaluate NAS-Bench-101 trained model on NAS-Bench-201
2. Fine-tuning: Pre-train on 101, fine-tune on 201 with limited data
3. Multi-task: Train on multiple benchmarks simultaneously
4. Cross-dataset: Train on CIFAR-10, evaluate on CIFAR-100 (within NAS-Bench-201)

This is critical research for understanding:
- How well GNN predictors generalize across search spaces
- Whether pre-training provides benefits for new benchmarks
- The relationship between architecture topology and performance

Author: Jose Santiago Echevarria
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import numpy as np
from scipy import stats
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gnn_nas.data import (
    create_data_loaders,
    create_nasbench201_loaders,
    NASBench201Dataset,
)
from gnn_nas.models.registry import create_model, ModelRegistry
from gnn_nas.training import Trainer, compute_metrics
from gnn_nas.training.metrics import compute_metrics as compute_all_metrics


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TransferResult:
    """Container for transfer learning results."""
    source_benchmark: str
    target_benchmark: str
    target_dataset: str
    transfer_type: str  # 'zero_shot', 'fine_tuned', 'scratch'

    # Performance metrics
    spearman: float
    kendall: float
    pearson: float
    mse: float
    mae: float

    # Additional info
    num_train_samples: int = 0
    num_test_samples: int = 0
    training_epochs: int = 0
    training_time: float = 0.0

    # Top-K accuracy
    top_1_pct: float = 0.0
    top_5_pct: float = 0.0
    top_10_pct: float = 0.0


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Cross-benchmark transfer learning experiments',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Source model
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to pretrained model checkpoint',
    )
    parser.add_argument(
        '--source-benchmark',
        type=str,
        default='nasbench101',
        choices=['nasbench101', 'nasbench201'],
        help='Source benchmark the model was trained on',
    )

    # Target benchmark
    parser.add_argument(
        '--target-benchmark',
        type=str,
        default='nasbench201',
        choices=['nasbench101', 'nasbench201'],
        help='Target benchmark to evaluate/fine-tune on',
    )
    parser.add_argument(
        '--target-dataset',
        type=str,
        default='cifar10',
        choices=['cifar10', 'cifar100', 'ImageNet16-120'],
        help='Target dataset (for NAS-Bench-201)',
    )

    # Data paths
    parser.add_argument(
        '--nasbench101-path',
        type=str,
        default='data/raw/nasbench_only108.tfrecord',
        help='Path to NAS-Bench-101 data',
    )
    parser.add_argument(
        '--nasbench201-path',
        type=str,
        default='data/raw/NATS-tss-v1_0-3ffb9-simple',
        help='Path to NAS-Bench-201 data',
    )

    # Experiment modes
    parser.add_argument(
        '--experiments',
        type=str,
        nargs='+',
        default=['zero_shot', 'fine_tune', 'scratch'],
        choices=['zero_shot', 'fine_tune', 'scratch', 'few_shot'],
        help='Which experiments to run',
    )

    # Fine-tuning settings
    parser.add_argument(
        '--fine-tune-epochs',
        type=int,
        default=50,
        help='Number of epochs for fine-tuning',
    )
    parser.add_argument(
        '--fine-tune-lr',
        type=float,
        default=0.0001,
        help='Learning rate for fine-tuning (typically lower than scratch)',
    )
    parser.add_argument(
        '--freeze-backbone',
        action='store_true',
        help='Freeze GNN backbone during fine-tuning',
    )

    # Few-shot settings
    parser.add_argument(
        '--few-shot-samples',
        type=int,
        nargs='+',
        default=[10, 50, 100, 500, 1000],
        help='Number of samples for few-shot experiments',
    )

    # Training from scratch settings
    parser.add_argument(
        '--scratch-epochs',
        type=int,
        default=100,
        help='Number of epochs for training from scratch',
    )

    # General settings
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed',
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size',
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to use',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='experiments/cross_benchmark',
        help='Output directory',
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load model from checkpoint.

    Returns:
        Tuple of (model, config)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get model config
    config = checkpoint.get('model_config', {})

    # Determine model type from config or checkpoint
    model_name = config.get('name', 'gin')

    # Create model
    model = create_model(
        model_name,
        input_dim=config.get('input_dim', 11),  # Default for NAS-Bench-101
        hidden_dim=config.get('hidden_dim', 128),
        output_dim=config.get('output_dim', 1),
        num_layers=config.get('num_layers', 5),
        dropout=config.get('dropout', 0.1),
        pooling=config.get('pooling', 'mean'),
    )

    # Load weights
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict)

    return model, config


def adapt_model_for_new_input_dim(
    model: nn.Module,
    old_input_dim: int,
    new_input_dim: int,
    device: torch.device,
) -> nn.Module:
    """
    Adapt a model to work with a different input dimension.

    Creates a projection layer to map new input features to the
    dimension expected by the pretrained model.
    """
    if old_input_dim == new_input_dim:
        return model

    logger.info(f"Adapting model from input_dim={old_input_dim} to {new_input_dim}")

    class AdaptedModel(nn.Module):
        def __init__(self, base_model, in_features, out_features):
            super().__init__()
            self.input_projection = nn.Linear(in_features, out_features)
            self.base_model = base_model

        def forward(self, data):
            # Project input features
            data.x = self.input_projection(data.x)
            return self.base_model(data)

        def count_parameters(self):
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

        def get_config(self):
            config = self.base_model.get_config()
            config['adapted_input_dim'] = self.input_projection.in_features
            return config

    adapted = AdaptedModel(model, new_input_dim, old_input_dim)
    return adapted.to(device)


@torch.no_grad()
def evaluate_zero_shot(
    model: nn.Module,
    test_loader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate model in zero-shot setting (no training on target).
    """
    model.eval()

    all_preds = []
    all_targets = []

    for data in tqdm(test_loader, desc="Zero-shot evaluation"):
        data = data.to(device)
        preds = model(data)

        all_preds.append(preds.cpu())
        all_targets.append(data.y.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Compute metrics
    metrics = compute_all_metrics(all_preds, all_targets, prefix='')

    return metrics


def run_zero_shot_transfer(
    args: argparse.Namespace,
    model: nn.Module,
    model_config: Dict[str, Any],
    device: torch.device,
) -> TransferResult:
    """
    Run zero-shot transfer experiment.

    Evaluates the pretrained model directly on the target benchmark
    without any training.
    """
    logger.info("\n" + "=" * 60)
    logger.info("ZERO-SHOT TRANSFER EXPERIMENT")
    logger.info("=" * 60)

    # Load target data
    if args.target_benchmark == 'nasbench201':
        _, _, test_loader, metadata = create_nasbench201_loaders(
            benchmark_path=args.nasbench201_path,
            dataset=args.target_dataset,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        _, _, test_loader, metadata = create_data_loaders(
            data_path=args.nasbench101_path,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    # Get input dimension from target data
    sample = next(iter(test_loader))
    target_input_dim = sample.x.shape[1]
    source_input_dim = model_config.get('input_dim', 11)

    # Adapt model if needed
    if target_input_dim != source_input_dim:
        model = adapt_model_for_new_input_dim(
            model, source_input_dim, target_input_dim, device
        )

    model = model.to(device)

    # Evaluate
    metrics = evaluate_zero_shot(model, test_loader, device)

    logger.info(f"Zero-shot Spearman: {metrics.get('spearman', 0):.4f}")
    logger.info(f"Zero-shot Kendall: {metrics.get('kendall_tau', 0):.4f}")

    return TransferResult(
        source_benchmark=args.source_benchmark,
        target_benchmark=args.target_benchmark,
        target_dataset=args.target_dataset,
        transfer_type='zero_shot',
        spearman=metrics.get('spearman', 0),
        kendall=metrics.get('kendall_tau', 0),
        pearson=metrics.get('pearson', 0),
        mse=metrics.get('mse', 0),
        mae=metrics.get('mae', 0),
        num_test_samples=metadata.get('test_size', 0),
    )


def run_fine_tune_transfer(
    args: argparse.Namespace,
    model: nn.Module,
    model_config: Dict[str, Any],
    device: torch.device,
) -> TransferResult:
    """
    Run fine-tuning transfer experiment.

    Starts from pretrained weights and fine-tunes on target data.
    """
    logger.info("\n" + "=" * 60)
    logger.info("FINE-TUNING TRANSFER EXPERIMENT")
    logger.info("=" * 60)

    # Load target data
    if args.target_benchmark == 'nasbench201':
        train_loader, val_loader, test_loader, metadata = create_nasbench201_loaders(
            benchmark_path=args.nasbench201_path,
            dataset=args.target_dataset,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        train_loader, val_loader, test_loader, metadata = create_data_loaders(
            data_path=args.nasbench101_path,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    # Get input dimension
    sample = next(iter(train_loader))
    target_input_dim = sample.x.shape[1]
    source_input_dim = model_config.get('input_dim', 11)

    # Adapt model if needed
    if target_input_dim != source_input_dim:
        model = adapt_model_for_new_input_dim(
            model, source_input_dim, target_input_dim, device
        )

    model = model.to(device)

    # Optionally freeze backbone
    if args.freeze_backbone:
        logger.info("Freezing backbone layers")
        for name, param in model.named_parameters():
            # Only train projection layer and output head
            if 'input_projection' not in name and 'output_head' not in name:
                param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"finetune_{args.target_dataset}_{timestamp}"
    output_dir = Path(args.output_dir) / exp_name

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer='adamw',
        lr=args.fine_tune_lr,
        weight_decay=1e-4,
        loss_fn='weighted_mse',
        device=str(device),
        checkpoint_dir=str(output_dir / 'checkpoints'),
        log_dir=str(output_dir / 'logs'),
        experiment_name=exp_name,
        early_stopping_patience=15,
    )

    import time
    start_time = time.time()
    history = trainer.train(num_epochs=args.fine_tune_epochs)
    training_time = time.time() - start_time

    # Get test metrics
    test_metrics = history.get('test_metrics', {})

    logger.info(f"Fine-tuned Spearman: {test_metrics.get('test_spearman', 0):.4f}")
    logger.info(f"Fine-tuned Kendall: {test_metrics.get('test_kendall_tau', 0):.4f}")

    return TransferResult(
        source_benchmark=args.source_benchmark,
        target_benchmark=args.target_benchmark,
        target_dataset=args.target_dataset,
        transfer_type='fine_tuned',
        spearman=test_metrics.get('test_spearman', 0),
        kendall=test_metrics.get('test_kendall_tau', 0),
        pearson=test_metrics.get('test_pearson', 0),
        mse=test_metrics.get('test_mse', 0),
        mae=test_metrics.get('test_mae', 0),
        num_train_samples=metadata.get('train_size', 0),
        num_test_samples=metadata.get('test_size', 0),
        training_epochs=args.fine_tune_epochs,
        training_time=training_time,
    )


def run_scratch_training(
    args: argparse.Namespace,
    model_config: Dict[str, Any],
    device: torch.device,
) -> TransferResult:
    """
    Train from scratch on target benchmark (baseline comparison).
    """
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING FROM SCRATCH (BASELINE)")
    logger.info("=" * 60)

    # Load target data
    if args.target_benchmark == 'nasbench201':
        train_loader, val_loader, test_loader, metadata = create_nasbench201_loaders(
            benchmark_path=args.nasbench201_path,
            dataset=args.target_dataset,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        train_loader, val_loader, test_loader, metadata = create_data_loaders(
            data_path=args.nasbench101_path,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    # Get input dimension
    sample = next(iter(train_loader))
    input_dim = sample.x.shape[1]

    # Create fresh model
    model_name = model_config.get('name', 'gin')
    model = create_model(
        model_name,
        input_dim=input_dim,
        hidden_dim=model_config.get('hidden_dim', 128),
        output_dim=1,
        num_layers=model_config.get('num_layers', 5),
        dropout=model_config.get('dropout', 0.1),
        pooling=model_config.get('pooling', 'mean'),
    )
    model = model.to(device)

    logger.info(f"Model parameters: {model.count_parameters():,}")

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"scratch_{args.target_dataset}_{timestamp}"
    output_dir = Path(args.output_dir) / exp_name

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer='adamw',
        lr=0.001,
        weight_decay=1e-4,
        loss_fn='weighted_mse',
        device=str(device),
        checkpoint_dir=str(output_dir / 'checkpoints'),
        log_dir=str(output_dir / 'logs'),
        experiment_name=exp_name,
        early_stopping_patience=20,
    )

    import time
    start_time = time.time()
    history = trainer.train(num_epochs=args.scratch_epochs)
    training_time = time.time() - start_time

    # Get test metrics
    test_metrics = history.get('test_metrics', {})

    logger.info(f"From-scratch Spearman: {test_metrics.get('test_spearman', 0):.4f}")
    logger.info(f"From-scratch Kendall: {test_metrics.get('test_kendall_tau', 0):.4f}")

    return TransferResult(
        source_benchmark='none',
        target_benchmark=args.target_benchmark,
        target_dataset=args.target_dataset,
        transfer_type='scratch',
        spearman=test_metrics.get('test_spearman', 0),
        kendall=test_metrics.get('test_kendall_tau', 0),
        pearson=test_metrics.get('test_pearson', 0),
        mse=test_metrics.get('test_mse', 0),
        mae=test_metrics.get('test_mae', 0),
        num_train_samples=metadata.get('train_size', 0),
        num_test_samples=metadata.get('test_size', 0),
        training_epochs=args.scratch_epochs,
        training_time=training_time,
    )


def run_few_shot_experiment(
    args: argparse.Namespace,
    model: nn.Module,
    model_config: Dict[str, Any],
    device: torch.device,
    num_samples: int,
) -> TransferResult:
    """
    Run few-shot transfer experiment with limited training data.
    """
    logger.info(f"\n--- Few-shot experiment with {num_samples} samples ---")

    # Load full target data
    if args.target_benchmark == 'nasbench201':
        full_train_loader, val_loader, test_loader, metadata = create_nasbench201_loaders(
            benchmark_path=args.nasbench201_path,
            dataset=args.target_dataset,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        full_train_loader, val_loader, test_loader, metadata = create_data_loaders(
            data_path=args.nasbench101_path,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    # Subsample training data
    full_dataset = full_train_loader.dataset
    n_total = len(full_dataset)

    if num_samples > n_total:
        logger.warning(f"Requested {num_samples} samples but only {n_total} available")
        num_samples = n_total

    # Random subset
    rng = np.random.RandomState(args.seed)
    indices = rng.choice(n_total, size=num_samples, replace=False)

    subset = torch.utils.data.Subset(full_dataset, indices)
    train_loader = torch.utils.data.DataLoader(
        subset,
        batch_size=min(args.batch_size, num_samples),
        shuffle=True,
    )

    # Get input dimension
    sample = next(iter(train_loader))
    target_input_dim = sample.x.shape[1]
    source_input_dim = model_config.get('input_dim', 11)

    # Create a fresh copy of the model with pretrained weights
    fresh_model, _ = load_model_from_checkpoint(args.checkpoint, device)

    # Adapt model if needed
    if target_input_dim != source_input_dim:
        fresh_model = adapt_model_for_new_input_dim(
            fresh_model, source_input_dim, target_input_dim, device
        )

    fresh_model = fresh_model.to(device)

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"fewshot_{num_samples}_{args.target_dataset}_{timestamp}"
    output_dir = Path(args.output_dir) / exp_name

    # Train with limited data
    trainer = Trainer(
        model=fresh_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer='adamw',
        lr=args.fine_tune_lr,
        weight_decay=1e-4,
        loss_fn='mse',  # Simpler loss for few-shot
        device=str(device),
        checkpoint_dir=str(output_dir / 'checkpoints'),
        log_dir=str(output_dir / 'logs'),
        experiment_name=exp_name,
        early_stopping_patience=20,
    )

    import time
    start_time = time.time()
    # Fewer epochs for few-shot to avoid overfitting
    epochs = min(args.fine_tune_epochs, 30 + num_samples // 10)
    history = trainer.train(num_epochs=epochs)
    training_time = time.time() - start_time

    # Get test metrics
    test_metrics = history.get('test_metrics', {})

    return TransferResult(
        source_benchmark=args.source_benchmark,
        target_benchmark=args.target_benchmark,
        target_dataset=args.target_dataset,
        transfer_type=f'few_shot_{num_samples}',
        spearman=test_metrics.get('test_spearman', 0),
        kendall=test_metrics.get('test_kendall_tau', 0),
        pearson=test_metrics.get('test_pearson', 0),
        mse=test_metrics.get('test_mse', 0),
        mae=test_metrics.get('test_mae', 0),
        num_train_samples=num_samples,
        num_test_samples=metadata.get('test_size', 0),
        training_epochs=epochs,
        training_time=training_time,
    )


def generate_report(results: List[TransferResult], output_path: Path) -> None:
    """Generate a comprehensive report of transfer learning results."""

    report = []
    report.append("=" * 70)
    report.append("CROSS-BENCHMARK TRANSFER LEARNING REPORT")
    report.append("=" * 70)
    report.append("")

    # Summary table
    report.append("SUMMARY TABLE")
    report.append("-" * 70)
    report.append(f"{'Transfer Type':<25} {'Spearman':>10} {'Kendall':>10} {'MAE':>10}")
    report.append("-" * 70)

    for r in results:
        report.append(
            f"{r.transfer_type:<25} {r.spearman:>10.4f} {r.kendall:>10.4f} {r.mae:>10.4f}"
        )

    report.append("-" * 70)
    report.append("")

    # Detailed results
    report.append("DETAILED RESULTS")
    report.append("-" * 70)

    for r in results:
        report.append(f"\n{r.transfer_type.upper()}")
        report.append(f"  Source: {r.source_benchmark}")
        report.append(f"  Target: {r.target_benchmark} ({r.target_dataset})")
        report.append(f"  Spearman: {r.spearman:.4f}")
        report.append(f"  Kendall:  {r.kendall:.4f}")
        report.append(f"  Pearson:  {r.pearson:.4f}")
        report.append(f"  MSE:      {r.mse:.6f}")
        report.append(f"  MAE:      {r.mae:.6f}")
        if r.training_time > 0:
            report.append(f"  Training time: {r.training_time:.1f}s")
        if r.num_train_samples > 0:
            report.append(f"  Training samples: {r.num_train_samples}")

    report.append("")
    report.append("=" * 70)

    # Save report
    report_text = "\n".join(report)
    with open(output_path / 'transfer_report.txt', 'w') as f:
        f.write(report_text)

    # Also save as JSON
    results_dict = [
        {
            'transfer_type': r.transfer_type,
            'source_benchmark': r.source_benchmark,
            'target_benchmark': r.target_benchmark,
            'target_dataset': r.target_dataset,
            'spearman': r.spearman,
            'kendall': r.kendall,
            'pearson': r.pearson,
            'mse': r.mse,
            'mae': r.mae,
            'num_train_samples': r.num_train_samples,
            'training_time': r.training_time,
        }
        for r in results
    ]

    with open(output_path / 'transfer_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)

    logger.info(f"Report saved to {output_path}")
    print("\n" + report_text)


def main():
    """Main function."""
    args = parse_args()

    # Set seed
    set_seed(args.seed)

    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    logger.info(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load pretrained model
    logger.info(f"Loading model from {args.checkpoint}")
    model, model_config = load_model_from_checkpoint(args.checkpoint, device)
    logger.info(f"Loaded model config: {model_config}")

    # Run experiments
    results = []

    if 'zero_shot' in args.experiments:
        # Make a fresh copy for zero-shot (don't modify)
        zero_shot_model, _ = load_model_from_checkpoint(args.checkpoint, device)
        result = run_zero_shot_transfer(args, zero_shot_model, model_config, device)
        results.append(result)

    if 'fine_tune' in args.experiments:
        # Make a fresh copy for fine-tuning
        ft_model, _ = load_model_from_checkpoint(args.checkpoint, device)
        result = run_fine_tune_transfer(args, ft_model, model_config, device)
        results.append(result)

    if 'scratch' in args.experiments:
        result = run_scratch_training(args, model_config, device)
        results.append(result)

    if 'few_shot' in args.experiments:
        logger.info("\n" + "=" * 60)
        logger.info("FEW-SHOT TRANSFER EXPERIMENTS")
        logger.info("=" * 60)

        for n_samples in args.few_shot_samples:
            result = run_few_shot_experiment(
                args, model, model_config, device, n_samples
            )
            results.append(result)
            logger.info(f"Few-shot ({n_samples}): Spearman={result.spearman:.4f}")

    # Generate report
    generate_report(results, output_dir)


if __name__ == '__main__':
    main()
