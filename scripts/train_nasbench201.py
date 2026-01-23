#!/usr/bin/env python3
"""
NAS-Bench-201 Training Script.

This script trains a GNN predictor on NAS-Bench-201, which contains
15,625 architectures with results on CIFAR-10, CIFAR-100, and ImageNet-16-120.

NAS-Bench-201 uses a different cell structure than NAS-Bench-101:
- 4 nodes (1 input, 2 intermediate, 1 output)
- 6 edges with operations: none, skip_connect, nor_conv_1x1, nor_conv_3x3, avg_pool_3x3

Usage:
    python scripts/train_nasbench201.py --dataset cifar10 --epochs 100
    python scripts/train_nasbench201.py --dataset cifar100 --epochs 100
    python scripts/train_nasbench201.py --dataset imagenet16 --epochs 100

Author: Jose Santiago Echevarria
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import torch
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gnn_nas.data.nasbench201 import (
    NASBench201Dataset,
    create_nasbench201_loaders,
)
from gnn_nas.models.registry import create_model
from gnn_nas.training import Trainer
from gnn_nas.training.metrics import compute_metrics
from gnn_nas.constants import NASBench201


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy and torch types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        # Handle torch tensors
        if hasattr(obj, 'item'):
            return obj.item()
        if hasattr(obj, 'tolist'):
            return obj.tolist()
        return super().default(obj)


def train_nasbench201(
    dataset: str = 'cifar10',
    data_path: Optional[str] = None,
    output_dir: str = 'experiments/nasbench201',
    model_name: str = 'gin',
    hidden_dim: int = 128,
    num_layers: int = 5,
    dropout: float = 0.1,
    pooling: str = 'mean',
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    patience: int = 15,
    seed: int = 42,
    device: str = 'auto',
) -> Dict[str, Any]:
    """
    Train a GNN predictor on NAS-Bench-201.

    Args:
        dataset: Target dataset ('cifar10', 'cifar100', 'imagenet16')
        data_path: Path to NAS-Bench-201 data (optional, uses synthetic if not provided)
        output_dir: Output directory for checkpoints and results
        model_name: GNN model type ('gin', 'gat', 'gcn')
        hidden_dim: Hidden dimension size
        num_layers: Number of GNN layers
        dropout: Dropout rate
        pooling: Graph pooling method
        epochs: Maximum training epochs
        batch_size: Training batch size
        learning_rate: Learning rate
        weight_decay: L2 regularization
        patience: Early stopping patience
        seed: Random seed
        device: Device to use

    Returns:
        Dictionary with training results
    """
    # Set up paths
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = output_path / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)

    results_dir = output_path / 'results'
    results_dir.mkdir(exist_ok=True)

    # Determine device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    logger.info(f"Using device: {device}")
    logger.info(f"Training on NAS-Bench-201 ({dataset})")

    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Create data loaders
    logger.info("Loading NAS-Bench-201 data...")

    if data_path is None:
        raise ValueError(
            "data_path is required for NAS-Bench-201 training. "
            "Use --data_path data/raw/NATS-tss-v1_0-3ffb9-simple.tar"
        )

    train_loader, val_loader, test_loader, metadata = create_nasbench201_loaders(
        benchmark_path=data_path,
        dataset=dataset,
        batch_size=batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=seed,
        num_workers=0,
    )

    logger.info(f"Train size: {metadata['train_size']}")
    logger.info(f"Val size: {metadata['val_size']}")
    logger.info(f"Test size: {metadata['test_size']}")

    # Get input dimension from data
    sample_batch = next(iter(train_loader))
    input_dim = sample_batch.x.shape[1]
    logger.info(f"Input dimension: {input_dim}")

    # Create model
    logger.info(f"Creating {model_name.upper()} model...")
    model = create_model(
        model_name,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=1,
        num_layers=num_layers,
        dropout=dropout,
        pooling=pooling,
    )

    logger.info(f"Model parameters: {model.count_parameters():,}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        lr=learning_rate,
        weight_decay=weight_decay,
        early_stopping_patience=patience,
    )

    # Train
    logger.info("Starting training...")
    history = trainer.train(num_epochs=epochs)

    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_metrics = trainer.evaluate(test_loader, prefix='test')

    logger.info(f"\nTest Results:")
    logger.info(f"  Spearman: {test_metrics['test_spearman']:.4f}")
    logger.info(f"  Kendall:  {test_metrics['test_kendall_tau']:.4f}")
    logger.info(f"  Pearson:  {test_metrics['test_pearson']:.4f}")
    logger.info(f"  MSE:      {test_metrics['test_mse']:.6f}")
    logger.info(f"  MAE:      {test_metrics['test_mae']:.6f}")

    # Save checkpoint
    checkpoint_path = checkpoint_dir / f'{model_name}_predictor_{dataset}.pt'
    trainer.save_checkpoint(str(checkpoint_path))
    logger.info(f"Saved checkpoint to {checkpoint_path}")

    # Compile results
    results = {
        'timestamp': datetime.now().isoformat(),
        'framework_version': '0.3.0',
        'benchmark': 'NAS-Bench-201',
        'dataset': dataset,
        'model': {
            'name': model_name,
            'parameters': model.count_parameters(),
            'hidden_dim': hidden_dim,
            'num_layers': num_layers,
            'dropout': dropout,
            'pooling': pooling,
        },
        'training': {
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'weight_decay': weight_decay,
            'patience': patience,
            'seed': seed,
            'actual_epochs': len(history.get('train_loss', [])),
        },
        'data': {
            'train_size': metadata['train_size'],
            'val_size': metadata['val_size'],
            'test_size': metadata['test_size'],
        },
        'metrics': {
            'spearman': test_metrics['test_spearman'],
            'kendall_tau': test_metrics['test_kendall_tau'],
            'pearson': test_metrics['test_pearson'],
            'mse': test_metrics['test_mse'],
            'mae': test_metrics['test_mae'],
            'r2': test_metrics.get('test_r2'),
        },
        'best_val_spearman': max(history.get('val_spearman', [0])),
    }

    # Save results
    results_path = results_dir / f'training_results_{dataset}.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    logger.info(f"Saved results to {results_path}")

    # Save training history using NumpyEncoder for proper serialization
    history_path = results_dir / f'training_history_{dataset}.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2, cls=NumpyEncoder)

    return results


def _create_synthetic_data(batch_size: int, seed: int):
    """Create synthetic NAS-Bench-201 data for demonstration."""
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader

    np.random.seed(seed)
    torch.manual_seed(seed)

    # NAS-Bench-201 has 15,625 architectures (5^6 operation choices)
    n_architectures = 15625
    n_train = int(n_architectures * 0.8)
    n_val = int(n_architectures * 0.1)
    n_test = n_architectures - n_train - n_val

    # NAS-Bench-201 cell: 4 nodes, 6 edges
    # Operations: none (0), skip_connect (1), nor_conv_1x1 (2), nor_conv_3x3 (3), avg_pool_3x3 (4)
    n_ops = 5
    n_nodes = 4
    n_edges = 6

    # Edge connections in NAS-Bench-201 cell
    # (0->1, 0->2, 1->2, 0->3, 1->3, 2->3)
    edge_src = [0, 0, 1, 0, 1, 2]
    edge_dst = [1, 2, 2, 3, 3, 3]

    graphs = []

    for i in range(n_architectures):
        # Generate operation assignment for this architecture
        ops = []
        idx = i
        for _ in range(n_edges):
            ops.append(idx % n_ops)
            idx //= n_ops

        # Create node features (one-hot for node type + operation info)
        # Input node (0), intermediate (1,2), output (3)
        x = torch.zeros(n_nodes, n_ops + 4)  # 5 ops + 4 node types

        # Node type one-hot
        for j in range(n_nodes):
            x[j, n_ops + j] = 1.0

        # Aggregate operation features to target nodes
        for edge_idx, (src, dst) in enumerate(zip(edge_src, edge_dst)):
            x[dst, ops[edge_idx]] += 1.0

        # Normalize
        x = x / (x.sum(dim=1, keepdim=True) + 1e-8)

        # Edge index
        edge_index = torch.tensor([edge_src + edge_dst, edge_dst + edge_src], dtype=torch.long)

        # Synthetic accuracy (based on operation choices)
        # Prefer conv operations, penalize 'none'
        op_weights = [-0.5, 0.1, 0.3, 0.5, 0.2]  # none, skip, conv1x1, conv3x3, pool
        base_accuracy = 0.9 + sum(op_weights[op] * 0.01 for op in ops)
        accuracy = base_accuracy + np.random.randn() * 0.01
        accuracy = np.clip(accuracy, 0.7, 0.97)

        # Normalize to [-1, 1] range (similar to NAS-Bench-101 preprocessing)
        y = torch.tensor([(accuracy - 0.85) / 0.1], dtype=torch.float32)

        graphs.append(Data(x=x, edge_index=edge_index, y=y))

    # Shuffle and split
    np.random.shuffle(graphs)

    train_graphs = graphs[:n_train]
    val_graphs = graphs[n_train:n_train + n_val]
    test_graphs = graphs[n_train + n_val:]

    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)

    metadata = {
        'train_size': len(train_graphs),
        'val_size': len(val_graphs),
        'test_size': len(test_graphs),
        'input_dim': n_ops + 4,
        'synthetic': True,
    }

    logger.info(f"Created synthetic NAS-Bench-201 data:")
    logger.info(f"  Total architectures: {n_architectures}")
    logger.info(f"  Node features: {metadata['input_dim']}")

    return train_loader, val_loader, test_loader, metadata


def main():
    parser = argparse.ArgumentParser(
        description='Train GNN predictor on NAS-Bench-201',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Data arguments
    parser.add_argument(
        '--dataset', type=str, default='cifar10',
        choices=['cifar10', 'cifar100', 'ImageNet16-120'],
        help='Target dataset for accuracy prediction (use ImageNet16-120 for ImageNet)'
    )
    parser.add_argument(
        '--data_path', type=str, default='data/raw/NATS-tss-v1_0-3ffb9-simple.tar',
        help='Path to NAS-Bench-201 data (.tar bz2-compressed pickle file)'
    )
    parser.add_argument(
        '--output_dir', type=str, default='experiments/nasbench201',
        help='Output directory'
    )

    # Model arguments
    parser.add_argument('--model', type=str, default='gin', choices=['gin', 'gat', 'gcn'])
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--pooling', type=str, default='mean')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument(
        '--device', type=str, default='auto',
        help='Device (auto, cuda, cpu, mps)'
    )

    args = parser.parse_args()

    logger.info("="*60)
    logger.info("NAS-Bench-201 Training")
    logger.info("="*60)

    results = train_nasbench201(
        dataset=args.dataset,
        data_path=args.data_path,
        output_dir=args.output_dir,
        model_name=args.model,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pooling=args.pooling,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
    )

    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"""
NAS-Bench-201 GNN Predictor Training Summary
Dataset: {args.dataset}
Model: {args.model.upper()} ({results['model']['parameters']:,} parameters)

PERFORMANCE:
  Spearman Correlation: {results['metrics']['spearman']:.4f}
  Kendall Tau:          {results['metrics']['kendall_tau']:.4f}
  MSE:                  {results['metrics']['mse']:.6f}

Best Val Spearman: {results['best_val_spearman']:.4f}
""")


if __name__ == '__main__':
    main()
