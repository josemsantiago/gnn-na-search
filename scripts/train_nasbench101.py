"""
Train GNN models on NAS-Bench-101 dataset

This script trains Graph Neural Networks to predict architecture performance
on the complete NAS-Bench-101 benchmark.

Usage:
    python scripts/train_nasbench101.py \\
        --nasbench-path data/nasbench_full.tfrecord \\
        --model gin \\
        --hidden-dim 128 \\
        --num-layers 5 \\
        --batch-size 64 \\
        --epochs 100 \\
        --lr 0.001

Expected Results (based on prior work):
    - Spearman ρ: 0.90 - 0.95
    - Kendall τ: 0.75 - 0.85
    - Top-10 Accuracy: 70% - 80%
"""

import argparse
import logging
import json
import time
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import numpy as np
from torch_geometric.loader import DataLoader

# Import our modules
from gnn_nas.data.nasbench_dataset import create_nasbench_dataloaders
from gnn_nas.models import GINPredictor, GATPredictor, GCNPredictor
from gnn_nas.training.metrics import compute_metrics

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Forward pass
        output = model(batch)
        loss = criterion(output, batch.y)

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        all_preds.extend(output.detach().cpu().numpy().flatten())
        all_targets.extend(batch.y.cpu().numpy().flatten())

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(np.array(all_preds), np.array(all_targets))
    metrics['loss'] = avg_loss

    return metrics


def evaluate(model, loader, criterion, device):
    """Evaluate model"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            loss = criterion(output, batch.y)

            total_loss += loss.item()
            all_preds.extend(output.cpu().numpy().flatten())
            all_targets.extend(batch.y.cpu().numpy().flatten())

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(np.array(all_preds), np.array(all_targets))
    metrics['loss'] = avg_loss

    return metrics


def train_model(
    model,
    train_loader,
    val_loader,
    test_loader,
    args,
    device
):
    """Complete training loop"""
    logger.info(f"Training {args.model.upper()} model")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=args.lr_patience,
        verbose=True
    )
    criterion = nn.MSELoss()

    # Training state
    best_val_loss = float('inf')
    best_val_spearman = -float('inf')
    patience_counter = 0
    history = {
        'train_loss': [],
        'train_spearman': [],
        'val_loss': [],
        'val_spearman': []
    }

    # Training loop
    logger.info(f"Starting training for {args.epochs} epochs...")
    start_time = time.time()

    for epoch in range(args.epochs):
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        history['train_loss'].append(train_metrics['loss'])
        history['train_spearman'].append(train_metrics['spearman'])

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        history['val_loss'].append(val_metrics['loss'])
        history['val_spearman'].append(val_metrics['spearman'])

        # Learning rate scheduling
        scheduler.step(val_metrics['loss'])

        # Logging
        if epoch % args.log_interval == 0:
            logger.info(
                f"Epoch {epoch:3d}/{args.epochs}: "
                f"Train Loss={train_metrics['loss']:.6f}, "
                f"Train ρ={train_metrics['spearman']:.4f}, "
                f"Val Loss={val_metrics['loss']:.6f}, "
                f"Val ρ={val_metrics['spearman']:.4f}"
            )

        # Save best model (based on Spearman correlation, the primary metric)
        if val_metrics['spearman'] > best_val_spearman:
            best_val_spearman = val_metrics['spearman']
            best_val_loss = val_metrics['loss']
            patience_counter = 0

            # Save checkpoint
            checkpoint_path = Path(args.output_dir) / f'best_model_{args.model}.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_spearman': best_val_spearman,
                'val_loss': best_val_loss,
                'args': vars(args)
            }, checkpoint_path)
            logger.info(f"Saved best model (ρ={best_val_spearman:.4f}) to {checkpoint_path}")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= args.early_stopping_patience:
            logger.info(f"Early stopping at epoch {epoch}")
            break

    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.2f}s")

    # Load best model and evaluate on test set
    checkpoint_path = Path(args.output_dir) / f'best_model_{args.model}.pt'
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    logger.info("Evaluating best model on test set...")
    test_metrics = evaluate(model, test_loader, criterion, device)

    # Log final results
    logger.info("\n" + "="*80)
    logger.info(f"FINAL RESULTS - {args.model.upper()}")
    logger.info("="*80)
    logger.info(f"Training time: {training_time:.2f}s")
    logger.info(f"Best epoch: {checkpoint['epoch']}")
    logger.info(f"\nValidation Performance:")
    logger.info(f"  Spearman ρ: {best_val_spearman:.4f}")
    logger.info(f"  Loss: {best_val_loss:.6f}")
    logger.info(f"\nTest Set Performance:")
    logger.info(f"  Spearman ρ: {test_metrics['spearman']:.4f}")
    logger.info(f"  Kendall τ: {test_metrics['kendall_tau']:.4f}")
    logger.info(f"  Pearson r: {test_metrics['pearson']:.4f}")
    logger.info(f"  MSE: {test_metrics['mse']:.6f}")
    logger.info(f"  MAE: {test_metrics['mae']:.6f}")
    logger.info(f"  R²: {test_metrics['r2']:.4f}")

    # Top-k accuracy
    for k in [1, 5, 10, 20, 50]:
        key = f'top{k}_acc'
        if key in test_metrics:
            logger.info(f"  Top-{k} Accuracy: {test_metrics[key]:.4f}")

    logger.info("="*80)

    # Save results
    results = {
        'model': args.model,
        'training_time': training_time,
        'best_epoch': checkpoint['epoch'],
        'num_parameters': sum(p.numel() for p in model.parameters()),
        'validation': {
            'spearman': float(best_val_spearman),
            'loss': float(best_val_loss)
        },
        'test': {k: float(v) for k, v in test_metrics.items()},
        'history': history,
        'args': vars(args)
    }

    results_path = Path(args.output_dir) / f'results_{args.model}.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Train GNN on NAS-Bench-101')

    # Dataset
    parser.add_argument('--nasbench-path', type=str, required=True,
                        help='Path to nasbench_full.tfrecord')
    parser.add_argument('--data-root', type=str, default='data/processed',
                        help='Root directory for cached data')
    parser.add_argument('--max-train-samples', type=int, default=None,
                        help='Max training samples (None = all)')
    parser.add_argument('--max-val-samples', type=int, default=None,
                        help='Max validation samples (None = all)')
    parser.add_argument('--max-test-samples', type=int, default=None,
                        help='Max test samples (None = all)')

    # Model
    parser.add_argument('--model', type=str, default='gin',
                        choices=['gin', 'gat', 'gcn'],
                        help='GNN model type')
    parser.add_argument('--hidden-dim', type=int, default=128,
                        help='Hidden dimension size')
    parser.add_argument('--num-layers', type=int, default=5,
                        help='Number of GNN layers')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--pooling', type=str, default='mean',
                        choices=['mean', 'sum', 'max'],
                        help='Graph pooling method')

    # Training
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--lr-patience', type=int, default=5,
                        help='LR scheduler patience')
    parser.add_argument('--early-stopping-patience', type=int, default=20,
                        help='Early stopping patience')

    # Logging
    parser.add_argument('--log-interval', type=int, default=5,
                        help='Log every N epochs')
    parser.add_argument('--output-dir', type=str, default='experiments/nasbench101',
                        help='Output directory for checkpoints and results')

    # Other
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device to use')
    parser.add_argument('--num-workers', type=int, default=0,
                        help='Number of data loading workers')

    args = parser.parse_args()

    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader, val_loader, test_loader = create_nasbench_dataloaders(
        nasbench_path=args.nasbench_path,
        root=args.data_root,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        num_workers=args.num_workers,
        seed=args.seed
    )

    # Get input dimension from first batch
    sample_batch = next(iter(train_loader))
    input_dim = sample_batch.x.shape[1]
    logger.info(f"Input dimension: {input_dim}")

    # Create model
    if args.model == 'gin':
        model = GINPredictor(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            pooling=args.pooling
        )
    elif args.model == 'gat':
        model = GATPredictor(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            pooling=args.pooling
        )
    else:  # gcn
        model = GCNPredictor(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            pooling=args.pooling
        )

    model = model.to(device)

    # Train model
    results = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        args=args,
        device=device
    )

    # Print summary
    logger.info("\n" + "="*80)
    logger.info("TRAINING COMPLETE")
    logger.info("="*80)
    logger.info(f"Best model saved to: {args.output_dir}/best_model_{args.model}.pt")
    logger.info(f"Results saved to: {args.output_dir}/results_{args.model}.json")
    logger.info(f"\nTest Spearman ρ: {results['test']['spearman']:.4f}")
    logger.info(f"Target was: ρ > 0.90")
    if results['test']['spearman'] >= 0.90:
        logger.info("✅ TARGET ACHIEVED!")
    else:
        logger.info("⚠️  Below target (may need more training or hyperparameter tuning)")
    logger.info("="*80)


if __name__ == '__main__':
    main()
