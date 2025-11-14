"""
Enhanced Synthetic Dataset Training

This script trains on an enhanced synthetic dataset with 10,000+ samples
and more realistic properties that closely mimic NAS-Bench-101.

Purpose:
- Validate full training pipeline before real data
- Establish baseline performance metrics
- Test scalability with larger datasets
- Verify all components work end-to-end

Note: This is NOT a substitute for real NAS-Bench-101 validation,
but rather a thorough system test with realistic scale.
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

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from gnn_nas.data.graph_converter import architecture_to_graph
from gnn_nas.models import GINPredictor, GATPredictor, GCNPredictor
from gnn_nas.training.metrics import compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EnhancedSyntheticNAS:
    """
    Enhanced synthetic NAS dataset that more closely mimics NAS-Bench-101.

    Improvements over simple synthetic:
    1. Larger scale (10K+ samples vs 1K)
    2. More realistic performance function
    3. Better architecture distribution
    4. Proper difficulty gradation
    5. Realistic noise characteristics
    """

    OPERATIONS = [
        'input',
        'conv1x1-bn-relu',
        'conv3x3-bn-relu',
        'maxpool3x3',
        'output'
    ]

    def __init__(self, num_samples=10000, seed=42):
        self.num_samples = num_samples
        self.seed = seed
        np.random.seed(seed)

    def _generate_dag(self, num_nodes):
        """Generate valid DAG with realistic connectivity"""
        adj = np.zeros((num_nodes, num_nodes), dtype=np.int32)

        # Input connects to some middle nodes
        num_first_layer = np.random.randint(1, min(3, num_nodes - 1))
        first_targets = np.random.choice(
            range(1, num_nodes - 1),
            size=num_first_layer,
            replace=False
        )
        adj[0, first_targets] = 1

        # Middle layers - each node connects to 1-2 future nodes
        for i in range(1, num_nodes - 2):
            num_connections = np.random.randint(1, min(3, num_nodes - i - 1))
            targets = np.random.choice(
                range(i + 1, num_nodes),
                size=num_connections,
                replace=False
            )
            adj[i, targets] = 1

        # Ensure output is reachable from some nodes
        sources = np.random.choice(
            range(1, num_nodes - 1),
            size=np.random.randint(1, min(3, num_nodes - 1)),
            replace=False
        )
        adj[sources, -1] = 1

        # Verify DAG is connected (input to output path exists)
        # If not, add minimal connections
        if not self._has_path(adj, 0, num_nodes - 1):
            # Connect input -> middle -> output
            middle = num_nodes // 2
            adj[0, middle] = 1
            adj[middle, -1] = 1

        return adj

    def _has_path(self, adj, start, end):
        """Check if path exists from start to end"""
        visited = set([start])
        queue = [start]

        while queue:
            node = queue.pop(0)
            if node == end:
                return True
            for next_node in range(adj.shape[1]):
                if adj[node, next_node] and next_node not in visited:
                    visited.add(next_node)
                    queue.append(next_node)
        return False

    def _assign_operations(self, num_nodes):
        """Assign operations with realistic distribution"""
        ops = ['input']

        # Middle layers - biased towards conv3x3 (better in practice)
        for _ in range(num_nodes - 2):
            # 50% conv3x3, 30% conv1x1, 20% maxpool
            r = np.random.random()
            if r < 0.5:
                ops.append('conv3x3-bn-relu')
            elif r < 0.8:
                ops.append('conv1x1-bn-relu')
            else:
                ops.append('maxpool3x3')

        ops.append('output')
        return ops

    def _compute_realistic_performance(self, adjacency, operations):
        """
        More realistic performance function based on actual NAS insights.

        Factors that matter in real NAS:
        1. Depth (network depth)
        2. Width (number of parallel paths)
        3. Operation quality (conv3x3 > conv1x1 > maxpool)
        4. Skip connections (help gradient flow)
        5. Bottlenecks (hurt performance)
        """
        num_nodes = len(operations)
        num_edges = adjacency.sum()

        # Base score (CIFAR-10 typical range: 0.85 - 0.95)
        score = 0.85

        # 1. Depth bonus (deeper is often better, but diminishing returns)
        depth_bonus = min(num_nodes / 10.0, 0.05)
        score += depth_bonus

        # 2. Width bonus (parallel paths are good)
        avg_out_degree = adjacency[:-1, :].sum(axis=1).mean()
        width_bonus = min(avg_out_degree / 3.0, 0.03)
        score += width_bonus

        # 3. Operation quality
        conv3x3_count = operations.count('conv3x3-bn-relu')
        conv1x1_count = operations.count('conv1x1-bn-relu')
        maxpool_count = operations.count('maxpool3x3')

        op_score = (conv3x3_count * 0.01) + (conv1x1_count * 0.005) - (maxpool_count * 0.005)
        score += op_score

        # 4. Skip connections (longer skips are valuable)
        skip_bonus = 0.0
        for i in range(num_nodes):
            for j in range(i + 2, num_nodes):  # Skip at least one node
                if adjacency[i, j]:
                    skip_length = j - i
                    skip_bonus += min(skip_length * 0.002, 0.01)
        score += skip_bonus

        # 5. Bottleneck penalty (nodes with only one connection)
        bottleneck_penalty = 0.0
        for i in range(1, num_nodes - 1):
            in_degree = adjacency[:, i].sum()
            out_degree = adjacency[i, :].sum()
            if in_degree == 1 and out_degree == 1:
                bottleneck_penalty += 0.005
        score -= bottleneck_penalty

        # 6. Realistic noise (actual training has variance)
        # Standard deviation matches NAS-Bench-101 variance across runs
        noise = np.random.normal(0, 0.01)
        score += noise

        # 7. Occasional "bad" architectures (realistic)
        if np.random.random() < 0.1:  # 10% are particularly bad
            score -= np.random.uniform(0.05, 0.15)

        # Clip to realistic CIFAR-10 range
        score = np.clip(score, 0.70, 0.96)

        return float(score)

    def generate(self):
        """Generate full enhanced dataset"""
        logger.info(f"Generating {self.num_samples} enhanced synthetic architectures...")

        dataset = []
        for _ in tqdm(range(self.num_samples), desc="Generating"):
            # Sample architecture size (NAS-Bench-101 uses 7 nodes)
            num_nodes = np.random.randint(5, 8)  # 5-7 nodes (closer to NAS-Bench-101)

            adjacency = self._generate_dag(num_nodes)
            operations = self._assign_operations(num_nodes)
            performance = self._compute_realistic_performance(adjacency, operations)

            dataset.append((adjacency, operations, performance))

        # Statistics
        perfs = [p for _, _, p in dataset]
        logger.info(f"Generated {len(dataset)} architectures")
        logger.info(f"Performance distribution:")
        logger.info(f"  Mean: {np.mean(perfs):.4f}")
        logger.info(f"  Std: {np.std(perfs):.4f}")
        logger.info(f"  Min: {np.min(perfs):.4f}")
        logger.info(f"  Max: {np.max(perfs):.4f}")
        logger.info(f"  Median: {np.median(perfs):.4f}")

        return dataset


def create_enhanced_dataloaders(
    num_train=8000,
    num_val=1000,
    num_test=1000,
    batch_size=64,
    seed=42
):
    """Create train/val/test loaders from enhanced synthetic data"""
    logger.info("Creating enhanced synthetic dataset...")

    total_samples = num_train + num_val + num_test
    generator = EnhancedSyntheticNAS(num_samples=total_samples, seed=seed)
    dataset = generator.generate()

    # Convert to PyG graphs
    logger.info("Converting to PyTorch Geometric graphs...")
    graphs = []
    for adjacency, operations, performance in tqdm(dataset, desc="Converting"):
        try:
            graph = architecture_to_graph(adjacency, operations, target=performance)
            graphs.append(graph)
        except Exception as e:
            logger.warning(f"Skipped invalid architecture: {e}")
            continue

    logger.info(f"Successfully converted {len(graphs)} graphs")

    # Split
    train_graphs = graphs[:num_train]
    val_graphs = graphs[num_train:num_train + num_val]
    test_graphs = graphs[num_train + num_val:]

    # Create loaders
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)

    logger.info(f"Created data loaders:")
    logger.info(f"  Train: {len(train_graphs)} samples, {len(train_loader)} batches")
    logger.info(f"  Val: {len(val_graphs)} samples, {len(val_loader)} batches")
    logger.info(f"  Test: {len(test_graphs)} samples, {len(test_loader)} batches")

    return train_loader, val_loader, test_loader


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        output = model(batch).squeeze()  # Shape: [batch_size]
        loss = criterion(output, batch.y)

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
            output = model(batch).squeeze()  # Shape: [batch_size]
            loss = criterion(output, batch.y)

            total_loss += loss.item()
            all_preds.extend(output.cpu().numpy().flatten())
            all_targets.extend(batch.y.cpu().numpy().flatten())

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(np.array(all_preds), np.array(all_targets))
    metrics['loss'] = avg_loss

    return metrics


def train_model(model, train_loader, val_loader, test_loader, args, device):
    """Complete training loop"""
    logger.info(f"Training {args.model.upper()} model")
    logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    criterion = nn.MSELoss()

    best_val_spearman = -float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'train_spearman': [], 'val_loss': [], 'val_spearman': []}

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

        scheduler.step(val_metrics['loss'])

        if epoch % 10 == 0:
            logger.info(
                f"Epoch {epoch:3d}: "
                f"Train ρ={train_metrics['spearman']:.4f}, "
                f"Val ρ={val_metrics['spearman']:.4f}"
            )

        # Save best model
        if val_metrics['spearman'] > best_val_spearman:
            best_val_spearman = val_metrics['spearman']
            patience_counter = 0

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_spearman': best_val_spearman
            }
            checkpoint_path = Path(args.output_dir) / f'best_model_{args.model}.pt'
            torch.save(checkpoint, checkpoint_path)
        else:
            patience_counter += 1

        if patience_counter >= args.early_stopping_patience:
            logger.info(f"Early stopping at epoch {epoch}")
            break

    training_time = time.time() - start_time

    # Load best and evaluate on test
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, criterion, device)

    logger.info("\n" + "="*80)
    logger.info(f"ENHANCED SYNTHETIC RESULTS - {args.model.upper()}")
    logger.info("="*80)
    logger.info(f"Training time: {training_time:.2f}s")
    logger.info(f"Test Spearman ρ: {test_metrics['spearman']:.4f}")
    logger.info(f"Test Kendall τ: {test_metrics['kendall_tau']:.4f}")
    logger.info(f"Test Pearson r: {test_metrics['pearson']:.4f}")
    logger.info(f"Test MSE: {test_metrics['mse']:.6f}")
    logger.info(f"Test R²: {test_metrics['r2']:.4f}")
    logger.info("="*80)

    results = {
        'model': args.model,
        'dataset': 'enhanced_synthetic',
        'num_samples': args.num_train + args.num_val + args.num_test,
        'training_time': training_time,
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'history': history
    }

    results_path = Path(args.output_dir) / f'results_enhanced_{args.model}.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='gin', choices=['gin', 'gat', 'gcn'])
    parser.add_argument('--num-train', type=int, default=8000)
    parser.add_argument('--num-val', type=int, default=1000)
    parser.add_argument('--num-test', type=int, default=1000)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--num-layers', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--early-stopping-patience', type=int, default=20)
    parser.add_argument('--output-dir', type=str, default='experiments/enhanced_synthetic')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='auto')

    args = parser.parse_args()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'auto' else 'cpu')
    logger.info(f"Using device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Create data
    train_loader, val_loader, test_loader = create_enhanced_dataloaders(
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        batch_size=args.batch_size,
        seed=args.seed
    )

    # Create model
    input_dim = next(iter(train_loader)).x.shape[1]
    logger.info(f"Input dimension: {input_dim}")

    if args.model == 'gin':
        model = GINPredictor(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=1,
            num_layers=args.num_layers
        )
    elif args.model == 'gat':
        model = GATPredictor(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=1,
            num_layers=args.num_layers
        )
    else:
        model = GCNPredictor(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=1,
            num_layers=args.num_layers
        )

    model = model.to(device)

    # Train
    results = train_model(model, train_loader, val_loader, test_loader, args, device)

    logger.info("\nNote: This is enhanced synthetic data, not real NAS-Bench-101")
    logger.info("For true validation, run: python scripts/train_nasbench101.py")


if __name__ == '__main__':
    main()
