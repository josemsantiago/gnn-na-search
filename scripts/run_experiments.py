#!/usr/bin/env python3
"""
Comprehensive Experiment Runner for GNN-NAS

Runs multiple trials of training and evaluation experiments with statistical analysis.
Generates publication-quality results suitable for academic papers.

Author: Jose Santiago Echevarria
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from scipy.stats import spearmanr, kendalltau, pearsonr
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

from gnn_nas.data.graph_converter import architecture_to_graph
from gnn_nas.models import GINPredictor, GATPredictor, GCNPredictor
from gnn_nas.training.metrics import compute_metrics
from gnn_nas.search import ArchitecturePredictor, RandomSearch, EvolutionarySearch


class ExperimentRunner:
    """Run comprehensive experiments with statistical rigor."""

    def __init__(
        self,
        output_dir: str = "experiments/publication_results",
        num_trials: int = 5,
        device: str = 'cpu'
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_trials = num_trials
        self.device = device
        self.results = {}

    def generate_synthetic_dataset(
        self,
        num_samples: int = 2000,
        seed: int = 42
    ) -> List[Tuple[np.ndarray, List[str], float]]:
        """Generate synthetic NAS-Bench-101-like dataset."""
        np.random.seed(seed)

        operations = [
            'input', 'conv1x1-bn-relu', 'conv3x3-bn-relu',
            'maxpool3x3', 'output'
        ]

        dataset = []
        for _ in range(num_samples):
            num_nodes = np.random.randint(4, 8)

            # Generate DAG adjacency
            adj = np.zeros((num_nodes, num_nodes), dtype=np.int32)
            for i in range(num_nodes - 1):
                num_connections = np.random.randint(1, min(3, num_nodes - i))
                targets = np.random.choice(
                    range(i + 1, num_nodes),
                    size=num_connections,
                    replace=False
                )
                adj[i, targets] = 1

            # Assign operations
            ops = ['input']
            for _ in range(num_nodes - 2):
                ops.append(np.random.choice(operations[1:4]))
            ops.append('output')

            # Compute synthetic performance
            score = 0.5
            score += min(num_nodes / 10.0, 0.15)
            score += adj.sum() / (num_nodes * (num_nodes - 1) / 2) * 0.1
            score += ops.count('conv3x3-bn-relu') * 0.05
            score += ops.count('conv1x1-bn-relu') * 0.03
            score -= ops.count('maxpool3x3') * 0.02
            score += np.random.normal(0, 0.05)
            score = np.clip(score, 0.3, 0.98)

            dataset.append((adj, ops, float(score)))

        return dataset

    def prepare_data(
        self,
        dataset: List,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42
    ):
        """Prepare train/val/test splits."""
        np.random.seed(seed)

        # Convert to graphs
        graphs = []
        for adj, ops, perf in dataset:
            try:
                graph = architecture_to_graph(adj, ops, target=perf)
                graphs.append(graph)
            except:
                continue

        # Split
        indices = np.random.permutation(len(graphs))
        train_size = int(train_ratio * len(graphs))
        val_size = int(val_ratio * len(graphs))

        train_graphs = [graphs[i] for i in indices[:train_size]]
        val_graphs = [graphs[i] for i in indices[train_size:train_size+val_size]]
        test_graphs = [graphs[i] for i in indices[train_size+val_size:]]

        return train_graphs, val_graphs, test_graphs

    def train_model(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 100,
        lr: float = 0.001,
        patience: int = 15
    ) -> Dict:
        """Train model with early stopping."""
        model = model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        criterion = nn.MSELoss()

        history = {'train_loss': [], 'val_loss': [], 'val_spearman': []}
        best_val_loss = float('inf')
        best_state = None
        patience_counter = 0

        for epoch in range(num_epochs):
            # Training
            model.train()
            train_losses = []
            for batch in train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                output = model(batch)
                loss = criterion(output, batch.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(loss.item())

            # Validation
            model.eval()
            val_losses = []
            val_preds, val_targets = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(self.device)
                    output = model(batch)
                    loss = criterion(output, batch.y)
                    val_losses.append(loss.item())
                    val_preds.extend(output.cpu().numpy().flatten())
                    val_targets.extend(batch.y.cpu().numpy().flatten())

            train_loss = np.mean(train_losses)
            val_loss = np.mean(val_losses)
            val_spearman, _ = spearmanr(val_preds, val_targets)

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_spearman'].append(val_spearman)

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        # Restore best model
        if best_state is not None:
            model.load_state_dict(best_state)

        return history

    def evaluate_model(
        self,
        model: nn.Module,
        test_loader: DataLoader
    ) -> Dict[str, float]:
        """Evaluate model on test set."""
        model.eval()
        model = model.to(self.device)

        all_preds, all_targets = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(self.device)
                output = model(batch)
                all_preds.extend(output.cpu().numpy().flatten())
                all_targets.extend(batch.y.cpu().numpy().flatten())

        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        return compute_metrics(all_preds, all_targets)

    def run_model_comparison(self):
        """Run multi-trial comparison of GNN architectures."""
        print("="*80)
        print("EXPERIMENT 1: GNN Architecture Comparison")
        print("="*80)

        models_to_test = {
            'GIN': GINPredictor,
            'GAT': GATPredictor,
            'GCN': GCNPredictor
        }

        all_results = {name: [] for name in models_to_test}

        for trial in range(self.num_trials):
            print(f"\n--- Trial {trial + 1}/{self.num_trials} ---")

            # Generate data with different seed per trial
            dataset = self.generate_synthetic_dataset(
                num_samples=2000,
                seed=42 + trial
            )
            train_graphs, val_graphs, test_graphs = self.prepare_data(
                dataset,
                seed=42 + trial
            )

            train_loader = DataLoader(train_graphs, batch_size=64, shuffle=True)
            val_loader = DataLoader(val_graphs, batch_size=64)
            test_loader = DataLoader(test_graphs, batch_size=64)

            input_dim = train_graphs[0].x.shape[1]

            for model_name, ModelClass in models_to_test.items():
                print(f"  Training {model_name}...", end=" ")

                torch.manual_seed(42 + trial)
                model = ModelClass(
                    input_dim=input_dim,
                    hidden_dim=128,
                    num_layers=5,
                    dropout=0.1
                )

                start_time = time.time()
                history = self.train_model(
                    model, train_loader, val_loader,
                    num_epochs=100, lr=0.001
                )
                train_time = time.time() - start_time

                metrics = self.evaluate_model(model, test_loader)
                metrics['train_time'] = train_time
                metrics['epochs'] = len(history['train_loss'])

                all_results[model_name].append(metrics)
                print(f"Spearman={metrics['spearman']:.4f}")

        # Compute statistics
        self.results['model_comparison'] = {}
        for model_name, trials in all_results.items():
            metrics_keys = trials[0].keys()
            self.results['model_comparison'][model_name] = {}

            for key in metrics_keys:
                values = [t[key] for t in trials]
                self.results['model_comparison'][model_name][key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'values': [float(v) for v in values]
                }

        return self.results['model_comparison']

    def run_search_comparison(self, model_checkpoint: str = None):
        """Compare search algorithms."""
        print("\n" + "="*80)
        print("EXPERIMENT 2: Search Algorithm Comparison")
        print("="*80)

        # Use a trained model or create one
        if model_checkpoint and Path(model_checkpoint).exists():
            checkpoint = torch.load(model_checkpoint, map_location=self.device, weights_only=False)
            model_config = checkpoint['model_config']
            model = GINPredictor(**{
                k: v for k, v in model_config.items()
                if k not in ['model_type', 'num_parameters']
            })
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            print("Loaded pre-trained model")
        else:
            print("Training a new model for search experiments...")
            dataset = self.generate_synthetic_dataset(num_samples=2000, seed=42)
            train_graphs, val_graphs, _ = self.prepare_data(dataset, seed=42)

            train_loader = DataLoader(train_graphs, batch_size=64, shuffle=True)
            val_loader = DataLoader(val_graphs, batch_size=64)

            model = GINPredictor(
                input_dim=train_graphs[0].x.shape[1],
                hidden_dim=128,
                num_layers=5,
                dropout=0.1
            )
            self.train_model(model, train_loader, val_loader)

        predictor = ArchitecturePredictor(model, device=self.device)

        search_results = {
            'random': [],
            'evolutionary': []
        }

        for trial in range(self.num_trials):
            print(f"\n--- Trial {trial + 1}/{self.num_trials} ---")
            seed = 42 + trial

            # Random Search
            print("  Running Random Search...", end=" ")
            random_search = RandomSearch(
                predictor=predictor,
                num_samples=200,
                seed=seed
            )
            predictor.clear_cache()
            start_time = time.time()
            _, _, best_fitness, history = random_search.search()
            search_time = time.time() - start_time

            search_results['random'].append({
                'best_fitness': float(best_fitness),
                'num_evaluations': len(history['all_fitness']),
                'time': search_time
            })
            print(f"Best={best_fitness:.4f}")

            # Evolutionary Search
            print("  Running Evolutionary Search...", end=" ")
            evo_search = EvolutionarySearch(
                predictor=predictor,
                population_size=30,
                num_generations=30,
                mutation_rate=0.3,
                crossover_rate=0.7,
                seed=seed
            )
            predictor.clear_cache()
            start_time = time.time()
            _, _, best_fitness, history = evo_search.search()
            search_time = time.time() - start_time

            search_results['evolutionary'].append({
                'best_fitness': float(best_fitness),
                'num_evaluations': history.get('total_evaluations', 0),
                'time': search_time
            })
            print(f"Best={best_fitness:.4f}")

        # Compute statistics
        self.results['search_comparison'] = {}
        for method, trials in search_results.items():
            self.results['search_comparison'][method] = {}
            for key in trials[0].keys():
                values = [t[key] for t in trials]
                self.results['search_comparison'][method][key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'values': [float(v) for v in values]
                }

        return self.results['search_comparison']

    def create_visualizations(self):
        """Create publication-quality visualizations."""
        print("\n" + "="*80)
        print("Creating Publication-Quality Visualizations")
        print("="*80)

        figures_dir = self.output_dir / 'figures'
        figures_dir.mkdir(exist_ok=True)

        # Set publication style
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            'font.size': 12,
            'axes.labelsize': 14,
            'axes.titlesize': 14,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 11,
            'figure.figsize': (8, 6),
            'figure.dpi': 150,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight'
        })

        # Figure 1: Model Comparison Bar Chart
        if 'model_comparison' in self.results:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            models = list(self.results['model_comparison'].keys())
            x = np.arange(len(models))
            width = 0.6

            # Spearman correlation
            ax = axes[0]
            means = [self.results['model_comparison'][m]['spearman']['mean'] for m in models]
            stds = [self.results['model_comparison'][m]['spearman']['std'] for m in models]
            bars = ax.bar(x, means, width, yerr=stds, capsize=5,
                         color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.8)
            ax.set_ylabel('Spearman Correlation (ρ)')
            ax.set_title('(a) Ranking Correlation by Model')
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.set_ylim(0, 1)
            ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5, label='Target (0.9)')
            ax.legend()

            # Training time
            ax = axes[1]
            means = [self.results['model_comparison'][m]['train_time']['mean'] for m in models]
            stds = [self.results['model_comparison'][m]['train_time']['std'] for m in models]
            bars = ax.bar(x, means, width, yerr=stds, capsize=5,
                         color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.8)
            ax.set_ylabel('Training Time (seconds)')
            ax.set_title('(b) Training Efficiency')
            ax.set_xticks(x)
            ax.set_xticklabels(models)

            plt.tight_layout()
            plt.savefig(figures_dir / 'model_comparison.png')
            plt.savefig(figures_dir / 'model_comparison.pdf')
            plt.close()
            print(f"  Saved model_comparison.png/pdf")

        # Figure 2: Search Algorithm Comparison
        if 'search_comparison' in self.results:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            methods = list(self.results['search_comparison'].keys())
            x = np.arange(len(methods))
            width = 0.5

            # Best fitness
            ax = axes[0]
            means = [self.results['search_comparison'][m]['best_fitness']['mean'] for m in methods]
            stds = [self.results['search_comparison'][m]['best_fitness']['std'] for m in methods]
            bars = ax.bar(x, means, width, yerr=stds, capsize=5,
                         color=['#9b59b6', '#f39c12'], alpha=0.8)
            ax.set_ylabel('Best Predicted Fitness')
            ax.set_title('(a) Search Performance')
            ax.set_xticks(x)
            ax.set_xticklabels(['Random', 'Evolutionary'])

            # Number of evaluations
            ax = axes[1]
            means = [self.results['search_comparison'][m]['num_evaluations']['mean'] for m in methods]
            stds = [self.results['search_comparison'][m]['num_evaluations']['std'] for m in methods]
            bars = ax.bar(x, means, width, yerr=stds, capsize=5,
                         color=['#9b59b6', '#f39c12'], alpha=0.8)
            ax.set_ylabel('Number of Evaluations')
            ax.set_title('(b) Search Efficiency')
            ax.set_xticks(x)
            ax.set_xticklabels(['Random', 'Evolutionary'])

            plt.tight_layout()
            plt.savefig(figures_dir / 'search_comparison.png')
            plt.savefig(figures_dir / 'search_comparison.pdf')
            plt.close()
            print(f"  Saved search_comparison.png/pdf")

        # Figure 3: Metrics Summary Table (as image)
        if 'model_comparison' in self.results:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.axis('off')

            # Prepare table data
            columns = ['Model', 'Spearman ρ', 'Kendall τ', 'MSE', 'R²', 'Time (s)']
            rows = []
            for model in self.results['model_comparison']:
                m = self.results['model_comparison'][model]
                rows.append([
                    model,
                    f"{m['spearman']['mean']:.4f} ± {m['spearman']['std']:.4f}",
                    f"{m['kendall_tau']['mean']:.4f} ± {m['kendall_tau']['std']:.4f}",
                    f"{m['mse']['mean']:.6f} ± {m['mse']['std']:.6f}",
                    f"{m['r2']['mean']:.4f} ± {m['r2']['std']:.4f}",
                    f"{m['train_time']['mean']:.1f} ± {m['train_time']['std']:.1f}"
                ])

            table = ax.table(
                cellText=rows,
                colLabels=columns,
                loc='center',
                cellLoc='center'
            )
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            table.scale(1.2, 1.8)

            # Style header
            for i in range(len(columns)):
                table[(0, i)].set_facecolor('#34495e')
                table[(0, i)].set_text_props(color='white', weight='bold')

            plt.title('Model Performance Summary (Mean ± Std over 5 trials)',
                     fontsize=14, fontweight='bold', pad=20)
            plt.savefig(figures_dir / 'results_table.png')
            plt.savefig(figures_dir / 'results_table.pdf')
            plt.close()
            print(f"  Saved results_table.png/pdf")

    def save_results(self):
        """Save all results to JSON."""
        results_path = self.output_dir / 'experiment_results.json'

        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"\nResults saved to {results_path}")

        # Also create a markdown summary
        self.create_markdown_report()

    def create_markdown_report(self):
        """Create markdown report."""
        report_path = self.output_dir / 'EXPERIMENT_REPORT.md'

        lines = [
            "# GNN-NAS Experiment Report",
            f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"\nNumber of trials: {self.num_trials}",
            "",
            "## 1. Model Architecture Comparison",
            "",
        ]

        if 'model_comparison' in self.results:
            lines.append("### Performance Metrics (Mean ± Std)")
            lines.append("")
            lines.append("| Model | Spearman ρ | Kendall τ | MSE | R² |")
            lines.append("|-------|-----------|-----------|-----|-----|")

            for model in self.results['model_comparison']:
                m = self.results['model_comparison'][model]
                lines.append(
                    f"| {model} | "
                    f"{m['spearman']['mean']:.4f} ± {m['spearman']['std']:.4f} | "
                    f"{m['kendall_tau']['mean']:.4f} ± {m['kendall_tau']['std']:.4f} | "
                    f"{m['mse']['mean']:.6f} | "
                    f"{m['r2']['mean']:.4f} |"
                )

            lines.append("")

            # Find best model
            best_model = max(
                self.results['model_comparison'].keys(),
                key=lambda k: self.results['model_comparison'][k]['spearman']['mean']
            )
            lines.append(f"**Best Model**: {best_model}")
            lines.append("")

        if 'search_comparison' in self.results:
            lines.append("## 2. Search Algorithm Comparison")
            lines.append("")
            lines.append("| Method | Best Fitness | Evaluations | Time (s) |")
            lines.append("|--------|--------------|-------------|----------|")

            for method in self.results['search_comparison']:
                m = self.results['search_comparison'][method]
                lines.append(
                    f"| {method.capitalize()} | "
                    f"{m['best_fitness']['mean']:.4f} ± {m['best_fitness']['std']:.4f} | "
                    f"{m['num_evaluations']['mean']:.0f} ± {m['num_evaluations']['std']:.0f} | "
                    f"{m['time']['mean']:.2f} |"
                )

            lines.append("")

        lines.extend([
            "## 3. Figures",
            "",
            "- `figures/model_comparison.png` - GNN architecture comparison",
            "- `figures/search_comparison.png` - Search algorithm comparison",
            "- `figures/results_table.png` - Summary results table",
            "",
            "## 4. Reproducibility",
            "",
            "All experiments use fixed random seeds (42 + trial_number) for reproducibility.",
            "To replicate these results:",
            "",
            "```bash",
            "python scripts/run_experiments.py --num_trials 5",
            "```",
            ""
        ])

        with open(report_path, 'w') as f:
            f.write('\n'.join(lines))

        print(f"Report saved to {report_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Run GNN-NAS experiments')
    parser.add_argument('--num_trials', type=int, default=5,
                       help='Number of trials per experiment')
    parser.add_argument('--output_dir', type=str,
                       default='experiments/publication_results',
                       help='Output directory')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Model checkpoint for search experiments')
    parser.add_argument('--skip_training', action='store_true',
                       help='Skip model training experiments')
    parser.add_argument('--skip_search', action='store_true',
                       help='Skip search experiments')

    args = parser.parse_args()

    print("="*80)
    print("GNN-NAS Comprehensive Experiment Suite")
    print("="*80)
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Number of trials: {args.num_trials}")
    print("="*80)

    runner = ExperimentRunner(
        output_dir=args.output_dir,
        num_trials=args.num_trials
    )

    if not args.skip_training:
        runner.run_model_comparison()

    if not args.skip_search:
        runner.run_search_comparison(args.checkpoint)

    runner.create_visualizations()
    runner.save_results()

    print("\n" + "="*80)
    print("All experiments completed successfully!")
    print("="*80)


if __name__ == '__main__':
    main()
