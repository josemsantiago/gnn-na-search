#!/usr/bin/env python3
"""
Model Comparison Script for GNN-NAS.

This script provides comprehensive comparison between different GNN architectures:
- GIN (Graph Isomorphism Network)
- GAT (Graph Attention Network)
- GCN (Graph Convolutional Network)

Comparison includes:
- Performance metrics (Spearman, Kendall, Pearson, MSE)
- Statistical significance tests
- Computational efficiency (time, memory)
- Parameter count analysis
- Publication-ready tables and visualizations

Usage:
    # Compare all three models
    python scripts/compare_models.py --models gin,gat,gcn

    # Quick comparison with fewer seeds
    python scripts/compare_models.py --models gin,gat --seeds 3

Author: Jose Santiago Echevarria
Date: January 2025
"""

import os
import sys
import argparse
import json
import logging
import time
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
from gnn_nas.constants import NASBench101, TrainingDefaults


logger = logging.getLogger(__name__)


def setup_logging(output_dir: Path) -> None:
    """Configure logging."""
    log_file = output_dir / 'model_comparison.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


class ModelComparison:
    """
    Comprehensive model comparison framework.

    Provides fair comparison between different GNN architectures
    with statistical significance testing.
    """

    def __init__(
        self,
        models: List[str],
        data_path: str,
        output_dir: Path,
        device: str = 'auto',
        num_seeds: int = 5,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize model comparison.

        Args:
            models: List of model names to compare
            data_path: Path to NAS-Bench-101 data
            output_dir: Output directory
            device: Device to use
            num_seeds: Number of seeds for statistical significance
            config: Training configuration
        """
        self.models = models
        self.data_path = data_path
        self.output_dir = output_dir
        self.num_seeds = num_seeds

        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        self.config = config or {
            'epochs': 100,
            'batch_size': 64,
            'learning_rate': 0.001,
            'weight_decay': 1e-4,
            'patience': 15,
            'hidden_dim': 128,
            'num_layers': 5,
            'dropout': 0.1,
            'pooling': 'mean',
        }

        # Results storage
        self.results: Dict[str, Dict[str, Any]] = {}
        self.timing_results: Dict[str, Dict[str, float]] = {}

    def train_model(
        self,
        model_name: str,
        seed: int,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Train a model and return metrics and timing info.

        Args:
            model_name: Name of model to train
            seed: Random seed

        Returns:
            Tuple of (test_metrics, timing_info)
        """
        logger.info(f"  Training {model_name.upper()} (seed {seed})...")

        # Set seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Create data loaders
        train_loader, val_loader, test_loader, metadata = create_data_loaders(
            data_path=self.data_path,
            batch_size=self.config['batch_size'],
            num_workers=0,
            seed=seed,
        )

        input_dim = train_loader.dataset[0].x.shape[1]

        # Create model
        start_time = time.time()
        model = create_model(
            model_name,
            input_dim=input_dim,
            hidden_dim=self.config['hidden_dim'],
            num_layers=self.config['num_layers'],
            dropout=self.config['dropout'],
            pooling=self.config['pooling'],
        )
        model_creation_time = time.time() - start_time

        # Get model info
        num_params = model.count_parameters()

        # Create trainer
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=self.device,
            learning_rate=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
            epochs=self.config['epochs'],
            early_stopping_patience=self.config['patience'],
        )

        # Train with timing
        start_time = time.time()
        history = trainer.train()
        training_time = time.time() - start_time

        # Evaluate with timing
        start_time = time.time()
        test_metrics = trainer.evaluate(test_loader, prefix='test')
        eval_time = time.time() - start_time

        # Measure inference speed
        inference_times = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(self.device)
                start = time.time()
                _ = model(batch)
                inference_times.append(time.time() - start)
                if len(inference_times) > 100:
                    break

        # Timing info
        timing = {
            'training_time': training_time,
            'eval_time': eval_time,
            'inference_time_mean': float(np.mean(inference_times)),
            'inference_time_std': float(np.std(inference_times)),
            'num_parameters': num_params,
            'epochs_trained': len(history.get('train_loss', [])),
        }

        return test_metrics, timing

    def run_comparison(self) -> None:
        """Run full comparison across all models and seeds."""
        logger.info("\n" + "="*60)
        logger.info("STARTING MODEL COMPARISON")
        logger.info("="*60)
        logger.info(f"Models: {self.models}")
        logger.info(f"Seeds: {self.num_seeds}")
        logger.info(f"Device: {self.device}")

        seeds = [42, 123, 456, 789, 1000][:self.num_seeds]

        for model_name in self.models:
            logger.info(f"\n{'='*60}")
            logger.info(f"MODEL: {model_name.upper()}")
            logger.info("="*60)

            model_results = []
            model_timings = []

            for seed in seeds:
                try:
                    metrics, timing = self.train_model(model_name, seed)
                    model_results.append(metrics)
                    model_timings.append(timing)

                    logger.info(
                        f"    Seed {seed}: Spearman={metrics['test_spearman']:.4f}, "
                        f"Kendall={metrics['test_kendall_tau']:.4f}"
                    )

                except Exception as e:
                    logger.error(f"  Failed for seed {seed}: {e}")
                    import traceback
                    traceback.print_exc()

            # Aggregate results
            if model_results:
                self.results[model_name] = self._aggregate_metrics(model_results)
                self.timing_results[model_name] = self._aggregate_timing(model_timings)

    def _aggregate_metrics(
        self,
        results: List[Dict[str, float]],
    ) -> Dict[str, Any]:
        """Aggregate metrics across seeds."""
        aggregated = {'num_seeds': len(results)}

        # Get all metric keys
        all_keys = set()
        for r in results:
            all_keys.update(r.keys())

        for key in all_keys:
            values = [r[key] for r in results if key in r]
            if values:
                mean = float(np.mean(values))
                std = float(np.std(values))

                # Confidence interval (95%)
                n = len(values)
                if n > 1:
                    t_critical = stats.t.ppf(0.975, df=n-1)
                    margin = t_critical * std / np.sqrt(n)
                    ci_lower = mean - margin
                    ci_upper = mean + margin
                else:
                    ci_lower = ci_upper = mean

                aggregated[key] = {
                    'mean': mean,
                    'std': std,
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'ci_95': [float(ci_lower), float(ci_upper)],
                    'values': values,
                }

        return aggregated

    def _aggregate_timing(
        self,
        timings: List[Dict[str, float]],
    ) -> Dict[str, Any]:
        """Aggregate timing info across seeds."""
        aggregated = {}

        for key in timings[0].keys():
            values = [t[key] for t in timings]
            aggregated[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
            }

        return aggregated

    def run_statistical_tests(self) -> Dict[str, Any]:
        """
        Run statistical significance tests between models.

        Returns:
            Dictionary of test results
        """
        logger.info("\nRunning statistical tests...")

        tests = {}
        metric = 'test_spearman'  # Primary metric for comparison

        model_names = list(self.results.keys())

        # Pairwise comparisons
        tests['pairwise'] = {}
        for i, model1 in enumerate(model_names):
            for model2 in model_names[i+1:]:
                values1 = self.results[model1].get(metric, {}).get('values', [])
                values2 = self.results[model2].get(metric, {}).get('values', [])

                if len(values1) != len(values2):
                    # Independent t-test
                    t_stat, p_value = stats.ttest_ind(values1, values2)
                    test_type = 'independent'
                else:
                    # Paired t-test
                    t_stat, p_value = stats.ttest_rel(values1, values2)
                    test_type = 'paired'

                # Effect size (Cohen's d)
                pooled_std = np.sqrt((np.std(values1)**2 + np.std(values2)**2) / 2)
                effect_size = (np.mean(values1) - np.mean(values2)) / pooled_std if pooled_std > 0 else 0

                tests['pairwise'][f'{model1}_vs_{model2}'] = {
                    'test_type': test_type,
                    't_statistic': float(t_stat),
                    'p_value': float(p_value),
                    'effect_size': float(effect_size),
                    'significant_0.05': p_value < 0.05,
                    'significant_0.01': p_value < 0.01,
                    'winner': model1 if np.mean(values1) > np.mean(values2) else model2,
                }

        # ANOVA if more than 2 models
        if len(model_names) > 2:
            all_values = [
                self.results[m].get(metric, {}).get('values', [])
                for m in model_names
            ]
            f_stat, p_value = stats.f_oneway(*all_values)

            tests['anova'] = {
                'f_statistic': float(f_stat),
                'p_value': float(p_value),
                'significant': p_value < 0.05,
            }

        return tests

    def generate_latex_table(self) -> str:
        """
        Generate publication-ready LaTeX table.

        Returns:
            LaTeX table string
        """
        lines = []
        lines.append("\\begin{table}[h]")
        lines.append("\\centering")
        lines.append("\\caption{Model Comparison on NAS-Bench-101}")
        lines.append("\\label{tab:model_comparison}")
        lines.append("\\begin{tabular}{lccccc}")
        lines.append("\\toprule")
        lines.append("Model & Params & Spearman $\\rho$ & Kendall $\\tau$ & Pearson $r$ & Time (s) \\\\")
        lines.append("\\midrule")

        for model_name in self.models:
            if model_name not in self.results:
                continue

            res = self.results[model_name]
            timing = self.timing_results.get(model_name, {})

            params = timing.get('num_parameters', {}).get('mean', 0)
            spearman = res.get('test_spearman', {})
            kendall = res.get('test_kendall_tau', {})
            pearson = res.get('test_pearson', {})
            train_time = timing.get('training_time', {}).get('mean', 0)

            lines.append(
                f"{model_name.upper()} & "
                f"{int(params):,} & "
                f"${spearman.get('mean', 0):.4f} \\pm {spearman.get('std', 0):.4f}$ & "
                f"${kendall.get('mean', 0):.4f} \\pm {kendall.get('std', 0):.4f}$ & "
                f"${pearson.get('mean', 0):.4f} \\pm {pearson.get('std', 0):.4f}$ & "
                f"{train_time:.0f} \\\\"
            )

        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")

        return "\n".join(lines)

    def generate_report(self) -> str:
        """
        Generate comprehensive comparison report.

        Returns:
            Report string
        """
        lines = []
        lines.append("\n" + "="*80)
        lines.append("MODEL COMPARISON REPORT")
        lines.append("="*80)
        lines.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Device: {self.device}")
        lines.append(f"Seeds per model: {self.num_seeds}")

        # Configuration
        lines.append("\n" + "-"*40)
        lines.append("Configuration:")
        lines.append("-"*40)
        for key, value in self.config.items():
            lines.append(f"  {key}: {value}")

        # Main results table
        lines.append("\n" + "-"*40)
        lines.append("PERFORMANCE METRICS")
        lines.append("-"*40)

        header = f"{'Model':<10} | {'Spearman':<18} | {'Kendall':<18} | {'Pearson':<18} | {'Params':<10}"
        lines.append(header)
        lines.append("-" * len(header))

        for model_name in self.models:
            if model_name not in self.results:
                continue

            res = self.results[model_name]
            timing = self.timing_results.get(model_name, {})

            sp = res.get('test_spearman', {})
            kd = res.get('test_kendall_tau', {})
            pr = res.get('test_pearson', {})
            params = timing.get('num_parameters', {}).get('mean', 0)

            lines.append(
                f"{model_name.upper():<10} | "
                f"{sp.get('mean', 0):.4f} ± {sp.get('std', 0):.4f}    | "
                f"{kd.get('mean', 0):.4f} ± {kd.get('std', 0):.4f}    | "
                f"{pr.get('mean', 0):.4f} ± {pr.get('std', 0):.4f}    | "
                f"{int(params):,}"
            )

        # Timing results
        lines.append("\n" + "-"*40)
        lines.append("COMPUTATIONAL EFFICIENCY")
        lines.append("-"*40)

        header = f"{'Model':<10} | {'Train Time (s)':<18} | {'Inference (ms)':<18} | {'Epochs':<10}"
        lines.append(header)
        lines.append("-" * len(header))

        for model_name in self.models:
            if model_name not in self.timing_results:
                continue

            timing = self.timing_results[model_name]

            train_time = timing.get('training_time', {}).get('mean', 0)
            inf_time = timing.get('inference_time_mean', {}).get('mean', 0) * 1000
            epochs = timing.get('epochs_trained', {}).get('mean', 0)

            lines.append(
                f"{model_name.upper():<10} | "
                f"{train_time:>12.1f}      | "
                f"{inf_time:>12.2f}      | "
                f"{int(epochs):<10}"
            )

        # Statistical tests
        stat_tests = self.run_statistical_tests()

        lines.append("\n" + "-"*40)
        lines.append("STATISTICAL SIGNIFICANCE TESTS")
        lines.append("-"*40)

        for comparison, result in stat_tests.get('pairwise', {}).items():
            sig = "**" if result['significant_0.01'] else ("*" if result['significant_0.05'] else "")
            lines.append(
                f"{comparison}: p={result['p_value']:.4f} {sig}, "
                f"effect_size={result['effect_size']:.3f}, winner={result['winner']}"
            )

        if 'anova' in stat_tests:
            anova = stat_tests['anova']
            sig = "*" if anova['significant'] else ""
            lines.append(f"\nANOVA: F={anova['f_statistic']:.4f}, p={anova['p_value']:.4f} {sig}")

        # Recommendations
        lines.append("\n" + "-"*40)
        lines.append("RECOMMENDATIONS")
        lines.append("-"*40)

        # Find best model
        best_model = max(
            self.models,
            key=lambda m: self.results.get(m, {}).get('test_spearman', {}).get('mean', 0)
        )
        best_spearman = self.results.get(best_model, {}).get('test_spearman', {}).get('mean', 0)

        lines.append(f"Best performing model: {best_model.upper()} (Spearman = {best_spearman:.4f})")

        # Find fastest
        fastest = min(
            self.models,
            key=lambda m: self.timing_results.get(m, {}).get('training_time', {}).get('mean', float('inf'))
        )
        lines.append(f"Fastest training: {fastest.upper()}")

        lines.append("\n" + "="*80)
        lines.append("END OF REPORT")
        lines.append("="*80)

        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Compare GNN models for NAS performance prediction',
    )

    parser.add_argument(
        '--models', type=str, default='gin,gat,gcn',
        help='Models to compare (comma-separated)'
    )
    parser.add_argument(
        '--seeds', type=int, default=5,
        help='Number of random seeds'
    )
    parser.add_argument(
        '--data_path', type=str,
        default=NASBench101.DEFAULT_DATA_PATH,
        help='Path to NAS-Bench-101 data'
    )
    parser.add_argument(
        '--output_dir', type=str,
        default='experiments/nasbench101/model_comparison',
        help='Output directory'
    )
    parser.add_argument(
        '--epochs', type=int, default=100,
        help='Training epochs'
    )
    parser.add_argument(
        '--device', type=str, default='auto',
        help='Device to use'
    )

    args = parser.parse_args()

    # Setup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(output_dir)

    logger.info("Starting Model Comparison")

    # Parse models
    models = [m.strip() for m in args.models.split(',')]

    # Configuration
    config = {
        'epochs': args.epochs,
        'batch_size': 64,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'patience': 15,
        'hidden_dim': 128,
        'num_layers': 5,
        'dropout': 0.1,
        'pooling': 'mean',
    }

    # Run comparison
    comparison = ModelComparison(
        models=models,
        data_path=args.data_path,
        output_dir=output_dir,
        device=args.device,
        num_seeds=args.seeds,
        config=config,
    )

    comparison.run_comparison()

    # Save results
    with open(output_dir / 'comparison_results.json', 'w') as f:
        json.dump({
            'results': comparison.results,
            'timing': comparison.timing_results,
        }, f, indent=2)

    # Generate and save report
    report = comparison.generate_report()
    print(report)

    with open(output_dir / 'comparison_report.txt', 'w') as f:
        f.write(report)

    # Generate LaTeX table
    latex = comparison.generate_latex_table()
    with open(output_dir / 'comparison_table.tex', 'w') as f:
        f.write(latex)

    # Run and save statistical tests
    stat_tests = comparison.run_statistical_tests()
    with open(output_dir / 'statistical_tests.json', 'w') as f:
        json.dump(stat_tests, f, indent=2)

    logger.info(f"\nResults saved to: {output_dir}")
    logger.info("Model comparison complete!")


if __name__ == '__main__':
    main()
