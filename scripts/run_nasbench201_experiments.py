#!/usr/bin/env python3
"""
Run complete NAS-Bench-201 experiments across all models and datasets.

This script trains GIN, GAT, and GCN models on CIFAR-10, CIFAR-100, and ImageNet-16
datasets from NAS-Bench-201, then compiles a comparison report.

Usage:
    python scripts/run_nasbench201_experiments.py
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def run_experiment(model: str, dataset: str, data_path: str, output_dir: str) -> Dict[str, Any]:
    """Run a single training experiment."""
    print(f"\n{'='*60}")
    print(f"Training {model.upper()} on NAS-Bench-201 ({dataset})")
    print(f"{'='*60}\n")

    cmd = [
        sys.executable,
        "scripts/train_nasbench201.py",
        "--model", model,
        "--dataset", dataset,
        "--data_path", data_path,
        "--output_dir", output_dir,
        "--epochs", "100",
        "--batch_size", "64",
        "--hidden_dim", "128",
        "--num_layers", "5",
        "--patience", "15",
    ]

    env = os.environ.copy()
    env["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

    result = subprocess.run(
        cmd,
        cwd=str(Path(__file__).parent.parent),
        env=env,
        capture_output=False,
    )

    # Load results if successful
    results_path = Path(output_dir) / "results" / f"training_results_{dataset}.json"
    if results_path.exists():
        with open(results_path, 'r') as f:
            return json.load(f)

    return {"error": f"Training failed with return code {result.returncode}"}


def compile_results(output_dir: str, models: List[str], datasets: List[str]) -> Dict[str, Any]:
    """Compile all results into a comparison report."""
    results = {
        "timestamp": datetime.now().isoformat(),
        "benchmark": "NAS-Bench-201",
        "experiments": {},
        "summary": {
            "by_model": {},
            "by_dataset": {},
        }
    }

    for model in models:
        model_dir = Path(output_dir) / model
        results["experiments"][model] = {}

        for dataset in datasets:
            results_path = model_dir / "results" / f"training_results_{dataset}.json"
            if results_path.exists():
                with open(results_path, 'r') as f:
                    exp_results = json.load(f)
                    results["experiments"][model][dataset] = exp_results.get("metrics", {})
            else:
                results["experiments"][model][dataset] = {"error": "Results not found"}

    # Compute summaries
    for model in models:
        spearman_values = []
        for dataset in datasets:
            metrics = results["experiments"].get(model, {}).get(dataset, {})
            if "spearman" in metrics:
                spearman_values.append(metrics["spearman"])

        if spearman_values:
            results["summary"]["by_model"][model] = {
                "mean_spearman": sum(spearman_values) / len(spearman_values),
                "datasets_completed": len(spearman_values),
            }

    for dataset in datasets:
        spearman_values = []
        for model in models:
            metrics = results["experiments"].get(model, {}).get(dataset, {})
            if "spearman" in metrics:
                spearman_values.append(metrics["spearman"])

        if spearman_values:
            results["summary"]["by_dataset"][dataset] = {
                "mean_spearman": sum(spearman_values) / len(spearman_values),
                "models_completed": len(spearman_values),
            }

    return results


def print_results_table(results: Dict[str, Any], models: List[str], datasets: List[str]):
    """Print a formatted results table."""
    print("\n" + "="*80)
    print("NAS-BENCH-201 EXPERIMENT RESULTS")
    print("="*80)

    # Header
    header = f"{'Model':<10}"
    for dataset in datasets:
        header += f"{dataset:>15}"
    header += f"{'Mean':>15}"
    print(header)
    print("-"*80)

    # Results rows
    for model in models:
        row = f"{model.upper():<10}"
        spearman_values = []

        for dataset in datasets:
            metrics = results["experiments"].get(model, {}).get(dataset, {})
            if "spearman" in metrics:
                spearman = metrics["spearman"]
                spearman_values.append(spearman)
                row += f"{spearman:>15.4f}"
            else:
                row += f"{'N/A':>15}"

        if spearman_values:
            mean_spearman = sum(spearman_values) / len(spearman_values)
            row += f"{mean_spearman:>15.4f}"
        else:
            row += f"{'N/A':>15}"

        print(row)

    print("-"*80)

    # Dataset averages
    row = f"{'Mean':<10}"
    for dataset in datasets:
        spearman_values = []
        for model in models:
            metrics = results["experiments"].get(model, {}).get(dataset, {})
            if "spearman" in metrics:
                spearman_values.append(metrics["spearman"])

        if spearman_values:
            mean = sum(spearman_values) / len(spearman_values)
            row += f"{mean:>15.4f}"
        else:
            row += f"{'N/A':>15}"

    print(row)
    print("="*80)


def main():
    # Configuration
    models = ["gin", "gat", "gcn"]
    datasets = ["cifar10", "cifar100", "ImageNet16-120"]
    data_path = "data/raw/NATS-tss-v1_0-3ffb9-simple.tar"
    base_output_dir = "experiments/nasbench201"

    print("="*60)
    print("NAS-Bench-201 Complete Experiment Suite")
    print("="*60)
    print(f"Models: {', '.join(m.upper() for m in models)}")
    print(f"Datasets: {', '.join(datasets)}")
    print(f"Total experiments: {len(models) * len(datasets)}")
    print("="*60)

    # Run all experiments
    all_results = {}
    for model in models:
        all_results[model] = {}
        model_output_dir = f"{base_output_dir}/{model}"

        for dataset in datasets:
            print(f"\n[{len(all_results[model]) + 1 + (models.index(model) * len(datasets))}/{len(models) * len(datasets)}] "
                  f"Running {model.upper()} on {dataset}...")

            result = run_experiment(model, dataset, data_path, model_output_dir)
            all_results[model][dataset] = result

            if "metrics" in result:
                print(f"  Spearman: {result['metrics']['spearman']:.4f}")
                print(f"  Kendall:  {result['metrics']['kendall_tau']:.4f}")

    # Compile and save final results
    final_results = compile_results(base_output_dir, models, datasets)

    results_path = Path(base_output_dir) / "complete_results.json"
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=2)

    print(f"\nSaved complete results to {results_path}")

    # Print summary table
    print_results_table(final_results, models, datasets)


if __name__ == "__main__":
    main()
