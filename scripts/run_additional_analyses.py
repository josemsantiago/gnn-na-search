#!/usr/bin/env python3
"""
FORGE -- Additional Analyses.

Post-hoc analyses that consume saved experiment results and produce
publication-ready figures and tables. Run AFTER main experiments complete.

Analyses
--------
1. Training Time Comparison
   Wall-clock time per model type at each training size.

2. Scaling Analysis
   KT vs model parameter count (compare model complexity to performance).

3. Qualitative Analysis
   Concrete examples of architectures correctly/incorrectly ranked,
   error distribution, and per-operation-type performance.

4. Feature Importance / FOI Gate Analysis
   Extract learned operation-pair gate weights from trained FOIPredictor.
   Produces a 5x5 heatmap of which operation pairs matter most.

Usage
-----
    python scripts/run_additional_analyses.py --results-dir experiments/publication_XXXXXX
    python scripts/run_additional_analyses.py --results-dir experiments/publication_XXXXXX --analysis timing
    python scripts/run_additional_analyses.py --results-dir experiments/publication_XXXXXX --analysis all

Author: Jose Santiago Echevarria
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import kendalltau

# Matplotlib backend before importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
sns.set_context('paper', font_scale=1.2)
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.size': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
})

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gnn_nas.models.foi_predictor import FOIPredictor, FOILayer
from gnn_nas.models.gin import GINPredictor
from gnn_nas.models.gat import GATPredictor
from gnn_nas.models.gcn import GCNPredictor
from gnn_nas.evaluation.baselines import (
    RandomForestBaseline,
    XGBoostBaseline,
    MLPBaseline,
)
from gnn_nas.evaluation.figures import _save_figure
from gnn_nas.training.metrics import compute_metrics
from gnn_nas.training.losses import HingeRankingLoss
from gnn_nas.utils.device import get_device, set_seed

# Reuse data loading and training utilities from main experiment script
from scripts.run_experiments import (
    load_nb101_graphs,
    make_op_only,
    z_normalize_targets,
    extract_targets,
    split_data,
    train_gnn_model,
    evaluate_gnn_model,
    create_gnn_model,
    create_baseline,
    evaluate_baseline_model,
    load_results,
    save_results,
    _json_default,
    GATES_FRACTIONS,
    GATES_LABELS,
    MAX_EPOCHS,
    LR,
    WEIGHT_DECAY,
    BATCH_SIZE,
)

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

NB101_OPS = ['input', 'conv1x1-bn-relu', 'conv3x3-bn-relu', 'maxpool3x3', 'output']
NB101_OP_SHORT = ['input', 'conv1x1', 'conv3x3', 'maxpool', 'output']


def setup_logging(log_dir: str) -> logging.Logger:
    """Configure logging to both file and stdout."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "additional_analyses.log")

    logger = logging.getLogger("foi_additional_analyses")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_file, mode="a")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(ch)

    return logger


# ===================================================================
# Analysis 1: Training Time Comparison
# ===================================================================

def run_timing_analysis(
    output_dir: str,
    seeds: int = 5,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Measure wall-clock training time for each model type.

    Trains each model at 2 representative sizes with a few seeds and records
    the elapsed time. Produces a grouped bar chart and LaTeX table.

    Args:
        output_dir: Directory for saving results and figures.
        seeds: Number of seeds for timing (5 is enough for mean/std).
        logger: Logger instance.

    Returns:
        Timing results dictionary.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("ANALYSIS 1: Training Time Comparison")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_timing.json")
    results = load_results(results_path)

    # Use 2 representative sizes: small (0.5%) and medium (1%)
    fractions = [0.005, 0.01]
    gnn_models = ["AFOI_VN", "GIN", "GAT", "GCN"]
    baseline_models = ["RF", "XGBoost", "MLP_BL"]
    all_models = gnn_models + baseline_models

    graphs = load_nb101_graphs(logger=log)
    n_pool = len(graphs)

    for frac in fractions:
        train_size = max(10, int(n_pool * frac))
        log.info(f"\n--- Timing at {frac*100:.1f}% (N={train_size}) ---")

        for model_name in all_models:
            for seed in range(seeds):
                key = f"{model_name}__size{train_size}__seed{seed}"
                if key in results:
                    continue

                set_seed(seed)
                train_g, val_g, test_g = split_data(graphs, train_size, seed)

                try:
                    t0 = time.time()

                    if model_name in gnn_models:
                        train_op = make_op_only(train_g)
                        val_op = make_op_only(val_g)
                        test_op = make_op_only(test_g)
                        train_n, val_n, test_n, mu, sigma = z_normalize_targets(
                            train_op, val_op, test_op
                        )
                        input_dim = train_n[0].x.shape[1]
                        model = create_gnn_model(model_name, input_dim, device)
                        loss_fn = HingeRankingLoss(margin=0.1)
                        model = train_gnn_model(
                            model, train_n, val_n, device, loss_fn,
                        )
                        del model
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        train_targets = extract_targets(train_g)
                        test_targets = extract_targets(test_g)
                        baseline = create_baseline(model_name, seed)
                        baseline.fit_and_evaluate(
                            train_g, train_targets, test_g, test_targets
                        )

                    elapsed = time.time() - t0

                    results[key] = {
                        "model": model_name,
                        "train_size": train_size,
                        "fraction": frac,
                        "seed": seed,
                        "wall_clock_seconds": elapsed,
                    }
                    log.info(f"  {model_name} seed={seed}: {elapsed:.1f}s")

                except Exception as e:
                    log.warning(f"FAILED {key}: {e}")
                    results[key] = {
                        "model": model_name,
                        "train_size": train_size,
                        "fraction": frac,
                        "seed": seed,
                        "error": str(e),
                    }

                save_results(results, results_path)

    # --- Generate figure ---
    _generate_timing_figure(results, output_dir, log)
    _generate_timing_table(results, output_dir, log)

    log.info("Timing analysis complete.")
    return results


def _generate_timing_figure(results: Dict, output_dir: str, log: logging.Logger) -> None:
    """Generate grouped bar chart of training times."""
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Aggregate by (model, size)
    agg = defaultdict(list)
    for val in results.values():
        if "error" in val:
            continue
        agg[(val["model"], val["train_size"])].append(val["wall_clock_seconds"])

    if not agg:
        log.warning("No timing data to plot.")
        return

    sizes = sorted(set(s for _, s in agg.keys()))
    models = ["FORGE", "GIN", "GAT", "GCN", "RF", "XGBoost", "MLP_BL"]
    model_labels = ["FORGE", "GIN", "GAT", "GCN", "RF", "XGBoost", "MLP"]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(sizes))
    width = 0.1
    colors = sns.color_palette("Set2", len(models))

    for i, (model, label) in enumerate(zip(models, model_labels)):
        means = []
        stds = []
        for size in sizes:
            times = agg.get((model, size), [])
            if times:
                means.append(np.mean(times))
                stds.append(np.std(times))
            else:
                means.append(0)
                stds.append(0)

        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=stds,
                      label=label, color=colors[i], edgecolor='black',
                      linewidth=0.5, capsize=2)

    ax.set_xlabel("Training set size")
    ax.set_ylabel("Wall-clock time (seconds)")
    ax.set_title("Training Time Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={s}" for s in sizes])
    ax.legend(ncol=2, loc='upper left')
    ax.set_yscale('log')

    _save_figure(fig, os.path.join(figures_dir, "timing_comparison.pdf"))
    log.info("Saved timing_comparison figure.")


def _generate_timing_table(results: Dict, output_dir: str, log: logging.Logger) -> None:
    """Generate LaTeX table of training times."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    agg = defaultdict(list)
    for val in results.values():
        if "error" in val:
            continue
        agg[(val["model"], val["train_size"])].append(val["wall_clock_seconds"])

    sizes = sorted(set(s for _, s in agg.keys()))
    models = ["FORGE", "GIN", "GAT", "GCN", "RF", "XGBoost", "MLP_BL"]
    model_labels = ["FORGE (ours)", "GIN", "GAT", "GCN", "RF", "XGBoost", "MLP"]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Training wall-clock time (seconds) per model. Mean $\pm$ std over 5 seeds.}",
        r"\label{tab:timing}",
        r"\begin{tabular}{l" + "c" * len(sizes) + "}",
        r"\toprule",
        r"Model & " + " & ".join([f"N={s}" for s in sizes]) + r" \\",
        r"\midrule",
    ]

    for model, label in zip(models, model_labels):
        cells = []
        for size in sizes:
            times = agg.get((model, size), [])
            if times:
                m, s = np.mean(times), np.std(times)
                if m < 1:
                    cells.append(f"${m:.2f} \\pm {s:.2f}$")
                else:
                    cells.append(f"${m:.1f} \\pm {s:.1f}$")
            else:
                cells.append("--")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    path = os.path.join(tables_dir, "timing_comparison.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    log.info(f"Saved timing table: {path}")


# ===================================================================
# Analysis 2: Scaling Analysis
# ===================================================================

def run_scaling_analysis(
    output_dir: str,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Analyze how model size (parameter count) relates to performance.

    Creates models at varying hidden dimensions and compares KT vs parameter
    count. This reveals whether FORGE's advantage comes from architecture
    design or simply having more parameters.

    Args:
        output_dir: Directory for saving results and figures.
        logger: Logger instance.

    Returns:
        Scaling results dictionary.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("ANALYSIS 2: Scaling Analysis (KT vs Model Size)")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_scaling.json")
    results = load_results(results_path)

    graphs = load_nb101_graphs(logger=log)
    n_pool = len(graphs)

    # Fixed training size: 1% (~3811)
    frac = 0.01
    train_size = max(10, int(n_pool * frac))
    seeds = 5

    # Model configurations: vary hidden_dim
    configs = [
        # (name, model_class_args)
        ("FORGE_32", {"model": "FORGE", "hidden_dim": 32, "num_layers": 3}),
        ("FORGE_64", {"model": "FORGE", "hidden_dim": 64, "num_layers": 4}),
        ("FORGE_96", {"model": "FORGE", "hidden_dim": 96, "num_layers": 5}),
        ("FORGE_128", {"model": "FORGE", "hidden_dim": 128, "num_layers": 5}),
        ("FORGE_192", {"model": "FORGE", "hidden_dim": 192, "num_layers": 5}),
        ("GIN_32", {"model": "GIN", "hidden_dim": 32, "num_layers": 3}),
        ("GIN_64", {"model": "GIN", "hidden_dim": 64, "num_layers": 4}),
        ("GIN_128", {"model": "GIN", "hidden_dim": 128, "num_layers": 5}),
        ("GIN_192", {"model": "GIN", "hidden_dim": 192, "num_layers": 5}),
        ("GIN_256", {"model": "GIN", "hidden_dim": 256, "num_layers": 5}),
    ]

    for cfg_name, cfg in configs:
        for seed in range(seeds):
            key = f"{cfg_name}__seed{seed}"
            if key in results:
                continue

            set_seed(seed)
            train_g, val_g, test_g = split_data(graphs, train_size, seed)
            train_op = make_op_only(train_g)
            val_op = make_op_only(val_g)
            test_op = make_op_only(test_g)
            train_n, val_n, test_n, mu, sigma = z_normalize_targets(
                train_op, val_op, test_op
            )
            input_dim = train_n[0].x.shape[1]

            try:
                # Create model with custom size
                if cfg["model"] == "FORGE":
                    model = FOIPredictor(
                        input_dim=input_dim,
                        hidden_dim=cfg["hidden_dim"],
                        op_embed_dim=32,
                        num_layers=cfg["num_layers"],
                        num_ops=5,
                        dropout=0.1,
                    )
                else:  # GIN
                    model = GINPredictor(
                        input_dim=input_dim,
                        hidden_dim=cfg["hidden_dim"],
                        num_layers=cfg["num_layers"],
                        dropout=0.1,
                    )

                n_params = sum(p.numel() for p in model.parameters())

                loss_fn = HingeRankingLoss(margin=0.1)
                model = train_gnn_model(model, train_n, val_n, device, loss_fn)
                metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                results[key] = {
                    "config_name": cfg_name,
                    "base_model": cfg["model"],
                    "hidden_dim": cfg["hidden_dim"],
                    "num_layers": cfg["num_layers"],
                    "n_params": n_params,
                    "seed": seed,
                    "metrics": {k: float(v) for k, v in metrics.items()},
                }
                log.info(
                    f"  {cfg_name} seed={seed}: "
                    f"KT={metrics['kendall_tau']:.3f}, "
                    f"params={n_params:,}"
                )

            except Exception as e:
                log.warning(f"FAILED {key}: {e}")
                results[key] = {"config_name": cfg_name, "seed": seed, "error": str(e)}

            save_results(results, results_path)

    _generate_scaling_figure(results, output_dir, log)
    _generate_scaling_table(results, output_dir, log)

    log.info("Scaling analysis complete.")
    return results


def _generate_scaling_figure(results: Dict, output_dir: str, log: logging.Logger) -> None:
    """Generate KT vs parameter count scatter plot with trend lines."""
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Aggregate by config
    agg = defaultdict(lambda: {"kts": [], "n_params": 0, "base_model": ""})
    for val in results.values():
        if "error" in val:
            continue
        name = val["config_name"]
        agg[name]["kts"].append(val["metrics"]["kendall_tau"])
        agg[name]["n_params"] = val["n_params"]
        agg[name]["base_model"] = val["base_model"]

    if not agg:
        log.warning("No scaling data to plot.")
        return

    fig, ax = plt.subplots(figsize=(7, 5))

    colors = {"FORGE": "#e74c3c", "GIN": "#3498db"}
    markers = {"FORGE": "o", "GIN": "s"}

    for base_model in ["FORGE", "GIN"]:
        params_list = []
        kt_means = []
        kt_stds = []
        for name, data in sorted(agg.items()):
            if data["base_model"] != base_model:
                continue
            params_list.append(data["n_params"])
            kt_means.append(np.mean(data["kts"]))
            kt_stds.append(np.std(data["kts"]))

        if not params_list:
            continue

        params_list = np.array(params_list)
        kt_means = np.array(kt_means)
        kt_stds = np.array(kt_stds)

        ax.errorbar(
            params_list, kt_means, yerr=kt_stds,
            fmt=markers[base_model], color=colors[base_model],
            label=base_model, markersize=8, capsize=3,
            linewidth=1.5, markeredgecolor='black', markeredgewidth=0.5,
        )
        # Trend line
        sort_idx = np.argsort(params_list)
        ax.plot(params_list[sort_idx], kt_means[sort_idx],
                color=colors[base_model], alpha=0.5, linestyle='--')

    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Kendall's τ")
    ax.set_title("Performance vs. Model Size (N=3,811)")
    ax.set_xscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)

    _save_figure(fig, os.path.join(figures_dir, "scaling_analysis.pdf"))
    log.info("Saved scaling_analysis figure.")


def _generate_scaling_table(results: Dict, output_dir: str, log: logging.Logger) -> None:
    """Generate LaTeX table for scaling analysis."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    agg = defaultdict(lambda: {"kts": [], "n_params": 0, "hidden_dim": 0, "num_layers": 0})
    for val in results.values():
        if "error" in val:
            continue
        name = val["config_name"]
        agg[name]["kts"].append(val["metrics"]["kendall_tau"])
        agg[name]["n_params"] = val["n_params"]
        agg[name]["hidden_dim"] = val["hidden_dim"]
        agg[name]["num_layers"] = val["num_layers"]
        agg[name]["base_model"] = val["base_model"]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Scaling analysis: KT vs model size at 1\% training data.}",
        r"\label{tab:scaling}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Model & Config & Params & KT ($\mu \pm \sigma$) \\",
        r"\midrule",
    ]

    for base in ["FORGE", "GIN"]:
        items = [(n, d) for n, d in agg.items() if d.get("base_model") == base]
        items.sort(key=lambda x: x[1]["n_params"])
        for name, data in items:
            kts = data["kts"]
            m, s = np.mean(kts), np.std(kts)
            cfg = f"h={data['hidden_dim']}, L={data['num_layers']}"
            params_str = f"{data['n_params']:,}"
            lines.append(
                f"{base} & {cfg} & {params_str} & ${m:.3f} \\pm {s:.3f}$ \\\\"
            )
        if base == "FORGE":
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    path = os.path.join(tables_dir, "scaling_analysis.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    log.info(f"Saved scaling table: {path}")


# ===================================================================
# Analysis 3: Qualitative Analysis
# ===================================================================

def run_qualitative_analysis(
    output_dir: str,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Qualitative analysis of FORGE predictions.

    Produces:
    - Error distribution histogram
    - Per-operation-type accuracy breakdown
    - Examples of best/worst predictions
    - Ranking accuracy in top/bottom deciles

    Args:
        output_dir: Directory for saving results and figures.
        logger: Logger instance.

    Returns:
        Qualitative analysis results.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("ANALYSIS 3: Qualitative Analysis")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_qualitative.json")

    graphs = load_nb101_graphs(logger=log)
    n_pool = len(graphs)

    # Train FORGE at 1% with seed=0 for analysis
    frac = 0.01
    train_size = max(10, int(n_pool * frac))
    set_seed(0)
    train_g, val_g, test_g = split_data(graphs, train_size, 0)

    train_op = make_op_only(train_g)
    val_op = make_op_only(val_g)
    test_op = make_op_only(test_g)
    train_n, val_n, test_n, mu, sigma = z_normalize_targets(
        train_op, val_op, test_op
    )

    input_dim = train_n[0].x.shape[1]
    model = FOIPredictor(
        input_dim=input_dim, hidden_dim=96, op_embed_dim=32,
        num_layers=5, num_ops=5, dropout=0.1,
    )
    loss_fn = HingeRankingLoss(margin=0.1)
    model = train_gnn_model(model, train_n, val_n, device, loss_fn)

    # Get predictions on full test set
    from torch_geometric.loader import DataLoader
    loader = DataLoader(test_n, batch_size=256, shuffle=False)
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            preds = model(batch).squeeze(-1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(batch.y.squeeze(-1).cpu().numpy())

    preds = np.concatenate(all_preds) * sigma + mu
    targets = np.concatenate(all_targets) * sigma + mu

    errors = preds - targets
    abs_errors = np.abs(errors)
    kt, _ = kendalltau(preds, targets)

    log.info(f"Test KT: {kt:.3f}")
    log.info(f"Mean abs error: {np.mean(abs_errors):.4f}")
    log.info(f"Median abs error: {np.median(abs_errors):.4f}")

    # Per-decile ranking accuracy
    n_test = len(targets)
    true_ranks = np.argsort(np.argsort(-targets))  # descending rank
    pred_ranks = np.argsort(np.argsort(-preds))

    decile_results = {}
    for d in range(10):
        lo = int(d * n_test / 10)
        hi = int((d + 1) * n_test / 10)
        true_in_decile = set(np.where((true_ranks >= lo) & (true_ranks < hi))[0])
        pred_in_decile = set(np.where((pred_ranks >= lo) & (pred_ranks < hi))[0])
        overlap = len(true_in_decile & pred_in_decile)
        precision = overlap / len(pred_in_decile) if pred_in_decile else 0
        decile_results[f"decile_{d+1}"] = {
            "precision": precision,
            "true_count": len(true_in_decile),
            "pred_count": len(pred_in_decile),
            "overlap": overlap,
        }
        log.info(f"  Decile {d+1}: precision={precision:.3f}")

    # Per-operation frequency analysis
    op_stats = defaultdict(lambda: {"errors": [], "count": 0})
    for i, g in enumerate(test_g):
        # Decode op types from one-hot
        op_indices = g.x[:, :5].argmax(dim=1).tolist()
        for op_idx in op_indices:
            if op_idx < len(NB101_OP_SHORT):
                op_name = NB101_OP_SHORT[op_idx]
                op_stats[op_name]["errors"].append(abs_errors[i])
                op_stats[op_name]["count"] += 1

    op_summary = {}
    for op, data in op_stats.items():
        op_summary[op] = {
            "mean_abs_error": float(np.mean(data["errors"])),
            "count": data["count"],
        }

    # Best and worst predictions (top-5 each)
    sorted_by_error = np.argsort(abs_errors)
    best_5 = sorted_by_error[:5].tolist()
    worst_5 = sorted_by_error[-5:][::-1].tolist()

    best_examples = [
        {"idx": int(i), "pred": float(preds[i]), "true": float(targets[i]),
         "error": float(abs_errors[i])}
        for i in best_5
    ]
    worst_examples = [
        {"idx": int(i), "pred": float(preds[i]), "true": float(targets[i]),
         "error": float(abs_errors[i])}
        for i in worst_5
    ]

    results = {
        "kendall_tau": float(kt),
        "mean_abs_error": float(np.mean(abs_errors)),
        "median_abs_error": float(np.median(abs_errors)),
        "std_error": float(np.std(errors)),
        "decile_analysis": decile_results,
        "per_operation": op_summary,
        "best_predictions": best_examples,
        "worst_predictions": worst_examples,
        "n_test": n_test,
    }

    save_results(results, results_path)

    # Generate figures
    _generate_error_distribution(errors, output_dir, log)
    _generate_decile_figure(decile_results, output_dir, log)
    _generate_scatter_with_density(preds, targets, output_dir, log)

    del model
    log.info("Qualitative analysis complete.")
    return results


def _generate_error_distribution(errors: np.ndarray, output_dir: str, log: logging.Logger) -> None:
    """Histogram of prediction errors."""
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Signed errors
    axes[0].hist(errors, bins=80, color='#3498db', edgecolor='black',
                 linewidth=0.3, alpha=0.8)
    axes[0].axvline(x=0, color='red', linestyle='--', linewidth=1)
    axes[0].set_xlabel("Prediction error (pred - true)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Error Distribution")

    # Absolute errors
    axes[1].hist(np.abs(errors), bins=80, color='#e74c3c', edgecolor='black',
                 linewidth=0.3, alpha=0.8)
    axes[1].axvline(x=np.median(np.abs(errors)), color='blue', linestyle='--',
                    linewidth=1, label=f"Median={np.median(np.abs(errors)):.4f}")
    axes[1].set_xlabel("|Prediction error|")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Absolute Error Distribution")
    axes[1].legend()

    plt.tight_layout()
    _save_figure(fig, os.path.join(figures_dir, "error_distribution.pdf"))
    log.info("Saved error_distribution figure.")


def _generate_decile_figure(decile_results: Dict, output_dir: str, log: logging.Logger) -> None:
    """Bar chart of per-decile ranking precision."""
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    deciles = list(range(1, 11))
    precisions = [decile_results[f"decile_{d}"]["precision"] for d in deciles]

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ['#e74c3c' if d <= 2 or d >= 9 else '#3498db' for d in deciles]
    bars = ax.bar(deciles, precisions, color=colors, edgecolor='black', linewidth=0.5)

    ax.set_xlabel("Performance Decile (1=best, 10=worst)")
    ax.set_ylabel("Ranking Precision")
    ax.set_title("Per-Decile Ranking Accuracy")
    ax.set_xticks(deciles)
    ax.axhline(y=0.1, color='gray', linestyle=':', label="Random baseline")
    ax.legend()

    _save_figure(fig, os.path.join(figures_dir, "decile_precision.pdf"))
    log.info("Saved decile_precision figure.")


def _generate_scatter_with_density(
    preds: np.ndarray, targets: np.ndarray,
    output_dir: str, log: logging.Logger,
) -> None:
    """Prediction vs true accuracy scatter plot with density coloring."""
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))

    # Use hexbin for density
    hb = ax.hexbin(targets, preds, gridsize=60, cmap='YlOrRd',
                   mincnt=1, linewidths=0.2)
    cb = fig.colorbar(hb, ax=ax, label="Count")

    # Perfect prediction line
    lims = [min(targets.min(), preds.min()), max(targets.max(), preds.max())]
    ax.plot(lims, lims, 'k--', linewidth=1, label="Perfect prediction")

    kt, _ = kendalltau(preds, targets)
    ax.set_xlabel("True Accuracy")
    ax.set_ylabel("Predicted Accuracy")
    ax.set_title(f"FORGE Predictions (KT={kt:.3f})")
    ax.legend(loc='upper left')
    ax.set_aspect('equal')

    _save_figure(fig, os.path.join(figures_dir, "prediction_scatter_density.pdf"))
    log.info("Saved prediction_scatter_density figure.")


# ===================================================================
# Analysis 4: FOI Gate / Feature Importance Analysis
# ===================================================================

def run_foi_analysis(
    output_dir: str,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Extract and visualize FOI operation-pair gate weights.

    Trains an FORGE model, then probes the gate function with all 25
    operation pairs to build a 5x5 interaction heatmap showing which
    operation pairs produce the strongest/weakest gating signals.

    This is the key interpretability result: it answers "which operation
    pairs does FORGE think matter most?"

    Args:
        output_dir: Directory for saving results and figures.
        logger: Logger instance.

    Returns:
        FOI analysis results.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("ANALYSIS 4: FOI Gate / Feature Importance")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_foi_analysis.json")

    graphs = load_nb101_graphs(logger=log)
    n_pool = len(graphs)

    # Train 3 models at 1% for robust gate estimates
    frac = 0.01
    train_size = max(10, int(n_pool * frac))
    n_models = 3

    all_gate_matrices = []  # Per-layer, per-model gate matrices

    for seed in range(n_models):
        log.info(f"\nTraining model {seed+1}/{n_models}...")
        set_seed(seed)
        train_g, val_g, test_g = split_data(graphs, train_size, seed)

        train_op = make_op_only(train_g)
        val_op = make_op_only(val_g)
        test_op = make_op_only(test_g)
        train_n, val_n, test_n, mu, sigma = z_normalize_targets(
            train_op, val_op, test_op
        )

        input_dim = train_n[0].x.shape[1]
        model = FOIPredictor(
            input_dim=input_dim, hidden_dim=96, op_embed_dim=32,
            num_layers=5, num_ops=5, dropout=0.1,
        ).to(device)

        loss_fn = HingeRankingLoss(margin=0.1)
        model = train_gnn_model(model, train_n, val_n, device, loss_fn)
        model.eval()

        # Probe each FOI layer with all 25 op pairs
        model_gates = {"fwd": [], "rev": []}

        for direction, layers in [("fwd", model.fwd_layers), ("rev", model.rev_layers)]:
            for layer_idx, layer in enumerate(layers):
                gate_matrix = np.zeros((5, 5))

                with torch.no_grad():
                    for src_op in range(5):
                        for dst_op in range(5):
                            src_emb = layer.op_emb(
                                torch.tensor([src_op], device=device)
                            )
                            dst_emb = layer.op_emb(
                                torch.tensor([dst_op], device=device)
                            )
                            pair_input = torch.cat([src_emb, dst_emb], dim=-1)
                            gate = layer.pair_gate(pair_input)
                            # Mean gate value across hidden dimensions
                            gate_matrix[src_op, dst_op] = gate.mean().item()

                model_gates[direction].append(gate_matrix)

        all_gate_matrices.append(model_gates)
        del model

    # Average across models
    n_layers = len(all_gate_matrices[0]["fwd"])
    avg_fwd = [
        np.mean([m["fwd"][l] for m in all_gate_matrices], axis=0)
        for l in range(n_layers)
    ]
    avg_rev = [
        np.mean([m["rev"][l] for m in all_gate_matrices], axis=0)
        for l in range(n_layers)
    ]

    # Overall mean across all layers and directions
    all_matrices = avg_fwd + avg_rev
    overall_gate = np.mean(all_matrices, axis=0)

    # Self-loop gate analysis
    self_gate_values = {}
    model = FOIPredictor(
        input_dim=5, hidden_dim=96, op_embed_dim=32,
        num_layers=5, num_ops=5, dropout=0.1,
    ).to(device)
    # Retrain once more for self-gate
    set_seed(0)
    train_g, val_g, test_g = split_data(graphs, train_size, 0)
    train_op = make_op_only(train_g)
    val_op = make_op_only(val_g)
    test_op = make_op_only(test_g)
    train_n, val_n, test_n, mu, sigma = z_normalize_targets(train_op, val_op, test_op)
    loss_fn = HingeRankingLoss(margin=0.1)
    model = train_gnn_model(model, train_n, val_n, device, loss_fn)
    model.eval()

    for direction, layers in [("fwd", model.fwd_layers), ("rev", model.rev_layers)]:
        for layer_idx, layer in enumerate(layers):
            for op in range(5):
                with torch.no_grad():
                    emb = layer.op_emb(torch.tensor([op], device=device))
                    sg = layer.self_gate(emb).mean().item()
                    key = f"{direction}_L{layer_idx}_{NB101_OP_SHORT[op]}"
                    self_gate_values[key] = sg

    del model

    results = {
        "overall_gate_matrix": overall_gate.tolist(),
        "per_layer_fwd": [m.tolist() for m in avg_fwd],
        "per_layer_rev": [m.tolist() for m in avg_rev],
        "self_gate_values": self_gate_values,
        "op_names": NB101_OP_SHORT,
        "n_models_averaged": n_models,
    }

    save_results(results, results_path)

    # Generate figures
    _generate_gate_heatmap(overall_gate, output_dir, log)
    _generate_per_layer_heatmaps(avg_fwd, avg_rev, output_dir, log)
    _generate_self_gate_figure(self_gate_values, output_dir, log)

    log.info("FOI gate analysis complete.")
    return results


def _generate_gate_heatmap(
    gate_matrix: np.ndarray,
    output_dir: str,
    log: logging.Logger,
) -> None:
    """Generate the main 5x5 operation pair interaction heatmap."""
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    im = ax.imshow(gate_matrix, cmap='RdYlGn', aspect='auto',
                   vmin=0.3, vmax=0.7)
    cb = fig.colorbar(im, ax=ax, label="Mean gate activation")

    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(NB101_OP_SHORT, rotation=45, ha='right')
    ax.set_yticklabels(NB101_OP_SHORT)
    ax.set_xlabel("Destination operation")
    ax.set_ylabel("Source operation")
    ax.set_title("FOI Operation Pair Interaction Strength")

    # Annotate cells
    for i in range(5):
        for j in range(5):
            val = gate_matrix[i, j]
            color = 'white' if val < 0.4 or val > 0.65 else 'black'
            ax.text(j, i, f"{val:.3f}", ha='center', va='center',
                    color=color, fontsize=10, fontweight='bold')

    plt.tight_layout()
    _save_figure(fig, os.path.join(figures_dir, "foi_gate_heatmap.pdf"))
    log.info("Saved foi_gate_heatmap figure.")


def _generate_per_layer_heatmaps(
    fwd_gates: List[np.ndarray],
    rev_gates: List[np.ndarray],
    output_dir: str,
    log: logging.Logger,
) -> None:
    """Generate per-layer gate heatmaps (forward and reverse)."""
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    n_layers = len(fwd_gates)
    # Show first, middle, and last layer for each direction
    layers_to_show = [0, n_layers // 2, n_layers - 1]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    for row, (direction, gates, label) in enumerate([
        (0, fwd_gates, "Forward"),
        (1, rev_gates, "Reverse"),
    ]):
        for col, l_idx in enumerate(layers_to_show):
            ax = axes[row, col]
            im = ax.imshow(gates[l_idx], cmap='RdYlGn', aspect='auto',
                           vmin=0.3, vmax=0.7)
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(NB101_OP_SHORT, rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(NB101_OP_SHORT, fontsize=8)
            ax.set_title(f"{label} Layer {l_idx+1}", fontsize=11)

            for i in range(5):
                for j in range(5):
                    val = gates[l_idx][i, j]
                    color = 'white' if val < 0.4 or val > 0.65 else 'black'
                    ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                            color=color, fontsize=8)

    fig.suptitle("FOI Gate Activations by Layer and Direction", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.colorbar(im, ax=axes, label="Gate activation", shrink=0.8)

    _save_figure(fig, os.path.join(figures_dir, "foi_per_layer_gates.pdf"))
    log.info("Saved foi_per_layer_gates figure.")


def _generate_self_gate_figure(
    self_gate_values: Dict[str, float],
    output_dir: str,
    log: logging.Logger,
) -> None:
    """Generate self-gate analysis figure."""
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Aggregate by operation across all layers
    op_avg = defaultdict(list)
    for key, val in self_gate_values.items():
        # key format: fwd_L0_conv3x3
        parts = key.split("_", 2)
        op_name = parts[2]
        op_avg[op_name].append(val)

    ops = NB101_OP_SHORT
    means = [np.mean(op_avg.get(op, [0])) for op in ops]
    stds = [np.std(op_avg.get(op, [0])) for op in ops]

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = sns.color_palette("Set2", 5)
    bars = ax.bar(ops, means, yerr=stds, color=colors, edgecolor='black',
                  linewidth=0.5, capsize=3)

    ax.set_xlabel("Operation type")
    ax.set_ylabel("Mean self-gate activation")
    ax.set_title("Self-Loop Gate Strength by Operation")
    ax.set_xticklabels(ops, rotation=30, ha='right')

    _save_figure(fig, os.path.join(figures_dir, "foi_self_gates.pdf"))
    log.info("Saved foi_self_gates figure.")


# ===================================================================
# Main
# ===================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FORGE -- Additional Analyses",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_additional_analyses.py --results-dir experiments/publication_XXXXXX
  python scripts/run_additional_analyses.py --results-dir experiments/publication_XXXXXX --analysis timing
  python scripts/run_additional_analyses.py --results-dir experiments/publication_XXXXXX --analysis foi
  python scripts/run_additional_analyses.py --results-dir experiments/publication_XXXXXX --analysis all
        """,
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        required=True,
        help="Path to experiment results directory.",
    )
    parser.add_argument(
        "--analysis",
        type=str,
        choices=["timing", "scaling", "qualitative", "foi", "all"],
        default="all",
        help="Which analysis to run (default: all).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.results_dir

    if not os.path.isdir(output_dir):
        print(f"Error: results directory not found: {output_dir}")
        sys.exit(1)

    log = setup_logging(output_dir)
    log.info("FORGE Additional Analyses")
    log.info(f"  Analysis:    {args.analysis}")
    log.info(f"  Results dir: {output_dir}")
    log.info(f"  Device:      {get_device('auto')}")
    log.info(f"  Timestamp:   {datetime.now().isoformat()}")
    log.info("")

    t0 = time.time()

    analyses = []
    if args.analysis == "all":
        analyses = ["timing", "scaling", "qualitative", "foi"]
    else:
        analyses = [args.analysis]

    for analysis in analyses:
        a_t0 = time.time()

        if analysis == "timing":
            run_timing_analysis(output_dir, seeds=5, logger=log)
        elif analysis == "scaling":
            run_scaling_analysis(output_dir, logger=log)
        elif analysis == "qualitative":
            run_qualitative_analysis(output_dir, logger=log)
        elif analysis == "foi":
            run_foi_analysis(output_dir, logger=log)

        elapsed = time.time() - a_t0
        log.info(f"Analysis '{analysis}' completed in {elapsed/60:.1f} minutes.\n")

    total = time.time() - t0
    log.info(f"All analyses done. Total time: {total/60:.1f} minutes.")
    log.info(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
