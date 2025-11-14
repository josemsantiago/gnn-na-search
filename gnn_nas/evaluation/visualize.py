"""
Visualization utilities for GNN-NAS.

Provides functions for visualizing training progress, predictions,
search results, and architecture distributions.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Any
import pandas as pd
from pathlib import Path


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12


def plot_training_history(
    train_history: Dict[str, List[float]],
    val_history: Dict[str, List[float]],
    metrics: List[str] = None,
    save_path: Optional[str] = None
):
    """
    Plot training and validation metrics over epochs.

    Args:
        train_history: Dictionary of training metrics
        val_history: Dictionary of validation metrics
        metrics: List of metrics to plot (if None, plot all)
        save_path: Optional path to save figure
    """
    if metrics is None:
        # Find common metrics
        metrics = [
            key.replace('train_', '')
            for key in train_history.keys()
            if f"val_{key.replace('train_', '')}" in val_history
        ]

    n_metrics = len(metrics)
    fig, axes = plt.subplots(n_metrics, 1, figsize=(10, 4 * n_metrics))

    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        train_key = f'train_{metric}' if not metric.startswith('train_') else metric
        val_key = f'val_{metric}' if not metric.startswith('val_') else metric

        if train_key in train_history:
            ax.plot(train_history[train_key], label='Train', linewidth=2)

        if val_key in val_history:
            ax.plot(val_history[val_key], label='Validation', linewidth=2)

        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'{metric.replace("_", " ").title()} over Epochs')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_predictions_vs_truth(
    predictions: np.ndarray,
    targets: np.ndarray,
    title: str = "Predictions vs Ground Truth",
    correlation_metrics: Optional[Dict[str, float]] = None,
    save_path: Optional[str] = None
):
    """
    Plot predicted vs true values with correlation metrics.

    Args:
        predictions: Predicted values
        targets: Ground truth values
        title: Plot title
        correlation_metrics: Dictionary of correlation metrics to display
        save_path: Optional path to save figure
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Scatter plot
    ax.scatter(targets, predictions, alpha=0.5, s=20)

    # Diagonal line (perfect prediction)
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    ax.plot([min_val, max_val], [min_val, max_val],
            'r--', linewidth=2, label='Perfect Prediction')

    ax.set_xlabel('Ground Truth', fontsize=14)
    ax.set_ylabel('Prediction', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add correlation metrics as text
    if correlation_metrics:
        text_str = '\n'.join([
            f"{key}: {value:.4f}"
            for key, value in correlation_metrics.items()
        ])
        ax.text(0.05, 0.95, text_str,
               transform=ax.transAxes,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
               fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_search_history(
    history: Dict[str, List],
    save_path: Optional[str] = None
):
    """
    Plot architecture search history.

    Args:
        history: Search history dictionary
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Best fitness over time
    if 'best_fitness' in history:
        axes[0, 0].plot(history['best_fitness'], linewidth=2, color='green')
        axes[0, 0].set_xlabel('Generation/Sample')
        axes[0, 0].set_ylabel('Best Fitness')
        axes[0, 0].set_title('Best Fitness over Time')
        axes[0, 0].grid(True, alpha=0.3)

    # Mean fitness over time (for evolutionary search)
    if 'mean_fitness' in history:
        axes[0, 1].plot(history['mean_fitness'], linewidth=2, color='blue')
        axes[0, 1].set_xlabel('Generation')
        axes[0, 1].set_ylabel('Mean Population Fitness')
        axes[0, 1].set_title('Mean Population Fitness over Time')
        axes[0, 1].grid(True, alpha=0.3)
    elif 'all_fitness' in history:
        # For random search, show distribution
        axes[0, 1].hist(history['all_fitness'], bins=50, alpha=0.7, color='blue')
        axes[0, 1].set_xlabel('Fitness')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Fitness Distribution')
        axes[0, 1].grid(True, alpha=0.3)

    # Number of evaluations
    if 'num_evaluations' in history:
        axes[1, 0].plot(history['num_evaluations'], linewidth=2, color='orange')
        axes[1, 0].set_xlabel('Generation/Sample')
        axes[1, 0].set_ylabel('Total Evaluations')
        axes[1, 0].set_title('Cumulative Evaluations')
        axes[1, 0].grid(True, alpha=0.3)

    # Efficiency plot: best fitness vs evaluations
    if 'best_fitness' in history and 'num_evaluations' in history:
        axes[1, 1].plot(history['num_evaluations'], history['best_fitness'],
                       linewidth=2, color='purple')
        axes[1, 1].set_xlabel('Number of Evaluations')
        axes[1, 1].set_ylabel('Best Fitness')
        axes[1, 1].set_title('Search Efficiency')
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_architecture_distribution(
    architectures: List[Any],
    save_path: Optional[str] = None
):
    """
    Plot distribution of architecture characteristics.

    Args:
        architectures: List of (adjacency, operations) tuples
        save_path: Optional path to save figure
    """
    # Extract statistics
    num_nodes = []
    num_edges = []
    operations_count = {}

    for adj, ops in architectures:
        num_nodes.append(len(ops))
        num_edges.append(adj.sum())

        for op in ops:
            if op not in ['input', 'output']:
                operations_count[op] = operations_count.get(op, 0) + 1

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Number of nodes distribution
    axes[0].hist(num_nodes, bins=range(2, max(num_nodes) + 2), alpha=0.7, color='blue')
    axes[0].set_xlabel('Number of Nodes')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Architecture Size Distribution (Nodes)')
    axes[0].grid(True, alpha=0.3)

    # Number of edges distribution
    axes[1].hist(num_edges, bins=20, alpha=0.7, color='green')
    axes[1].set_xlabel('Number of Edges')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Architecture Connectivity Distribution')
    axes[1].grid(True, alpha=0.3)

    # Operations distribution
    ops = list(operations_count.keys())
    counts = list(operations_count.values())
    axes[2].bar(ops, counts, alpha=0.7, color='orange')
    axes[2].set_xlabel('Operation Type')
    axes[2].set_ylabel('Count')
    axes[2].set_title('Operation Type Distribution')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_correlation_comparison(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None
):
    """
    Plot comparison of correlation metrics across different models.

    Args:
        results: Dictionary mapping model names to correlation metrics
        save_path: Optional path to save figure
    """
    # Extract data
    model_names = list(results.keys())
    metrics = ['pearson', 'spearman', 'kendall_tau']

    data = {metric: [results[model].get(metric, 0) for model in model_names]
            for metric in metrics}

    # Create grouped bar chart
    x = np.arange(len(model_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, metric in enumerate(metrics):
        offset = (i - 1) * width
        ax.bar(x + offset, data[metric], width, label=metric.replace('_', ' ').title())

    ax.set_xlabel('Model', fontsize=14)
    ax.set_ylabel('Correlation Coefficient', fontsize=14)
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.0])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

    plt.close()
