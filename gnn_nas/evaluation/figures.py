"""
Publication-quality figure generation for GNN-NAS experiments.

All figures are saved at 300 DPI in both PDF and PNG formats and use
consistent seaborn/matplotlib styling suitable for academic papers.

Author: Anonymous
"""

import os
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

sns.set_style('whitegrid')
sns.set_context('paper', font_scale=1.2)

# Use a font that's guaranteed to be available
_available_fonts = set(f.name for f in fm.fontManager.ttflist)
_preferred_fonts = ['DejaVu Sans', 'Helvetica', 'Arial', 'Liberation Sans', 'sans-serif']
_font_family = next((f for f in _preferred_fonts if f in _available_fonts), 'sans-serif')

plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': _font_family,
    'font.size': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'mathtext.default': 'regular',
})


def _save_figure(fig: plt.Figure, output_path: str) -> None:
    """Save a figure as both PDF and PNG, creating directories as needed."""
    output_path = str(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    base, _ = os.path.splitext(output_path)
    fig.savefig(f"{base}.pdf", format="pdf")
    fig.savefig(f"{base}.png", format="png")
    plt.close(fig)


def plot_sample_efficiency(
    results_dict: Dict[str, Dict[int, List[float]]],
    output_path: str,
    metric_name: str = "Kendall's τ",
    confidence: float = 0.95,
    figsize: Tuple[float, float] = (7, 5),
    xlabel: str = "Training set size",
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    colors: Optional[Dict[str, str]] = None,
) -> None:
    """
    Plot sample efficiency: training set size vs ranking metric with CI bands.

    Args:
        results_dict: Mapping from method name to a dict of
            {train_size: [metric_values_across_runs]}. For example::

                {
                    "GNN": {50: [0.81, 0.83], 100: [0.87, 0.89]},
                    "RF":  {50: [0.70, 0.72], 100: [0.78, 0.80]},
                }

        output_path: File path (without extension) for saving figures.
        metric_name: Human-readable name of the metric for the y-axis.
        confidence: Confidence level for the shaded band.
        figsize: Figure dimensions (width, height) in inches.
        xlabel: Label for x-axis.
        ylabel: Label for y-axis (defaults to *metric_name*).
        title: Optional figure title.
        colors: Optional mapping of method name to colour string.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if ylabel is None:
        ylabel = metric_name

    palette = colors or {}
    default_colors = sns.color_palette("colorblind", n_colors=len(results_dict))

    for idx, (method, size_to_values) in enumerate(sorted(results_dict.items())):
        sizes = sorted(size_to_values.keys())
        means, lowers, uppers = [], [], []

        for s in sizes:
            vals = np.asarray(size_to_values[s], dtype=np.float64)
            m = vals.mean()
            alpha = 1.0 - confidence
            lo = np.percentile(vals, 100 * alpha / 2)
            hi = np.percentile(vals, 100 * (1 - alpha / 2))
            means.append(m)
            lowers.append(lo)
            uppers.append(hi)

        color = palette.get(method, default_colors[idx])
        ax.plot(sizes, means, marker="o", label=method, color=color)
        ax.fill_between(sizes, lowers, uppers, alpha=0.2, color=color)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xscale("log")
    if title:
        ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    fig.tight_layout()

    _save_figure(fig, output_path)


def plot_prediction_scatter(
    predictions: np.ndarray,
    targets: np.ndarray,
    output_path: str,
    figsize: Tuple[float, float] = (6, 6),
    gridsize: int = 40,
    xlabel: str = "True performance",
    ylabel: str = "Predicted performance",
    title: Optional[str] = None,
    colormap: str = "viridis",
) -> None:
    """
    Hexbin scatter plot of predictions vs targets with a diagonal reference.

    Args:
        predictions: 1-D array of predicted values.
        targets: 1-D array of ground-truth values.
        output_path: File path (without extension) for saving figures.
        figsize: Figure dimensions (width, height) in inches.
        gridsize: Resolution of the hexbin grid.
        xlabel: Label for x-axis.
        ylabel: Label for y-axis.
        title: Optional figure title.
        colormap: Matplotlib colormap name for the hexbin.
    """
    predictions = np.asarray(predictions).flatten()
    targets = np.asarray(targets).flatten()

    fig, ax = plt.subplots(figsize=figsize)

    hb = ax.hexbin(targets, predictions, gridsize=gridsize, cmap=colormap, mincnt=1)
    fig.colorbar(hb, ax=ax, label="Count")

    # Diagonal reference line
    lo = min(targets.min(), predictions.min())
    hi = max(targets.max(), predictions.max())
    margin = 0.02 * (hi - lo)
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            ls="--", color="red", linewidth=1.5, label="Ideal")

    ax.set_xlim(lo - margin, hi + margin)
    ax.set_ylim(lo - margin, hi + margin)
    # R-squared annotation
    ss_res = np.sum((predictions - targets) ** 2)
    ss_tot = np.sum((targets - targets.mean()) ** 2)
    r_squared = 1.0 - ss_res / max(ss_tot, 1e-10)
    kt, _ = kendalltau(predictions, targets)
    ax.text(0.05, 0.92, f"$R^2$ = {r_squared:.3f}\n$\\tau$ = {kt:.3f}",
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    if title:
        ax.set_title(title)
    ax.legend(loc="lower right")

    _save_figure(fig, output_path)


def plot_feature_importance(
    importance_dict: Dict[str, float],
    output_path: str,
    top_k: int = 20,
    figsize: Optional[Tuple[float, float]] = None,
    xlabel: str = "Importance",
    title: Optional[str] = None,
    color: str = "steelblue",
) -> None:
    """
    Horizontal bar chart of feature importances.

    Args:
        importance_dict: Mapping from feature name to importance score.
        output_path: File path (without extension) for saving figures.
        top_k: Maximum number of features to display.
        figsize: Figure dimensions; auto-scaled if None.
        xlabel: Label for x-axis.
        title: Optional figure title.
        color: Bar colour.
    """
    # Sort by importance descending, keep top-k
    sorted_items = sorted(importance_dict.items(), key=lambda kv: kv[1], reverse=True)
    sorted_items = sorted_items[:top_k]
    names = [item[0] for item in reversed(sorted_items)]
    values = [item[1] for item in reversed(sorted_items)]

    if figsize is None:
        figsize = (7, max(3, 0.4 * len(names)))

    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(names, values, color=color)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)

    _save_figure(fig, output_path)


def plot_search_convergence(
    histories: Dict[str, List[float]],
    output_path: str,
    figsize: Tuple[float, float] = (7, 5),
    xlabel: str = "Number of queries",
    ylabel: str = "Best accuracy found",
    title: Optional[str] = None,
    colors: Optional[Dict[str, str]] = None,
    log_x: bool = False,
) -> None:
    """
    Plot architecture search convergence: queries vs best accuracy found.

    For each method the history should be the running-max of the best
    accuracy observed up to each query.

    Args:
        histories: Mapping from method name to a list of best-so-far
            accuracy values (one entry per query).
        output_path: File path (without extension) for saving figures.
        figsize: Figure dimensions (width, height) in inches.
        xlabel: Label for x-axis.
        ylabel: Label for y-axis.
        title: Optional figure title.
        colors: Optional mapping of method name to colour string.
        log_x: Whether to use a log scale on the x-axis.
    """
    fig, ax = plt.subplots(figsize=figsize)

    palette = colors or {}
    default_colors = sns.color_palette("colorblind", n_colors=len(histories))

    for idx, (method, values) in enumerate(sorted(histories.items())):
        values = np.asarray(values, dtype=np.float64)
        queries = np.arange(1, len(values) + 1)
        color = palette.get(method, default_colors[idx])
        ax.plot(queries, values, label=method, color=color)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if log_x:
        ax.set_xscale("log")
    if title:
        ax.set_title(title)
    ax.legend()

    _save_figure(fig, output_path)
