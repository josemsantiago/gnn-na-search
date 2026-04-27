#!/usr/bin/env python3
"""
FORGE -- Comprehensive Experiment Runner.

Runs ALL experiments for the FORGE (Factorized Operation-aware Regime-adaptive Graph Encoding) paper
and produces ALL publication materials (LaTeX tables, PDF/PNG figures, JSON
raw results, statistical tests).

Experiments
-----------
1. NAS-Bench-101 Main Comparison
   Models: AFOIPredictor (FORGE+VN), FOIPredictor (FOI v1), GATESPredictor, GIN, GAT, GCN, RF
   Training sizes: GATES protocol fractions of the 381K pool
   DEFAULT_SEEDS per (model, size) pair (configurable via --seeds)

2. NAS-Bench-101 Ablation
   10 ablation variants isolating each FORGE component
   Training size: 0.5% (~1906 architectures)

3. NAS-Bench-201 Cross-Dataset
   AFOI_VN, AFOI, FOI, GATES, GIN, RF on CIFAR-10, CIFAR-100, ImageNet-16-120
   Training sizes: [50, 100, 200, 500]

4. Ensemble
   Ensembles of 1, 3, 5, 10 FORGE (AFOI+VN) models

Usage
-----
    python scripts/run_experiments.py --experiment nb101    # Experiment 1
    python scripts/run_experiments.py --experiment ablation # Experiment 2
    python scripts/run_experiments.py --experiment nb201    # Experiment 3
    python scripts/run_experiments.py --experiment ensemble # Experiment 4
    python scripts/run_experiments.py --experiment all      # All experiments
    python scripts/run_experiments.py --experiment all --quick  # Quick validation

Author: Anonymous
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
from scipy.stats import kendalltau, spearmanr
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gnn_nas.models.foi_predictor import FOIPredictor
from gnn_nas.models.afoi_predictor import AFOIPredictor
from gnn_nas.models.afoi_layer import GateMode
from gnn_nas.models.gates_reimpl import GATESPredictor
from gnn_nas.models.tagates_reimpl import TAGATESPredictor
from gnn_nas.models.virtual_node import add_virtual_node
from gnn_nas.models.gin import GINPredictor
from gnn_nas.models.gat import GATPredictor
from gnn_nas.models.gcn import GCNPredictor
from gnn_nas.evaluation.baselines import (
    RandomForestBaseline,
    XGBoostBaseline,
    MLPBaseline,
)
from gnn_nas.evaluation.statistics import (
    bootstrap_ci,
    wilcoxon_test,
    bonferroni_correct,
    format_mean_ci,
    format_mean_std,
)
from gnn_nas.evaluation.figures import (
    plot_sample_efficiency,
    plot_prediction_scatter,
    _save_figure,
)
from gnn_nas.training.metrics import compute_metrics
from gnn_nas.training.losses import HingeRankingLoss
from gnn_nas.utils.device import get_device, set_seed, detect_hardware, print_hardware_summary, get_dataloader_kwargs
from gnn_nas.utils.model_utils import auto_training_config, auto_K, auto_dropout, auto_h
from gnn_nas.data.graph_converter import ArchitectureGraph

# Models that require virtual node preprocessing (input_dim=6, num_ops=6)
VN_MODELS = {"AFOI_BF", "AFOI_VN", "GATES_VN", "GATES_OFFICIAL_VN"}
FORGE_MODELS = {"AFOI_BF", "AFOI_BF_NOVN", "AFOI_VN", "AFOI", "AFOI_scalar"}

# Cache hardware profile (detected once, reused)
_CACHED_HW = None
def _get_hw():
    global _CACHED_HW
    if _CACHED_HW is None:
        _CACHED_HW = detect_hardware()
    return _CACHED_HW

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_dir: str, experiment_name: str) -> logging.Logger:
    """Configure logging to both file and stdout."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{experiment_name}.log")

    logger = logging.getLogger("forge_experiments")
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


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NB101_POOL_SIZE = 381_108  # Total unique architectures in NAS-Bench-101
NB101_TEST_FRACTION = 0.10  # Fixed 10% holdout

# NAS predictor training fractions for the small-N regime.
# We evaluate at 0.05%, 0.1%, 0.5%, and 1% of NAS-Bench-101 (N=211 to N=4,236).
# This range matches the convention in the NAS predictor literature: GATES paper
# (Ning et al., ECCV 2020), GRAF (Kadlecova et al., ICML 2024), Encodings survey
# (Akhauri et al., ICML 2024), TNASP (Lu et al., NeurIPS 2021), and ReNAS (Xu
# et al., CVPR 2021) all report results in this range. The point of predictor-
# based NAS is sample efficiency; once N exceeds a few thousand, predictors
# saturate and the comparison becomes uninformative.
GATES_FRACTIONS = [0.0005, 0.001, 0.005, 0.01]
GATES_LABELS = ["0.05%", "0.1%", "0.5%", "1%"]

NB201_TRAIN_SIZES = [50, 100, 200, 500]
NB201_DATASETS = ["cifar10", "cifar100", "ImageNet16-120"]

DEFAULT_SEEDS = 30
QUICK_SEEDS = 2
QUICK_FRACTIONS = [0.005, 0.01]  # 0.5% and 1% only
QUICK_NB201_SIZES = [50, 200]

# Training hyper-parameters — unified protocol
# Fixed epochs, Adam + cosine annealing: matches the community standard from
# NASLib (White et al., NeurIPS 2021) and most NAS predictors.
# No early stopping, no validation split — all N samples train.
# Cosine annealing provides implicit regularization, applied uniformly to all models.
MAX_EPOCHS = 100       # Unified protocol (GIN, GAT, GCN)
LR = 0.001
WEIGHT_DECAY = 0.0  # no weight decay for unified protocol
# FORGE training: auto-configured via auto_training_config() based on n_train/n_params.
# Ad-hoc validation (5 seeds, NB-101 N=2118) confirmed:
#   - 200 epochs optimal (300 overfits, 100 undertrained)
#   - batch_size=512 critical (full-batch gives too few gradient steps)
#   - weight_decay=1e-4 helps (no-wd drops 0.003 KT)
#   - warmup NOT needed (no-warmup matches or beats warmup=10)
#   - h=64/oe=24 optimal (h=128/oe=48 increases params 4x with negligible KT gain)
# GATES/TA-GATES: 200 epochs, flat LR, batch=512, max_compare_ratio=4.0

# Batch size: full-batch for N <= MAX_BATCH_SIZE, capped for larger fractions.
# Full-batch at fractions 0.05%-1% (N <= 4,236). For 5% and 10% (N up to 42,362),
# capped at 4,236 to maintain consistent gradient statistics per optimization step.
# This cap is 8x larger than GATES's published batch_size=512 (Ning et al., 2020).
MAX_BATCH_SIZE = 4236


# ===================================================================
# Data loading
# ===================================================================

def load_nb101_graphs(
    cache_path: str = "data/processed/nb101_graphs.pt",
    tfrecord_path: str = "data/raw/nb101/nasbench_only108.tfrecord",
    logger: Optional[logging.Logger] = None,
) -> List[Data]:
    """
    Load NAS-Bench-101 architectures as PyG Data objects.

    Uses a cached .pt file if available; otherwise reads the official
    tfrecord and converts all architectures to graphs (takes ~5 min).

    Each graph has:
        - x: [num_nodes, 11] node features (one-hot ops + structural)
        - edge_index: [2, num_edges]
        - y: [1] validation accuracy at 108 epochs (averaged over 3 runs)

    Args:
        cache_path: Where to save/load the processed graph list.
        tfrecord_path: Path to nasbench_only108.tfrecord.
        logger: Optional logger instance.

    Returns:
        List of PyG Data objects, one per unique architecture.
    """
    log = logger or logging.getLogger(__name__)

    if os.path.exists(cache_path):
        log.info(f"Loading cached NB101 graphs from {cache_path}")
        graphs = torch.load(cache_path, weights_only=False)
        log.info(f"Loaded {len(graphs)} graphs from cache")
        return graphs

    log.info(f"Building NB101 graphs from {tfrecord_path} (this takes a few minutes)...")
    from gnn_nas.data.nasbench_official_reader import NASBenchOfficial

    nasbench = NASBenchOfficial(tfrecord_path)
    graphs = []
    for i, module_hash in enumerate(nasbench.hash_iterator()):
        fixed, computed = nasbench.get_metrics_from_hash(module_hash)
        adj = fixed["module_adjacency"]
        ops = fixed["module_operations"]

        # Average validation accuracy over 3 runs at 108 epochs
        runs = computed.get(108, [])
        if not runs:
            continue
        val_acc = float(np.mean([r["final_validation_accuracy"] for r in runs]))

        try:
            arch = ArchitectureGraph(adj, ops)
            g = arch.to_pyg_data(target=val_acc)
            graphs.append(g)
        except Exception:
            continue

        if (i + 1) % 50000 == 0:
            log.info(f"  Converted {i + 1} architectures...")

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(graphs, cache_path)
    log.info(f"Saved {len(graphs)} graphs to {cache_path}")
    return graphs


def load_nb201_graphs(
    dataset_name: str,
    cache_dir: str = "data/processed",
    nats_path: str = "data/raw/nb201/NATS-tss-v1_0-3ffb9-simple.tar",
    logger: Optional[logging.Logger] = None,
) -> List[Data]:
    """
    Load NAS-Bench-201 architectures as PyG Data objects for a given dataset.

    NAS-Bench-201 has a fixed cell topology with 6 edges (ops on edges).
    We place ops on 8 nodes (4 cell nodes + 4 intermediate operation nodes)
    and connect them, following standard practice.

    Args:
        dataset_name: One of 'cifar10', 'cifar100', 'ImageNet16-120'.
        cache_dir: Directory for cached graphs.
        nats_path: Path to the NATS-Bench archive.
        logger: Optional logger instance.

    Returns:
        List of PyG Data objects.
    """
    log = logger or logging.getLogger(__name__)
    cache_path = os.path.join(cache_dir, f"nb201_{dataset_name}_graphs.pt")

    if os.path.exists(cache_path):
        log.info(f"Loading cached NB201 ({dataset_name}) graphs from {cache_path}")
        graphs = torch.load(cache_path, weights_only=False)
        log.info(f"Loaded {len(graphs)} graphs from cache")
        return graphs

    log.info(f"Building NB201 ({dataset_name}) graphs from NATS-Bench...")
    from nats_bench import create as nats_create

    api = nats_create(nats_path, "tss", fast_mode=False, verbose=False)

    # NAS-Bench-201 operation vocabulary
    NB201_OPS = [
        "none",
        "skip_connect",
        "nor_conv_1x1",
        "nor_conv_3x3",
        "avg_pool_3x3",
    ]

    graphs = []
    n_archs = len(api)
    for idx in range(n_archs):
        try:
            arch_str = api.arch(idx)
            # Parse architecture string: |op~0|+|op~0|op~1|+|op~0|op~1|op~2|
            # This gives 6 edges (ops) between 4 intermediate nodes
            ops_on_edges = _parse_nb201_arch_str(arch_str)

            # Build graph: 4 cell nodes + ops on edges encoded as nodes
            g = _nb201_to_pyg(ops_on_edges, NB201_OPS)

            # Get test accuracy at 200 epochs (standard NB-201 evaluation)
            # For cifar10, use 'cifar10-valid' split to get proper val/test
            api_dataset = f"{dataset_name}-valid" if dataset_name == "cifar10" else dataset_name
            info = api.get_more_info(idx, api_dataset, hp="200", is_random=False)
            # Use test accuracy as ground truth (standard practice)
            acc = info.get("test-accuracy", info.get("valid-accuracy", 0.0))
            val_acc = acc / 100.0  # Normalize to [0, 1]

            g.y = torch.tensor([val_acc], dtype=torch.float32)
            graphs.append(g)
        except Exception:
            continue

        if (idx + 1) % 3000 == 0:
            log.info(f"  Converted {idx + 1}/{n_archs} architectures...")

    os.makedirs(cache_dir, exist_ok=True)
    torch.save(graphs, cache_path)
    log.info(f"Saved {len(graphs)} NB201 ({dataset_name}) graphs to {cache_path}")
    return graphs


def _parse_nb201_arch_str(arch_str: str) -> List[str]:
    """Parse NAS-Bench-201 architecture string into a list of 6 operation names."""
    # Format: |op~0|+|op~0|op~1|+|op~0|op~1|op~2|
    ops = []
    for part in arch_str.split("+"):
        for seg in part.split("|"):
            seg = seg.strip()
            if "~" in seg:
                op_name = seg.split("~")[0]
                ops.append(op_name)
    return ops


def _nb201_to_pyg(ops_on_edges: List[str], op_vocab: List[str]) -> Data:
    """
    Convert NAS-Bench-201 cell into a PyG graph.

    We use 4 cell nodes and encode each edge's operation as a one-hot
    attribute on the source node (since NB201 has a fixed DAG topology).
    For simplicity, we create 4 nodes with features derived from incoming
    operation types.

    The resulting graph has 4 nodes and 6 directed edges.
    Node features: [num_ops] dimension one-hot averaged over incident ops.
    """
    n_ops = len(op_vocab)

    # 4 cell nodes: 0=input, 1, 2, 3=output
    # Edges: (0->1), (0->2), (1->2), (0->3), (1->3), (2->3)
    edge_pairs = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    assert len(ops_on_edges) == 6

    src_list, dst_list = [], []
    for s, d in edge_pairs:
        src_list.append(s)
        dst_list.append(d)
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    # Node features: one-hot of most common incoming operation
    # For node 0 (input), use a dedicated encoding
    node_feats = torch.zeros(4, n_ops, dtype=torch.float32)
    node_feats[0, 1] = 1.0  # Input node -> encode as skip_connect

    # For nodes 1, 2, 3: average one-hot of incoming operation types
    incoming_ops = defaultdict(list)
    for (s, d), op_name in zip(edge_pairs, ops_on_edges):
        incoming_ops[d].append(op_name)

    for node_id in [1, 2, 3]:
        for op_name in incoming_ops[node_id]:
            if op_name in op_vocab:
                node_feats[node_id, op_vocab.index(op_name)] += 1.0
        total = node_feats[node_id].sum()
        if total > 0:
            node_feats[node_id] /= total

    return Data(x=node_feats, edge_index=edge_index, num_nodes=4)


# ===================================================================
# Data splitting
# ===================================================================

def split_data(
    graphs: List[Data],
    train_size: int,
    seed: int,
    test_fraction: float = 0.10,
) -> Tuple[List[Data], List[Data]]:
    """
    Split graphs into train / test sets.

    The test set is a fixed 10% holdout determined by `seed=0` for
    reproducibility across all seeds. The training set of size `train_size`
    is randomly drawn from the remaining pool using the given `seed`.

    No validation split — all N training samples are used for training.
    This matches the standard NAS predictor protocol (Ning et al., 2020)
    where models train for a fixed number of epochs without early stopping.

    Args:
        graphs: Full list of PyG Data objects.
        train_size: Number of training samples.
        test_fraction: Fraction reserved for testing (fixed split).
        seed: Random seed for train sampling.

    Returns:
        (train_graphs, test_graphs)
    """
    n = len(graphs)

    # Fixed test split (always seed=0 for consistency)
    rng_test = np.random.RandomState(0)
    indices = np.arange(n)
    rng_test.shuffle(indices)

    n_test = int(n * test_fraction)
    test_indices = sorted(indices[:n_test].tolist())
    pool_indices = indices[n_test:].tolist()

    # From pool, draw train (all N samples, no val carve-out)
    rng = np.random.RandomState(seed)
    rng.shuffle(pool_indices)

    actual_train_size = min(train_size, len(pool_indices))
    train_indices = pool_indices[:actual_train_size]

    train_graphs = [graphs[i] for i in train_indices]
    test_graphs = [graphs[i] for i in test_indices]

    return train_graphs, test_graphs


# ===================================================================
# Training utilities
# ===================================================================

def make_op_only(graphs: List[Data], num_ops: int = 5) -> List[Data]:
    """Restrict node features to the first `num_ops` dimensions (op-only encoding)."""
    out = []
    for g in graphs:
        g2 = g.clone()
        g2.x = g2.x[:, :num_ops]
        out.append(g2)
    return out


def z_normalize_targets(
    train_graphs: List[Data],
    test_graphs: List[Data],
) -> Tuple[List[Data], List[Data], float, float]:
    """
    Z-score normalize targets using training set statistics.

    Returns the modified graph lists and (mean, std) for de-normalization.
    """
    ys = np.array([g.y.item() for g in train_graphs])
    mu, sigma = float(ys.mean()), float(ys.std())
    if sigma < 1e-12:
        sigma = 1.0

    def _normalize(graphs: List[Data]) -> List[Data]:
        out = []
        for g in graphs:
            g2 = g.clone()
            g2.y = (g2.y - mu) / sigma
            out.append(g2)
        return out

    return _normalize(train_graphs), _normalize(test_graphs), mu, sigma


def extract_targets(graphs: List[Data]) -> np.ndarray:
    """Extract target values from a list of graphs."""
    return np.array([g.y.item() for g in graphs], dtype=np.float64)


def train_gnn_model(
    model: nn.Module,
    train_graphs: List[Data],
    device: torch.device,
    loss_fn: nn.Module,
    max_epochs: int = MAX_EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    batch_size: int = None,
    warmup_epochs: int = 0,
) -> nn.Module:
    """
    Train a GNN model with configurable protocol.

    Default (unified protocol for GIN/GAT/GCN):
    - 100 epochs, cosine annealing, full-batch, no weight decay

    FORGE protocol (pass explicitly):
    - 200 epochs, 10-epoch warmup + cosine annealing, batch_size=512, wd=1e-4

    Args:
        model: PyTorch model.
        train_graphs: Training PyG Data objects (already normalized).
        device: Torch device.
        loss_fn: Loss function.
        max_epochs: Training epochs.
        lr: Initial learning rate.
        weight_decay: Adam weight decay.
        batch_size: Override batch size (None = full-batch capped at 4236).
        warmup_epochs: Linear LR warmup epochs before cosine annealing.

    Returns:
        The trained model after max_epochs.
    """
    hw = _get_hw()
    dl_kwargs = {
        'num_workers': hw.optimal_workers,
        'pin_memory': hw.pin_memory,
        'persistent_workers': hw.optimal_workers > 0,
    }

    actual_bs = batch_size if batch_size else min(len(train_graphs), MAX_BATCH_SIZE)
    actual_bs = min(actual_bs, len(train_graphs))  # can't exceed dataset size
    train_loader = DataLoader(
        train_graphs, batch_size=actual_bs, shuffle=True, **dl_kwargs,
    )

    model = model.to(device)

    # FORGE adaptive parameters (log_C, log_C_width) need much higher LR
    # because their gradients scale as ~1/N, making them effectively frozen
    # under standard LR. We use a separate parameter group with N-compensated
    # LR and no weight decay (these are regularization constants, not weights).
    adaptive_param_names = {'log_C', 'log_C_width'}
    adaptive_params = []
    standard_params = []
    for name, param in model.named_parameters():
        if any(ap in name for ap in adaptive_param_names):
            adaptive_params.append(param)
        else:
            standard_params.append(param)

    if adaptive_params:
        # N-compensated LR: gradient scales as 1/N, so we scale LR by sqrt(N)
        # to partially compensate. Combined with a 10× base multiplier, this
        # gives adaptive params ~10*sqrt(N) × faster learning.
        # At N=50: 10*7 = 70×. At N=2118: 10*46 = 460×.
        import math
        n_train_est = len(train_graphs)
        c_lr = lr * 10.0 * math.sqrt(max(n_train_est, 1))
        optimizer = Adam([
            {'params': standard_params, 'lr': lr, 'weight_decay': weight_decay},
            {'params': adaptive_params, 'lr': c_lr, 'weight_decay': 0.0},
        ])
    else:
        optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # LR schedule: optional warmup + cosine annealing
    if warmup_epochs > 0:
        from torch.optim.lr_scheduler import LinearLR, SequentialLR
        warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
        cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs - warmup_epochs)
        scheduler = SequentialLR(optimizer, [warmup_scheduler, cosine_scheduler],
                                 milestones=[warmup_epochs])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch).squeeze(-1)
            targets = batch.y.squeeze(-1)
            loss = loss_fn(preds, targets)
            if hasattr(model, 'get_adaptive_regularization'):
                loss = loss + model.get_adaptive_regularization()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if hasattr(model, 'update_loss_signal'):
                model.update_loss_signal(loss.item())
        scheduler.step()

    model.eval()
    return model


def train_gnn_model_gates_official(
    model: nn.Module,
    train_graphs: List[Data],
    device: torch.device,
    loss_fn: nn.Module,
    max_epochs: int = 200,
) -> nn.Module:
    """
    Train GATES/TA-GATES under their published protocol.

    Matches the official aw_nas training setup:
    - Flat learning rate (no cosine annealing)
    - batch_size=512 (official config)
    - max_compare_ratio=4.0 pair subsampling (via loss_fn)

    Note: The ECCV 2020 paper text says 200 epochs, but the released
    config (nbc_flow_gcn128x4.yaml) specifies 80. We default to 200
    (paper text) but both are tested in the ad-hoc experiment.

    Hinge ranking IS the primary GATES loss (not MSE). The paper's
    appendix shows MSE is unstable for deep GATES.

    Citations:
    - GATES: Ning et al., ECCV 2020 / IEEE TPAMI 2023
    - TA-GATES: Ning et al., NeurIPS 2022
    """
    hw = _get_hw()
    dl_kwargs = {
        'num_workers': hw.optimal_workers,
        'pin_memory': hw.pin_memory,
        'persistent_workers': hw.optimal_workers > 0,
    }

    # batch_size=512 matches official aw_nas config
    actual_bs = min(len(train_graphs), 512)
    train_loader = DataLoader(
        train_graphs, batch_size=actual_bs, shuffle=True, **dl_kwargs,
    )

    model = model.to(device)
    optimizer = Adam(model.parameters(), lr=0.001)  # flat lr, no scheduler

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch).squeeze(-1)
            targets = batch.y.squeeze(-1)
            loss = loss_fn(preds, targets)
            loss.backward()
            # No gradient clipping — official aw_nas config has none.
            # Our FORGE training (train_gnn_model) uses clip_grad_norm=1.0,
            # but GATES/TA-GATES published protocol does not.
            optimizer.step()

    model.eval()
    return model


def evaluate_gnn_model(
    model: nn.Module,
    test_graphs: List[Data],
    device: torch.device,
    mu: float,
    sigma: float,
) -> Dict[str, float]:
    """
    Evaluate a trained GNN model on the test set.

    De-normalizes predictions before computing metrics on the original scale.

    Returns:
        Dictionary of evaluation metrics.
    """
    hw = _get_hw()
    dl_kwargs = {
        'num_workers': hw.optimal_workers,
        'pin_memory': hw.pin_memory,
        'persistent_workers': hw.optimal_workers > 0,
    }
    loader = DataLoader(test_graphs, batch_size=hw.optimal_batch_size, shuffle=False, **dl_kwargs)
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

    return compute_metrics(preds, targets)


def evaluate_baseline_model(
    baseline,
    train_graphs: List[Data],
    train_targets: np.ndarray,
    test_graphs: List[Data],
    test_targets: np.ndarray,
) -> Dict[str, float]:
    """Fit and evaluate a sklearn baseline (RF, XGBoost, MLP)."""
    return baseline.fit_and_evaluate(
        train_graphs, train_targets, test_graphs, test_targets
    )


# ===================================================================
# Model factories
# ===================================================================

def create_gnn_model(
    model_name: str, input_dim: int, device: torch.device,
    has_io_nodes: bool = True,
    num_layers: int = None,
    dropout: float = None,
) -> nn.Module:
    """
    Instantiate a GNN model by name.

    Args:
        model_name: Model identifier (e.g., "AFOI_VN", "GATES", "GIN").
        input_dim: Node feature dimension (equals num node types for op-only).
        device: Torch device.
        has_io_nodes: Whether the benchmark has distinguished input/output nodes.
                      True for NB-101, False for NB-201/TransNAS/NB-301.
        num_layers: Auto-K computed layers (None falls back to model defaults).
        dropout: Auto-dropout rate (None falls back to 0.1).
    """
    num_ops = input_dim  # op-only features: input_dim == num_ops

    # FORGE defaults: auto-K and auto-dropout when provided, else sensible defaults
    forge_K = num_layers if num_layers is not None else 5
    forge_drop = dropout if dropout is not None else 0.1
    # Baselines keep their published architectures (not auto-configured)
    baseline_K_4 = 4  # GATES/GAT/GCN use 4 layers (published)
    baseline_drop = 0.1

    # FORGE universal config: h=64, oe=24, C_gate=0.1, C_width=1.0, ema=0.2
    # All FORGE models use class defaults (set in AFOIPredictor/AFOILayer)
    # Only num_layers (auto-K) and dropout (auto-dropout) are passed explicitly.
    if model_name == "AFOI_BF":
        # Full FORGE: backward flow + VN auto-gate (three-stream)
        return AFOIPredictor(
            input_dim=input_dim,
            num_layers=forge_K, num_ops=num_ops, dropout=forge_drop,
            use_backward_flow=True, use_vn_auto_gate=True,
        )
    elif model_name == "AFOI_BF_NOVN":
        # FORGE with backward flow, no VN auto-gate (ablation)
        return AFOIPredictor(
            input_dim=input_dim,
            num_layers=forge_K, num_ops=num_ops, dropout=forge_drop,
            use_backward_flow=True, use_vn_auto_gate=False,
        )
    elif model_name == "AFOI_VN":
        return AFOIPredictor(
            input_dim=input_dim,
            num_layers=forge_K, num_ops=num_ops, dropout=forge_drop,
        )
    elif model_name == "AFOI":
        return AFOIPredictor(
            input_dim=input_dim,
            num_layers=forge_K, num_ops=num_ops, dropout=forge_drop,
        )
    elif model_name == "AFOI_scalar":
        return AFOIPredictor(
            input_dim=input_dim,
            num_layers=forge_K, num_ops=num_ops, dropout=forge_drop,
            gate_mode=GateMode.SCALAR,
        )
    elif model_name in ("GATES", "GATES_VN"):
        # GATES under unified protocol: generic mode (Linear projection from one-hot)
        # for ALL benchmarks. This ensures fair comparison — every model starts from
        # the same feature projection. The official dual-embedding architecture is
        # tested separately as GATES_OFFICIAL with its own training protocol.
        return GATESPredictor(
            input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
            num_layers=4, has_io_nodes=False, dropout=0.1,
        )
    elif model_name in ("GATES_OFFICIAL", "GATES_OFFICIAL_VN"):
        # GATES under its official protocol: dual-embedding architecture
        # matching aw_nas exactly. Trained with 200 epochs flat lr (not cosine).
        # Included in results to show GATES at its published best.
        # Benchmark-specific: NB-101 has IO nodes (3 real ops), NB-201/301/
        # TransNAS use no IO nodes (input_dim real op types).
        is_vn = model_name == "GATES_OFFICIAL_VN"
        return GATESPredictor(
            input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
            num_layers=4, has_io_nodes=has_io_nodes,
            num_real_ops=3 if has_io_nodes else input_dim,
            has_vn=is_vn, node_embed_dim=48, hid_dim=96, dropout=0.1,
        )
    elif model_name in ("TA_GATES", "TA_GATES_OFFICIAL"):
        # TA-GATES under its published protocol (Ning et al., NeurIPS 2022).
        # Benchmark-specific settings from official aw_nas configs:
        #   NB-101: 5 GCN layers, MLP=[200], has_io_nodes=True
        #   NB-201/generic: 3 GCN layers, MLP=[300,300,300,300,300]
        # Sigmoid output + min-max [0,1] normalization (handled by training fn)
        use_io = has_io_nodes and model_name == "TA_GATES_OFFICIAL"
        if use_io:
            # NB-101 config (from official tagates.yaml)
            n_layers = 5
            t_steps = 3
            mlp_dims = [200]
        else:
            # NB-201/generic config (from official tagates_nb201.yaml)
            n_layers = 3
            t_steps = 4  # NB-201 uses 4 time steps (not 3)
            mlp_dims = [300, 300, 300, 300, 300]
        return TAGATESPredictor(
            input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
            num_layers=n_layers, time_steps=t_steps, update_scale=0.1,
            has_io_nodes=use_io,
            num_real_ops=3 if use_io else input_dim,
            node_embed_dim=48, hid_dim=96, dropout=0.1,
            mlp_dims=mlp_dims, use_sigmoid=True,
        )
    elif model_name == "FOI":
        return FOIPredictor(
            input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
            num_layers=5, num_ops=num_ops, dropout=0.1,
        )
    elif model_name == "GIN":
        return GINPredictor(
            input_dim=input_dim, hidden_dim=128, num_layers=5, dropout=0.1,
        )
    elif model_name == "GAT":
        return GATPredictor(
            input_dim=input_dim, hidden_dim=128, num_layers=4, dropout=0.1,
        )
    elif model_name == "GCN":
        return GCNPredictor(
            input_dim=input_dim, hidden_dim=128, num_layers=4, dropout=0.1,
        )
    else:
        raise ValueError(f"Unknown GNN model: {model_name}")


def create_baseline(model_name: str, seed: int):
    """Instantiate a sklearn baseline by name."""
    if model_name == "RF":
        return RandomForestBaseline(n_estimators=100, random_state=seed)
    elif model_name == "XGBoost":
        return XGBoostBaseline(n_estimators=200, random_state=seed)
    elif model_name == "MLP_BL":
        return MLPBaseline(random_state=seed)
    else:
        raise ValueError(f"Unknown baseline: {model_name}")


# ===================================================================
# Result I/O and resume
# ===================================================================

def load_results(path: str) -> Dict:
    """Load JSON results from disk, returning empty dict if not found."""
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_results(results: Dict, path: str) -> None:
    """Save results dict to JSON with pretty printing."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=_json_default)


def _json_default(obj):
    """JSON serializer for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def result_key(model: str, size: Any, seed: int) -> str:
    """Create a unique key for a single run result."""
    return f"{model}__size{size}__seed{seed}"


def is_done(results: Dict, key: str) -> bool:
    """Check whether a result key already exists AND succeeded (for resume).

    An entry with an 'error' field is treated as not-done so it is retried
    on the next run. Only entries with a 'metrics' key (or a numeric value)
    are considered successfully completed.
    """
    if key not in results:
        return False
    v = results[key]
    if isinstance(v, dict):
        return 'error' not in v and 'metrics' in v
    # Legacy: some results stored as plain numeric values
    return v is not None


# ===================================================================
# Experiment 1: NAS-Bench-101 Main Comparison
# ===================================================================

def run_nb101_experiment(
    output_dir: str,
    seeds: int = DEFAULT_SEEDS,
    fractions: Optional[List[float]] = None,
    quick: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Run the NAS-Bench-101 main comparison experiment.

    Compares FOIPredictor and AFOIPredictor against GIN, GAT, GCN, RF, XGBoost, and MLP
    baselines across GATES protocol training sizes with multiple seeds.

    Args:
        output_dir: Directory for saving results and figures.
        seeds: Number of random seeds per configuration.
        fractions: List of training fractions (overrides default GATES protocol).
        quick: If True, use 2 seeds and 2 training sizes.
        logger: Logger instance.

    Returns:
        Dictionary of all results.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("EXPERIMENT 1: NAS-Bench-101 Main Comparison")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_nb101.json")
    results = load_results(results_path)

    if fractions is None:
        fractions = QUICK_FRACTIONS if quick else GATES_FRACTIONS
    n_seeds = QUICK_SEEDS if quick else seeds

    # Load data
    graphs = load_nb101_graphs(logger=log)
    n_pool = len(graphs)
    log.info(f"NB101 pool size: {n_pool}")

    # Auto-K: compute once from graph topology
    forge_K = auto_K(graphs)
    log.info(f"Auto-K: {forge_K} layers (from graph diameter)")

    # Evolutionary comparison: each model is a design decision
    gnn_models = [
        # --- Main comparison (each at its best settings) ---
        "AFOI_BF",            # FORGE full: pair gating + shrinkage + backward flow + VN auto-gate
        "TA_GATES_OFFICIAL",  # TA-GATES under its published protocol
        "GATES_OFFICIAL",     # GATES under its published protocol
        "GIN",                # Standard GNN baseline
        "GAT",                # Attention-based baseline
        "GCN",                # Spectral baseline
    ]
    baseline_models = ["RF"]
    all_models = gnn_models + baseline_models

    # Models that use their own published training protocol (200 epochs, flat lr)
    OFFICIAL_PROTOCOL_MODELS = {"GATES_OFFICIAL", "GATES_OFFICIAL_VN", "TA_GATES_OFFICIAL"}

    total_runs = len(all_models) * len(fractions) * n_seeds
    completed = 0
    skipped = 0

    for frac in fractions:
        train_size = max(10, int(n_pool * frac))
        log.info(f"\n--- Training fraction: {frac*100:.2f}% (N={train_size}) ---")

        for model_name in all_models:
            for seed in range(n_seeds):
                key = result_key(model_name, train_size, seed)
                if is_done(results, key):
                    skipped += 1
                    completed += 1
                    continue

                set_seed(seed)
                train_g, test_g = split_data(graphs, train_size, seed)

                try:
                    t_start = time.time()
                    n_params = 0

                    if model_name in gnn_models:
                        # Op-only features for GNNs
                        train_op = make_op_only(train_g)
                        test_op = make_op_only(test_g)

                        # VN models need virtual node added
                        if model_name in VN_MODELS:
                            train_op = add_virtual_node(train_op)
                            test_op = add_virtual_node(test_op)

                        # Z-normalize
                        train_n, test_n, mu, sigma = z_normalize_targets(
                            train_op, test_op
                        )

                        input_dim = train_n[0].x.shape[1]

                        if model_name in FORGE_MODELS:
                            # FORGE: fully auto-configured
                            # 1. Auto-K from graph topology (computed once above)
                            # 2. Create model with auto-K, placeholder dropout
                            model = create_gnn_model(
                                model_name, input_dim, device,
                                num_layers=forge_K, dropout=0.1,
                            )
                            n_params = sum(p.numel() for p in model.parameters())
                            model.set_n_train(train_size)

                            # 3. Auto-training config (epochs, wd, batch, dropout)
                            cfg = auto_training_config(train_size, n_params)

                            # 4. Apply auto-dropout to all layers
                            for m in model.modules():
                                if isinstance(m, nn.Dropout):
                                    m.p = cfg["dropout"]

                            loss_fn = HingeRankingLoss(margin=0.2)
                            model = train_gnn_model(
                                model, train_n, device, loss_fn,
                                max_epochs=cfg["epochs"],
                                weight_decay=cfg["weight_decay"],
                                batch_size=cfg["batch_size"],
                                warmup_epochs=cfg["warmup_epochs"],
                            )
                        else:
                            model = create_gnn_model(model_name, input_dim, device)
                            n_params = sum(p.numel() for p in model.parameters())
                            if hasattr(model, 'set_n_train'):
                                model.set_n_train(train_size)

                        if model_name in OFFICIAL_PROTOCOL_MODELS:
                            # GATES/TA-GATES: their published protocol
                            loss_fn = HingeRankingLoss(margin=0.1, max_compare_ratio=4.0)
                            model = train_gnn_model_gates_official(
                                model, train_n, device, loss_fn,
                            )
                        elif model_name not in FORGE_MODELS:
                            # Unified protocol (GIN, GAT, GCN)
                            loss_fn = HingeRankingLoss(margin=0.1)
                            model = train_gnn_model(
                                model, train_n, device, loss_fn,
                            )
                        metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)

                        del model
                        torch.cuda.empty_cache() if torch.cuda.is_available() else None

                    else:
                        # Baseline: use original (un-normalized) targets
                        train_targets = extract_targets(train_g)
                        test_targets = extract_targets(test_g)

                        baseline = create_baseline(model_name, seed)
                        metrics = evaluate_baseline_model(
                            baseline, train_g, train_targets, test_g, test_targets
                        )

                    wall_clock = time.time() - t_start

                    results[key] = {
                        "model": model_name,
                        "train_size": train_size,
                        "fraction": frac,
                        "seed": seed,
                        "metrics": {k: float(v) for k, v in metrics.items()},
                        "wall_clock_seconds": round(wall_clock, 2),
                        "n_params": n_params,
                    }
                    completed += 1

                except Exception as e:
                    log.warning(f"FAILED {key}: {e}")
                    results[key] = {
                        "model": model_name,
                        "train_size": train_size,
                        "fraction": frac,
                        "seed": seed,
                        "error": str(e),
                    }
                    completed += 1

                # Incremental save every 10 runs
                if completed % 10 == 0:
                    save_results(results, results_path)
                    pct = completed / total_runs * 100
                    log.info(
                        f"  Progress: {completed}/{total_runs} ({pct:.1f}%) "
                        f"[{skipped} resumed]  |  {model_name} size={train_size} seed={seed}"
                    )

    save_results(results, results_path)
    log.info(f"NB101 experiment complete. {completed} runs ({skipped} resumed).")
    return results


# ===================================================================
# Experiment 2: Ablation Study
# ===================================================================

def run_ablation_experiment(
    output_dir: str,
    seeds: int = DEFAULT_SEEDS,
    quick: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Run the NAS-Bench-101 ablation study.

    Ablation variants:
        1. Full FOIPredictor (FOI v1, op-only, bidir, hinge) -- default
        2. No bidirectional (forward only)
        3. Full features (11d instead of 5d op-only)
        4. MSE loss instead of hinge
        5. GIN baseline (no FOI)

    Training size fixed at 0.5% (~1906 architectures).

    Args:
        output_dir: Directory for saving results.
        seeds: Number of random seeds.
        quick: If True, use 2 seeds only.
        logger: Logger instance.

    Returns:
        Dictionary of ablation results.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("EXPERIMENT 2: Ablation Study")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_ablation.json")
    results = load_results(results_path)

    n_seeds = QUICK_SEEDS if quick else seeds
    graphs = load_nb101_graphs(logger=log)
    n_pool = len(graphs)
    train_size = max(10, int(n_pool * 0.005))  # 0.5%

    # Auto-K: compute once from graph topology
    forge_K = auto_K(graphs)
    log.info(f"Auto-K (ablation): {forge_K} layers (from graph diameter)")

    variants = [
        "forge_full",       # Full FORGE: BF + VN auto-gate + pair gating + shrinkage (reference)
        "no_bwd_flow",      # FORGE without backward flow (two-stream)
        "no_vn_gate",       # FORGE without VN auto-gate
        "no_pair",          # FORGE-scalar: base gate only (no pair residual)
        "no_bidir",         # FORGE forward-only (no reverse direction)
        "no_adapt",         # FOI with fixed pair gate (no adaptive shrinkage α or β)
        "no_beta",          # FORGE with α but no β (isolates hierarchical width shrinkage)
        "no_net2net",       # FORGE with random init (not zero-init residual)
        "mse_loss",         # FORGE with MSE loss instead of hinge
        "full_features",    # FORGE with 11d features instead of 5d op-only
        "tagates_baseline", # TA-GATES: iterative embedding refinement baseline
        "gates_baseline",   # GATES: post-agg dest-only gating baseline
        "gin_baseline",     # GIN: no operation gating at all
    ]

    log.info(f"Ablation training size: {train_size} (0.5% of {n_pool})")

    total_runs = len(variants) * n_seeds
    completed = 0
    skipped = 0

    for variant in variants:
        for seed in range(n_seeds):
            key = result_key(variant, train_size, seed)
            if is_done(results, key):
                skipped += 1
                completed += 1
                continue

            set_seed(seed)
            train_g, test_g = split_data(graphs, train_size, seed)

            try:
                use_op_only = variant != "full_features"
                use_hinge = variant != "mse_loss"
                # VN is used for all FORGE variants (auto-gate controls it)
                use_vn = variant in ("forge_full", "no_bwd_flow", "no_pair",
                                     "no_bidir", "no_adapt", "no_beta",
                                     "no_net2net", "mse_loss", "full_features",
                                     "no_vn_gate")

                # Prepare data
                if use_op_only:
                    train_g2 = make_op_only(train_g)
                    test_g2 = make_op_only(test_g)
                else:
                    train_g2 = [g.clone() for g in train_g]
                    test_g2 = [g.clone() for g in test_g]

                if use_vn:
                    train_g2 = add_virtual_node(train_g2)
                    test_g2 = add_virtual_node(test_g2)

                input_dim = train_g2[0].x.shape[1]
                num_ops = input_dim

                train_n, test_n, mu, sigma = z_normalize_targets(
                    train_g2, test_g2
                )

                # Create model based on variant
                if variant == "forge_full":
                    # Full FORGE: backward flow + VN auto-gate
                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=num_ops, dropout=0.1,
                        use_backward_flow=True, use_vn_auto_gate=True,
                    )
                elif variant == "no_bwd_flow":
                    # FORGE without backward flow (two-stream only)
                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=num_ops, dropout=0.1,
                        use_backward_flow=False, use_vn_auto_gate=True,
                    )
                elif variant == "no_vn_gate":
                    # FORGE without VN auto-gate (backward flow but no VN control)
                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=num_ops, dropout=0.1,
                        use_backward_flow=True, use_vn_auto_gate=False,
                    )
                elif variant == "no_pair":
                    # FORGE-scalar: destination-only gating, with BF + VN gate
                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=num_ops, dropout=0.1,
                        gate_mode=GateMode.SCALAR,
                        use_backward_flow=True, use_vn_auto_gate=True,
                    )
                elif variant == "no_bidir":
                    # No-bidirectional ablation: disables the reverse AFOI stream.
                    # Uses use_backward_flow=False to get a clean 2-stream (fwd+rev)
                    # architecture, then freezes all reverse-layer parameters so
                    # only the forward stream contributes learned representations.
                    # The reverse stream outputs are deterministic (from frozen
                    # init weights) rather than monkey-patching forward().
                    # NOTE: This is not a pure single-stream model — the MLP head
                    # still receives fwd+rev pooled features. A true forward-only
                    # model would require a dedicated 1-stream architecture variant
                    # in AFOIPredictor. This approach cleanly ablates learned
                    # reverse-direction information without breaking
                    # get_adaptive_regularization() or inflating capacity.
                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=num_ops, dropout=0.1,
                        use_backward_flow=False, use_vn_auto_gate=True,
                    )
                    # Freeze all reverse-layer parameters so only fwd stream learns
                    for param in model.rev_layers.parameters():
                        param.requires_grad = False
                elif variant == "no_net2net":
                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=num_ops, dropout=0.1,
                        use_backward_flow=True, use_vn_auto_gate=True,
                    )
                    # Randomize the pair residual init (break Net2Net)
                    for layer in list(model.fwd_layers) + list(model.rev_layers):
                        if hasattr(layer, 'pair_gate_mlp'):
                            nn.init.xavier_normal_(layer.pair_gate_mlp[-2].weight)
                elif variant == "no_beta":
                    # FORGE with α shrinkage but NO β (neuron width shrinkage disabled).
                    # Isolates the contribution of hierarchical width shrinkage.
                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=num_ops, dropout=0.1,
                        use_backward_flow=True, use_vn_auto_gate=True,
                    )
                    # Disable β: remove neuron_var tracking from all layers
                    for layer in list(model.fwd_layers) + list(model.rev_layers):
                        if hasattr(layer, 'log_C_width'):
                            del layer.log_C_width
                        if hasattr(layer, 'neuron_var'):
                            del layer.neuron_var
                        if hasattr(layer, 'neuron_var_count'):
                            del layer.neuron_var_count
                elif variant == "no_adapt":
                    model = FOIPredictor(
                        input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
                        num_layers=forge_K, num_ops=num_ops, dropout=0.1,
                    )
                elif variant == "gin_baseline":
                    model = GINPredictor(
                        input_dim=input_dim, hidden_dim=128, num_layers=5, dropout=0.1,
                    )
                elif variant == "tagates_baseline":
                    # NB-101 official config: 5 layers, 3 time steps, MLP=[200]
                    model = TAGATESPredictor(
                        input_dim=5, hidden_dim=128, op_embed_dim=48,
                        num_layers=5, time_steps=3, update_scale=0.1,
                        has_io_nodes=True, num_real_ops=3,
                        node_embed_dim=48, hid_dim=96, dropout=0.1,
                        mlp_dims=[200], use_sigmoid=True,
                    )
                elif variant == "gates_baseline":
                    model = GATESPredictor(
                        input_dim=5, hidden_dim=128, op_embed_dim=48,
                        num_layers=4, has_io_nodes=True,
                        num_real_ops=3, node_embed_dim=48,
                        hid_dim=96, dropout=0.1,
                    )
                elif variant in ("full_features", "mse_loss"):
                    # num_ops is always 5 for NB-101 (the number of op types),
                    # even when input_dim=11 (full features include structural
                    # features beyond the op one-hot). The model uses num_ops
                    # to slice the first 5 dims for op-type identification.
                    nb101_num_ops = len(ArchitectureGraph.OPERATIONS)  # 5
                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=nb101_num_ops, dropout=0.1,
                        use_backward_flow=True, use_vn_auto_gate=True,
                    )
                else:
                    raise ValueError(f"Unknown ablation variant: {variant}")

                n_params = sum(p.numel() for p in model.parameters())
                if hasattr(model, 'set_n_train'):
                    model.set_n_train(train_size)

                t_start = time.time()

                # Per-model training protocol (matches NB-101 main experiment):
                #   - GATES/TA-GATES baselines: their published official protocol
                #   - GIN baseline: unified protocol (defaults)
                #   - All FORGE variants: auto_training_config (self-configuring)
                if variant == "gates_baseline" or variant == "tagates_baseline":
                    loss_fn = HingeRankingLoss(margin=0.1, max_compare_ratio=4.0)
                    model = train_gnn_model_gates_official(
                        model, train_n, device, loss_fn,
                    )
                elif variant == "gin_baseline":
                    loss_fn = HingeRankingLoss(margin=0.1)
                    model = train_gnn_model(model, train_n, device, loss_fn)
                else:
                    # FORGE variant: use auto_training_config
                    cfg = auto_training_config(train_size, n_params)
                    # Apply auto-dropout to all layers
                    for m in model.modules():
                        if isinstance(m, nn.Dropout):
                            m.p = cfg["dropout"]
                    loss_fn = HingeRankingLoss(margin=0.2) if use_hinge else nn.MSELoss()
                    model = train_gnn_model(
                        model, train_n, device, loss_fn,
                        max_epochs=cfg["epochs"],
                        weight_decay=cfg["weight_decay"],
                        batch_size=cfg["batch_size"],
                        warmup_epochs=cfg["warmup_epochs"],
                    )

                metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)
                wall_clock = time.time() - t_start

                results[key] = {
                    "variant": variant,
                    "train_size": train_size,
                    "seed": seed,
                    "metrics": {k: float(v) for k, v in metrics.items()},
                    "wall_clock_seconds": round(wall_clock, 2),
                    "n_params": n_params,
                }
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None

            except Exception as e:
                log.warning(f"FAILED {key}: {e}")
                results[key] = {
                    "variant": variant,
                    "train_size": train_size,
                    "seed": seed,
                    "error": str(e),
                }

            completed += 1
            if completed % 5 == 0:
                save_results(results, results_path)
                log.info(
                    f"  Ablation progress: {completed}/{total_runs} "
                    f"[{skipped} resumed]  |  {variant} seed={seed}"
                )

    save_results(results, results_path)
    log.info(f"Ablation experiment complete. {completed} runs ({skipped} resumed).")

    # --- "Less is More" multi-size feature comparison ---
    # Tests whether op-only features outperform full features across data regimes.
    # Runs FORGE with op-only (5d) vs full features (11d) at multiple training sizes.
    log.info("\n--- Less-is-More: feature ablation across training sizes ---")
    lim_fractions = [0.0005, 0.001, 0.005, 0.01]  # 0.05%, 0.1%, 0.5%, 1%
    lim_seeds = QUICK_SEEDS if quick else min(seeds, 20)
    nb101_num_ops = len(ArchitectureGraph.OPERATIONS)  # 5

    for frac in lim_fractions:
        lim_train_size = max(10, int(n_pool * frac))
        for feat_mode in ("op_only", "full_features"):
            for seed in range(lim_seeds):
                key = result_key(f"lim_{feat_mode}", lim_train_size, seed)
                if is_done(results, key):
                    continue

                set_seed(seed)
                train_g, test_g = split_data(graphs, lim_train_size, seed)

                try:
                    if feat_mode == "op_only":
                        tr = make_op_only(train_g)
                        te = make_op_only(test_g)
                        feat_num_ops = nb101_num_ops
                    else:
                        tr = [g.clone() for g in train_g]
                        te = [g.clone() for g in test_g]
                        feat_num_ops = nb101_num_ops  # ops always in first 5 dims

                    train_n, test_n, mu, sigma = z_normalize_targets(tr, te)
                    input_dim = train_n[0].x.shape[1]

                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=feat_num_ops, dropout=0.1,
                    )
                    if hasattr(model, 'set_n_train'):
                        model.set_n_train(lim_train_size)

                    t_start = time.time()
                    loss_fn = HingeRankingLoss(margin=0.2)
                    n_params_lim = sum(p.numel() for p in model.parameters())
                    cfg = auto_training_config(lim_train_size, n_params_lim)
                    # Apply auto-dropout to all layers
                    for m in model.modules():
                        if isinstance(m, nn.Dropout):
                            m.p = cfg["dropout"]
                    model = train_gnn_model(
                        model, train_n, device, loss_fn,
                        max_epochs=cfg["epochs"],
                        weight_decay=cfg["weight_decay"],
                        batch_size=cfg["batch_size"],
                        warmup_epochs=cfg["warmup_epochs"],
                    )
                    metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)

                    results[key] = {
                        "variant": f"lim_{feat_mode}",
                        "train_size": lim_train_size,
                        "seed": seed,
                        "fraction": frac,
                        "feature_dim": input_dim,
                        "metrics": {k: float(v) for k, v in metrics.items()},
                        "wall_clock_seconds": round(time.time() - t_start, 2),
                        "n_params": sum(p.numel() for p in model.parameters()),
                    }
                    del model

                except Exception as e:
                    log.warning(f"FAILED {key}: {e}")
                    results[key] = {
                        "variant": f"lim_{feat_mode}",
                        "train_size": lim_train_size,
                        "seed": seed,
                        "error": str(e),
                    }

                save_results(results, results_path)

        log.info(f"  Less-is-More: frac={frac*100:.2f}% (N={lim_train_size}) done")

    log.info("Less-is-More feature ablation complete.")

    # --- Conceptor C sensitivity analysis ---
    # Tests whether C=10 is optimal and how sensitive performance is to C.
    # Runs FORGE at multiple C values and multiple training sizes on NB-101.
    log.info("\n--- Conceptor C sensitivity analysis ---")
    c_values = [1.0, 5.0, 10.0, 20.0, 50.0]
    c_fractions = [0.0005, 0.001, 0.005, 0.01]  # 0.05%, 0.1%, 0.5%, 1%
    c_seeds = QUICK_SEEDS if quick else min(seeds, 20)

    for c_val in c_values:
        for frac in c_fractions:
            c_train_size = max(10, int(n_pool * frac))
            for seed in range(c_seeds):
                key = result_key(f"conceptor_C{c_val:.0f}", c_train_size, seed)
                if is_done(results, key):
                    continue

                set_seed(seed)
                train_g, test_g = split_data(graphs, c_train_size, seed)

                try:
                    tr = make_op_only(train_g)
                    te = make_op_only(test_g)
                    tr = add_virtual_node(tr)
                    te = add_virtual_node(te)
                    train_n, test_n, mu, sigma = z_normalize_targets(tr, te)
                    input_dim = train_n[0].x.shape[1]

                    model = AFOIPredictor(
                        input_dim=input_dim,
                        num_layers=forge_K, num_ops=input_dim, dropout=0.1,
                        conceptor_C=c_val,
                    )
                    if hasattr(model, 'set_n_train'):
                        model.set_n_train(c_train_size)

                    t_start = time.time()
                    loss_fn = HingeRankingLoss(margin=0.2)
                    n_params_c = sum(p.numel() for p in model.parameters())
                    cfg = auto_training_config(c_train_size, n_params_c)
                    # Apply auto-dropout to all layers
                    for m in model.modules():
                        if isinstance(m, nn.Dropout):
                            m.p = cfg["dropout"]
                    model = train_gnn_model(
                        model, train_n, device, loss_fn,
                        max_epochs=cfg["epochs"],
                        weight_decay=cfg["weight_decay"],
                        batch_size=cfg["batch_size"],
                        warmup_epochs=cfg["warmup_epochs"],
                    )
                    metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)

                    results[key] = {
                        "variant": f"conceptor_C{c_val:.0f}",
                        "conceptor_C": c_val,
                        "train_size": c_train_size,
                        "fraction": frac,
                        "seed": seed,
                        "metrics": {k2: float(v2) for k2, v2 in metrics.items()},
                        "wall_clock_seconds": round(time.time() - t_start, 2),
                        "n_params": sum(p.numel() for p in model.parameters()),
                    }
                    del model

                except Exception as e:
                    log.warning(f"FAILED {key}: {e}")
                    results[key] = {
                        "variant": f"conceptor_C{c_val:.0f}",
                        "conceptor_C": c_val,
                        "train_size": c_train_size,
                        "seed": seed,
                        "error": str(e),
                    }

                save_results(results, results_path)

        log.info(f"  C sensitivity: C={c_val:.0f} done")

    log.info("Conceptor C sensitivity analysis complete.")
    return results


# ===================================================================
# Experiment 3: NAS-Bench-201 Cross-Dataset
# ===================================================================

def run_nb201_experiment(
    output_dir: str,
    seeds: int = DEFAULT_SEEDS,
    quick: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Run the NAS-Bench-201 cross-dataset experiment.

    Models: FOIPredictor, GINPredictor, RF
    Datasets: CIFAR-10, CIFAR-100, ImageNet-16-120
    Training sizes: [50, 100, 200, 500]

    Args:
        output_dir: Directory for saving results.
        seeds: Number of random seeds.
        quick: If True, use 2 seeds and 2 training sizes.
        logger: Logger instance.

    Returns:
        Dictionary of NB201 results.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("EXPERIMENT 3: NAS-Bench-201 Cross-Dataset")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_nb201.json")
    results = load_results(results_path)

    n_seeds = QUICK_SEEDS if quick else seeds
    train_sizes = QUICK_NB201_SIZES if quick else NB201_TRAIN_SIZES

    # Per-model protocols (matches NB-101 main):
    #   - FORGE variants: auto_training_config
    #   - GATES_OFFICIAL / TA_GATES_OFFICIAL: published protocol
    #   - GIN: unified protocol
    gnn_models = ["AFOI_BF", "AFOI", "TA_GATES_OFFICIAL", "GATES_OFFICIAL", "GIN"]
    baseline_models = ["RF"]
    all_models = gnn_models + baseline_models
    OFFICIAL_PROTOCOL_MODELS = {"GATES_OFFICIAL", "GATES_OFFICIAL_VN", "TA_GATES_OFFICIAL"}

    total_runs = len(NB201_DATASETS) * len(all_models) * len(train_sizes) * n_seeds
    completed = 0
    skipped = 0

    for ds_name in NB201_DATASETS:
        log.info(f"\n--- NB201 Dataset: {ds_name} ---")
        graphs = load_nb201_graphs(ds_name, logger=log)
        log.info(f"  Loaded {len(graphs)} architectures for {ds_name}")

        # Auto-K: compute once per dataset from graph topology
        forge_K = auto_K(graphs)
        log.info(f"  Auto-K ({ds_name}): {forge_K} layers (from graph diameter)")

        for train_size in train_sizes:
            for model_name in all_models:
                for seed in range(n_seeds):
                    key = result_key(f"{model_name}_{ds_name}", train_size, seed)
                    if is_done(results, key):
                        skipped += 1
                        completed += 1
                        continue

                    set_seed(seed)
                    train_g, test_g = split_data(
                        graphs, train_size, seed, test_fraction=0.10,
                    )

                    try:
                        if model_name in gnn_models:
                            # NB201 already has 5-dim op features
                            tr, te = train_g, test_g

                            # VN models need virtual node added
                            if model_name in VN_MODELS:
                                tr = add_virtual_node(tr)
                                te = add_virtual_node(te)

                            train_n, test_n, mu, sigma = z_normalize_targets(
                                tr, te
                            )
                            input_dim = train_n[0].x.shape[1]
                            t_start = time.time()
                            # NB-201: no distinguished input/output nodes
                            if model_name in FORGE_MODELS:
                                model = create_gnn_model(
                                    model_name, input_dim, device,
                                    has_io_nodes=False, num_layers=forge_K, dropout=0.1,
                                )
                            else:
                                model = create_gnn_model(model_name, input_dim, device, has_io_nodes=False)
                            n_params = sum(p.numel() for p in model.parameters())

                            if hasattr(model, 'set_n_train'):
                                model.set_n_train(train_size)

                            if model_name in OFFICIAL_PROTOCOL_MODELS:
                                loss_fn = HingeRankingLoss(margin=0.1, max_compare_ratio=4.0)
                                model = train_gnn_model_gates_official(
                                    model, train_n, device, loss_fn,
                                )
                            elif model_name in FORGE_MODELS:
                                cfg = auto_training_config(train_size, n_params)
                                # Apply auto-dropout to all layers
                                for m in model.modules():
                                    if isinstance(m, nn.Dropout):
                                        m.p = cfg["dropout"]
                                loss_fn = HingeRankingLoss(margin=0.2)
                                model = train_gnn_model(
                                    model, train_n, device, loss_fn,
                                    max_epochs=cfg["epochs"],
                                    weight_decay=cfg["weight_decay"],
                                    batch_size=cfg["batch_size"],
                                    warmup_epochs=cfg["warmup_epochs"],
                                )
                            else:
                                loss_fn = HingeRankingLoss(margin=0.1)
                                model = train_gnn_model(
                                    model, train_n, device, loss_fn,
                                )
                            metrics = evaluate_gnn_model(
                                model, test_n, device, mu, sigma,
                            )
                            wall_clock = time.time() - t_start
                            del model
                            torch.cuda.empty_cache() if torch.cuda.is_available() else None
                        else:
                            t_start = time.time()
                            n_params = 0
                            train_targets = extract_targets(train_g)
                            test_targets = extract_targets(test_g)
                            baseline = create_baseline(model_name, seed)
                            metrics = evaluate_baseline_model(
                                baseline, train_g, train_targets, test_g, test_targets
                            )
                            wall_clock = time.time() - t_start

                        results[key] = {
                            "model": model_name,
                            "dataset": ds_name,
                            "train_size": train_size,
                            "seed": seed,
                            "metrics": {k: float(v) for k, v in metrics.items()},
                            "wall_clock_seconds": round(wall_clock, 2),
                            "n_params": n_params,
                        }

                    except Exception as e:
                        log.warning(f"FAILED {key}: {e}")
                        results[key] = {
                            "model": model_name,
                            "dataset": ds_name,
                            "train_size": train_size,
                            "seed": seed,
                            "error": str(e),
                        }

                    completed += 1
                    if completed % 10 == 0:
                        save_results(results, results_path)
                        log.info(
                            f"  NB201 progress: {completed}/{total_runs} "
                            f"[{skipped} resumed]  |  {ds_name}/{model_name} "
                            f"N={train_size} seed={seed}"
                        )

    save_results(results, results_path)
    log.info(f"NB201 experiment complete. {completed} runs ({skipped} resumed).")
    return results


# ===================================================================
# Experiment 4: Ensemble
# ===================================================================

def run_ensemble_experiment(
    output_dir: str,
    seeds: int = DEFAULT_SEEDS,
    quick: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Comparative ensemble + uncertainty quantification experiment.

    Trains individual models of BOTH FORGE+VN and GATES, then evaluates:
    1. Ensemble KT vs ensemble size (Option B: who benefits more?)
    2. Prediction uncertainty calibration (Option C: whose confidence is trustworthy?)

    Key questions answered:
    - Does 1 FORGE model beat 10 GATES models?
    - Is FORGE's ensemble disagreement correlated with actual prediction error?
    - Is the adaptive gate's signal-to-noise estimation reflected in prediction reliability?

    Models compared: FORGE+VN vs GATES (baseline)
    Training size: 0.5% (~2118 architectures)
    Seeds: 10 per model (quick: 2)
    Ensemble sizes: 1, 3, 5, 10

    Args:
        output_dir: Directory for saving results.
        seeds: Number of individual model seeds per model type.
        quick: If True, use 2 seeds only.
        logger: Logger instance.

    Returns:
        Dictionary of ensemble and uncertainty results.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("EXPERIMENT 4: Comparative Ensemble + Uncertainty")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_ensemble.json")
    results = load_results(results_path)

    n_seeds = QUICK_SEEDS if quick else min(seeds, 15)  # 15 seeds per model
    graphs = load_nb101_graphs(logger=log)
    n_pool = len(graphs)
    train_size = max(10, int(n_pool * 0.005))  # 0.5%

    # Auto-K: compute once from graph topology
    forge_K = auto_K(graphs)
    log.info(f"Auto-K (ensemble): {forge_K} layers (from graph diameter)")

    # Models to compare
    model_configs = {
        "FORGE_VN": {
            "create": lambda dim, _k=forge_K: AFOIPredictor(
                input_dim=dim,
                num_layers=_k, num_ops=dim, dropout=0.1,
            ),
            "use_vn": True,
            "is_forge": True,
        },
        "GATES": {
            "create": lambda dim: GATESPredictor(
                input_dim=dim, hidden_dim=128, op_embed_dim=48,
                num_layers=4, has_io_nodes=True,
                num_real_ops=3, node_embed_dim=48,  # NB-101: always 3 real ops
                hid_dim=96, dropout=0.1,
            ),
            "use_vn": False,
            "is_forge": False,
        },
    }

    # Phase 1: Train individual models and store test predictions
    for model_name, cfg in model_configs.items():
        preds_key = f"predictions_{model_name}"
        if preds_key not in results:
            results[preds_key] = {}

        log.info(f"\nTraining {n_seeds} {model_name} models (N={train_size})...")

        for seed in range(n_seeds):
            seed_key = f"seed_{seed}"
            existing = results[preds_key].get(seed_key)
            if existing is not None and isinstance(existing, dict) and 'error' not in existing:
                log.info(f"  {model_name} seed {seed}: already computed (resume)")
                continue

            set_seed(seed)
            train_g, test_g = split_data(graphs, train_size, seed)

            train_op = make_op_only(train_g)
            test_op = make_op_only(test_g)

            if cfg["use_vn"]:
                train_op = add_virtual_node(train_op)
                test_op = add_virtual_node(test_op)

            train_n, test_n, mu, sigma = z_normalize_targets(
                train_op, test_op
            )

            input_dim = train_n[0].x.shape[1]
            model = cfg["create"](input_dim)
            if hasattr(model, 'set_n_train'):
                model.set_n_train(train_size)

            t_start = time.time()
            n_params = sum(p.numel() for p in model.parameters())

            if cfg.get("is_forge", False):
                loss_fn = HingeRankingLoss(margin=0.2)
                # FORGE: auto-configured training
                tcfg = auto_training_config(train_size, n_params)
                # Apply auto-dropout to all layers
                for m in model.modules():
                    if isinstance(m, nn.Dropout):
                        m.p = tcfg["dropout"]
                model = train_gnn_model(
                    model, train_n, device, loss_fn,
                    max_epochs=tcfg["epochs"],
                    weight_decay=tcfg["weight_decay"],
                    batch_size=tcfg["batch_size"],
                    warmup_epochs=tcfg["warmup_epochs"],
                )
            else:
                # GATES: published protocol (200 epochs, flat LR, max_compare_ratio=4.0)
                loss_fn = HingeRankingLoss(margin=0.1, max_compare_ratio=4.0)
                model = train_gnn_model_gates_official(model, train_n, device, loss_fn)

            # Get de-normalized predictions
            hw = _get_hw()
            dl_kwargs = get_dataloader_kwargs(hw)
            loader = DataLoader(test_n, batch_size=hw.optimal_batch_size, shuffle=False, **dl_kwargs)
            model.eval()
            preds_list = []
            with torch.no_grad():
                for batch in loader:
                    batch = batch.to(device)
                    p = model(batch).squeeze(-1)
                    preds_list.append(p.cpu().numpy())
            raw_preds = np.concatenate(preds_list) * sigma + mu

            results[preds_key][seed_key] = {
                "predictions": raw_preds.tolist(),
                "test_targets": extract_targets(test_g).tolist(),
                "wall_clock_seconds": round(time.time() - t_start, 2),
            }

            del model
            log.info(f"  {model_name} seed {seed}: done ({time.time()-t_start:.0f}s)")
            save_results(results, results_path)

    # Phase 2: Comparative ensemble evaluation
    log.info("\nEvaluating ensemble combinations...")
    ensemble_sizes = [1, 3, 5, 10] if not quick else [1, 2]

    ensemble_comparison = {}
    for model_name in model_configs:
        preds_key = f"predictions_{model_name}"
        model_preds = results.get(preds_key, {})

        for ens_size in ensemble_sizes:
            if ens_size > n_seeds:
                continue

            # Average multiple non-overlapping groups
            ens_metrics_list = []
            n_groups = n_seeds // ens_size

            for g_idx in range(n_groups):
                member_seeds = list(range(g_idx * ens_size, (g_idx + 1) * ens_size))

                all_preds = []
                targets = None
                for s in member_seeds:
                    data = model_preds.get(f"seed_{s}")
                    if data is None:
                        break
                    all_preds.append(np.array(data["predictions"]))
                    if targets is None:
                        targets = np.array(data["test_targets"])

                if len(all_preds) < ens_size or targets is None:
                    continue

                # Ensemble mean prediction
                ens_pred = np.mean(all_preds, axis=0)
                m = compute_metrics(ens_pred, targets)

                # Uncertainty: ensemble disagreement (std across members)
                ens_std = np.std(all_preds, axis=0)
                abs_error = np.abs(ens_pred - targets)

                # Calibration: correlation between uncertainty and error
                if np.std(ens_std) > 1e-10 and np.std(abs_error) > 1e-10:
                    from scipy.stats import spearmanr
                    unc_corr, unc_p = spearmanr(ens_std, abs_error)
                else:
                    unc_corr, unc_p = 0.0, 1.0

                ens_metrics_list.append({
                    **{k: float(v) for k, v in m.items()},
                    "mean_uncertainty": float(np.mean(ens_std)),
                    "uncertainty_error_correlation": float(unc_corr),
                    "uncertainty_error_p_value": float(unc_p),
                })

            key = f"{model_name}_ensemble_{ens_size}"
            ensemble_comparison[key] = ens_metrics_list

    results["ensemble_comparison"] = ensemble_comparison

    # Phase 3: Summary
    log.info("\n--- Ensemble Comparison Summary ---")
    for model_name in model_configs:
        log.info(f"  {model_name}:")
        for ens_size in ensemble_sizes:
            key = f"{model_name}_ensemble_{ens_size}"
            metrics_list = ensemble_comparison.get(key, [])
            if metrics_list:
                kts = [m["kendall_tau"] for m in metrics_list]
                corrs = [m["uncertainty_error_correlation"] for m in metrics_list]
                log.info(
                    f"    Ensemble {ens_size}: KT={np.mean(kts):.4f} "
                    f"unc_corr={np.mean(corrs):.3f}"
                )

    save_results(results, results_path)
    log.info("Ensemble + uncertainty experiment complete.")
    return results


# ===================================================================
# Experiment 5: Adaptive Gate Diagnostics
# ===================================================================

def run_diagnostics_experiment(
    output_dir: str,
    seeds: int = DEFAULT_SEEDS,
    quick: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Validate the adaptive gate's theoretical properties.

    Produces:
    1. Conceptor alpha vs N plot (core theory validation)
    2. Effective complexity vs N (number of active dimensions)
    3. ~63% variance decomposition (operation vs topology)

    This experiment directly validates Sections 2-3 of FORGE_THEORY.md.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("EXPERIMENT 5: Adaptive Gate Diagnostics")
    log.info("=" * 70)

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_diagnostics.json")
    results = load_results(results_path)

    n_seeds = QUICK_SEEDS if quick else min(seeds, 10)  # 10 seeds sufficient
    graphs = load_nb101_graphs(logger=log)
    n_pool = len(graphs)

    # Auto-K: compute once from graph topology
    forge_K = auto_K(graphs)
    log.info(f"Auto-K (diagnostics): {forge_K} layers (from graph diameter)")

    # --- Part 1: Conceptor alpha vs N ---
    log.info("\n--- Part 1: Conceptor alpha vs training size ---")
    fracs = QUICK_FRACTIONS if quick else GATES_FRACTIONS

    for frac in fracs:
        train_size = max(10, int(n_pool * frac))

        for seed in range(n_seeds):
            key = f"conceptor__size{train_size}__seed{seed}"
            if key in results:
                continue

            set_seed(seed)
            train_g, test_g = split_data(graphs, train_size, seed)
            train_op = make_op_only(train_g)
            test_op = make_op_only(test_g)

            # Add VN
            train_vn = add_virtual_node(train_op)
            test_vn = add_virtual_node(test_op)
            train_n, test_n, mu, sigma = z_normalize_targets(
                train_vn, test_vn
            )

            model = AFOIPredictor(
                input_dim=6,
                num_layers=forge_K, num_ops=6, dropout=0.1,
            ).to(device)
            model.set_n_train(train_size)

            n_params = sum(p.numel() for p in model.parameters())
            cfg = auto_training_config(train_size, n_params)
            # Apply auto-dropout to all layers
            for m in model.modules():
                if isinstance(m, nn.Dropout):
                    m.p = cfg["dropout"]

            loss_fn = HingeRankingLoss(margin=0.2)
            model = train_gnn_model(
                model, train_n, device, loss_fn,
                max_epochs=cfg["epochs"],
                weight_decay=cfg["weight_decay"],
                batch_size=cfg["batch_size"],
                warmup_epochs=cfg["warmup_epochs"],
            )
            metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)

            # Extract diagnostics
            diag = model.get_complexity_diagnostics()
            # Average conceptor across all layers
            layer_conceptors = []
            layer_active = []
            for lname, ldata in diag.get("layers", {}).items():
                if "mean_conceptor" in ldata:
                    layer_conceptors.append(ldata["mean_conceptor"])
                    layer_active.append(ldata.get("active_dims", 0))

            results[key] = {
                "train_size": train_size,
                "fraction": frac,
                "seed": seed,
                "kendall_tau": float(metrics["kendall_tau"]),
                "mean_conceptor": float(np.mean(layer_conceptors)) if layer_conceptors else 0,
                "active_dims": float(np.mean(layer_active)) if layer_active else 0,
                "total_dims": diag.get("layers", {}).get("fwd_0", {}).get("total_dims", 96),
            }

            del model
            save_results(results, results_path)

        log.info(f"  N={train_size}: mean_conceptor={np.mean([r['mean_conceptor'] for k,r in results.items() if r.get('train_size')==train_size]):.4f}")

    # --- Part 2: ~63% Variance Decomposition ---
    log.info("\n--- Part 2: Operation vs Topology variance decomposition ---")
    if "variance_decomposition" not in results:
        log.info("  Computing variance decomposition across topology groups...")
        # Group architectures by topology (same adjacency, different ops)
        from collections import defaultdict
        topo_groups = defaultdict(list)

        for g in graphs[:50000]:  # use first 50K for efficiency
            # Create topology key from adjacency only
            adj_key = tuple(g.edge_index[0].tolist()) + tuple(g.edge_index[1].tolist())
            topo_groups[adj_key].append(g.y.item())

        # Filter groups with enough members
        valid_groups = {k: v for k, v in topo_groups.items() if len(v) >= 10}
        log.info(f"  Found {len(valid_groups)} topology groups with 10+ members")

        if valid_groups:
            # Standard one-way ANOVA decomposition:
            # SS_total = Σ_i (x_i - x̄)²
            # SS_within = Σ_g Σ_i (x_gi - x̄_g)²  (due to ops within same topology)
            # SS_between = Σ_g n_g (x̄_g - x̄)²    (due to topology differences)
            # SS_total = SS_within + SS_between
            all_accs = []
            for group_accs in valid_groups.values():
                all_accs.extend(group_accs)
            grand_mean = np.mean(all_accs)
            n_total = len(all_accs)

            ss_within = 0.0
            ss_between = 0.0
            for group_accs in valid_groups.values():
                group_arr = np.array(group_accs)
                group_mean = group_arr.mean()
                n_g = len(group_arr)
                ss_within += np.sum((group_arr - group_mean) ** 2)
                ss_between += n_g * (group_mean - grand_mean) ** 2

            ss_total = np.sum((np.array(all_accs) - grand_mean) ** 2)

            # Standard one-way ANOVA: SS decomposition + F-test
            # Grouping factor: topology. Within-group variation: operation choice.
            n_groups = len(valid_groups)
            df_between = n_groups - 1
            df_within = n_total - n_groups
            ms_between = ss_between / max(df_between, 1)
            ms_within = ss_within / max(df_within, 1)
            f_statistic = ms_between / max(ms_within, 1e-10)

            # p-value from the F-distribution
            from scipy.stats import f as f_dist
            p_value = 1.0 - f_dist.cdf(f_statistic, df_between, df_within)

            # eta-squared: proportion of variance explained by topology
            # (1 - eta_sq) = proportion explained by operations within topology
            eta_squared = ss_between / max(ss_total, 1e-10)
            op_variance_ratio = 1.0 - eta_squared  # = ss_within / ss_total

            results["variance_decomposition"] = {
                "n_groups": n_groups,
                "n_architectures": n_total,
                "ss_total": float(ss_total),
                "ss_within_ops": float(ss_within),
                "ss_between_topology": float(ss_between),
                "df_between": df_between,
                "df_within": df_within,
                "ms_between": float(ms_between),
                "ms_within": float(ms_within),
                "f_statistic": float(f_statistic),
                "p_value": float(p_value),
                "eta_squared_topology": float(eta_squared),
                "operation_variance_ratio": float(op_variance_ratio),
                "sanity_check_ss": float(abs(ss_within + ss_between - ss_total)),
            }
            save_results(results, results_path)
            log.info(f"  ANOVA: F({df_between},{df_within}) = {f_statistic:.1f}, p < {p_value:.2e}")
            log.info(f"  Operation variance ratio (1 - eta^2): {op_variance_ratio:.3f}")
            log.info(f"  Topology variance ratio (eta^2): {eta_squared:.3f}")

    log.info("Diagnostics experiment complete.")
    return results


# ===================================================================
# Experiment 6: NAS-Bench-301 (DARTS Search Space)
# ===================================================================

def run_nb301_experiment(
    output_dir: str,
    seeds: int = DEFAULT_SEEDS,
    quick: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Run NAS-Bench-301 cross-search-space validation.

    Tests FORGE on the DARTS search space (~10^18 architectures) via
    surrogate predictions. Validates that pair-conditioned gating and
    the adaptive mechanism scale to 8 operation types and larger cells.

    Requires: pip install nasbench301 + downloaded surrogate models.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("EXPERIMENT 6: NAS-Bench-301 (DARTS Search Space)")
    log.info("=" * 70)

    try:
        from gnn_nas.data.nasbench301 import load_nb301_graphs, DARTS_NUM_OPS
    except ImportError:
        log.warning("NAS-Bench-301 not available. Skipping. Install: pip install nasbench301")
        return {}

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_nb301.json")
    results = load_results(results_path)

    n_seeds = QUICK_SEEDS if quick else min(seeds, 15)
    n_samples = 1000 if quick else 10000

    # NB301 has 7 ops + 3 special types = 10 node types
    total_types = DARTS_NUM_OPS + 3  # 10
    gnn_models = ["AFOI_BF", "AFOI", "TA_GATES_OFFICIAL", "GATES_OFFICIAL", "GIN"]
    OFFICIAL_PROTOCOL_MODELS = {"GATES_OFFICIAL", "GATES_OFFICIAL_VN", "TA_GATES_OFFICIAL"}
    train_sizes = [500, 1000, 2000] if not quick else [500]

    surrogate_dir = os.path.join(str(PROJECT_ROOT), "data", "raw", "nb301")
    if not os.path.exists(surrogate_dir):
        log.warning(f"NB-301 surrogate models not found at {surrogate_dir}. Skipping.")
        return {}

    # Sample architectures
    graphs = load_nb301_graphs(surrogate_dir, n_samples=n_samples, seed=0, logger=log)
    n_pool = len(graphs)
    log.info(f"NB-301 pool: {n_pool} sampled architectures")

    # Auto-K: compute once from graph topology
    forge_K = auto_K(graphs)
    log.info(f"Auto-K (NB-301): {forge_K} layers (from graph diameter)")

    for train_size in train_sizes:
        log.info(f"\n--- NB-301 training size: {train_size} ---")
        for model_name in gnn_models:
            for seed in range(n_seeds):
                key = result_key(model_name, train_size, seed)
                if is_done(results, key):
                    continue

                set_seed(seed)
                train_g, test_g = split_data(graphs, train_size, seed)

                # VN for VN models
                if model_name in VN_MODELS:
                    train_g = add_virtual_node(train_g, num_real_ops=total_types)
                    test_g = add_virtual_node(test_g, num_real_ops=total_types)

                train_n, test_n, mu, sigma = z_normalize_targets(
                    train_g, test_g
                )

                input_dim = train_n[0].x.shape[1]
                num_ops = input_dim

                try:
                    t_start = time.time()
                    # NB-301 DARTS: io nodes exist but at non-standard indices; use unified mode
                    if model_name in FORGE_MODELS:
                        model = create_gnn_model(
                            model_name, input_dim, device,
                            has_io_nodes=False, num_layers=forge_K, dropout=0.1,
                        )
                    else:
                        model = create_gnn_model(model_name, input_dim, device, has_io_nodes=False)
                    n_params = sum(p.numel() for p in model.parameters())
                    if hasattr(model, 'set_n_train'):
                        model.set_n_train(train_size)

                    if model_name in OFFICIAL_PROTOCOL_MODELS:
                        loss_fn = HingeRankingLoss(margin=0.1, max_compare_ratio=4.0)
                        model = train_gnn_model_gates_official(
                            model, train_n, device, loss_fn,
                        )
                    elif model_name in FORGE_MODELS:
                        cfg = auto_training_config(train_size, n_params)
                        # Apply auto-dropout to all layers
                        for m in model.modules():
                            if isinstance(m, nn.Dropout):
                                m.p = cfg["dropout"]
                        loss_fn = HingeRankingLoss(margin=0.2)
                        model = train_gnn_model(
                            model, train_n, device, loss_fn,
                            max_epochs=cfg["epochs"],
                            weight_decay=cfg["weight_decay"],
                            batch_size=cfg["batch_size"],
                            warmup_epochs=cfg["warmup_epochs"],
                        )
                    else:
                        loss_fn = HingeRankingLoss(margin=0.1)
                        model = train_gnn_model(model, train_n, device, loss_fn)
                    metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)

                    results[key] = {
                        "model": model_name,
                        "train_size": train_size,
                        "seed": seed,
                        "benchmark": "nb301",
                        "metrics": {k: float(v) for k, v in metrics.items()},
                        "wall_clock_seconds": round(time.time() - t_start, 2),
                        "n_params": n_params,
                    }
                    del model
                except Exception as e:
                    log.warning(f"FAILED {key}: {e}")
                    results[key] = {"model": model_name, "train_size": train_size,
                                    "seed": seed, "error": str(e)}

                save_results(results, results_path)

    log.info("NB-301 experiment complete.")
    return results


# ===================================================================
# Experiment 7: TransNAS-Bench-101 (Cross-Task Transfer)
# ===================================================================

def run_transnas_experiment(
    output_dir: str,
    seeds: int = DEFAULT_SEEDS,
    quick: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Run TransNAS-Bench-101 cross-task validation.

    Tests FORGE across 7 diverse tasks to validate that operation-pair
    interactions transfer across tasks. Key experiment for universality claims.

    Requires: pip install TransNASBench + downloaded data file.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("EXPERIMENT 7: TransNAS-Bench-101 (Cross-Task Transfer)")
    log.info("=" * 70)

    try:
        from gnn_nas.data.transnasbench import load_transnas_graphs, TRANS_TASKS
    except ImportError:
        log.warning("TransNAS-Bench not available. Skipping. Install: pip install TransNASBench")
        return {}

    device = get_device("auto")
    results_path = os.path.join(output_dir, "results_transnas.json")
    results = load_results(results_path)

    n_seeds = QUICK_SEEDS if quick else min(seeds, 15)
    data_path = os.path.join(str(PROJECT_ROOT), "data", "raw", "transnas", "transnas-bench_v10141024.pth")

    if not os.path.exists(data_path):
        log.warning(f"TransNAS data not found at {data_path}. Skipping.")
        return {}

    tasks = ["class_scene", "class_object", "autoencoder"] if quick else TRANS_TASKS
    gnn_models = ["AFOI_BF", "AFOI", "TA_GATES_OFFICIAL", "GATES_OFFICIAL", "GIN"]
    OFFICIAL_PROTOCOL_MODELS = {"GATES_OFFICIAL", "GATES_OFFICIAL_VN", "TA_GATES_OFFICIAL"}
    train_sizes = [200, 500] if quick else [100, 200, 500, 1000]

    for task in tasks:
        log.info(f"\n--- TransNAS task: {task} ---")
        try:
            graphs = load_transnas_graphs(data_path, task=task, logger=log)
        except Exception as e:
            log.warning(f"Failed to load task {task}: {e}")
            continue

        n_pool = len(graphs)

        # Auto-K: compute once per task from graph topology
        forge_K = auto_K(graphs)
        log.info(f"  Auto-K ({task}): {forge_K} layers (from graph diameter)")

        for train_size in train_sizes:
            if train_size >= n_pool * 0.8:
                continue  # skip if training size exceeds available data

            for model_name in gnn_models:
                for seed in range(n_seeds):
                    key = f"{model_name}__{task}__size{train_size}__seed{seed}"
                    if key in results:
                        continue

                    set_seed(seed)
                    train_g, test_g = split_data(graphs, train_size, seed)

                    # Apply op-only (TransNAS already has 5-dim features)
                    if model_name in VN_MODELS:
                        train_g = add_virtual_node(train_g)
                        test_g = add_virtual_node(test_g)

                    train_n, test_n, mu, sigma = z_normalize_targets(
                        train_g, test_g
                    )
                    input_dim = train_n[0].x.shape[1]

                    try:
                        t_start = time.time()
                        # TransNAS: no distinguished input/output nodes
                        if model_name in FORGE_MODELS:
                            model = create_gnn_model(
                                model_name, input_dim, device,
                                has_io_nodes=False, num_layers=forge_K, dropout=0.1,
                            )
                        else:
                            model = create_gnn_model(model_name, input_dim, device, has_io_nodes=False)
                        n_params = sum(p.numel() for p in model.parameters())
                        if hasattr(model, 'set_n_train'):
                            model.set_n_train(train_size)

                        if model_name in OFFICIAL_PROTOCOL_MODELS:
                            loss_fn = HingeRankingLoss(margin=0.1, max_compare_ratio=4.0)
                            model = train_gnn_model_gates_official(
                                model, train_n, device, loss_fn,
                            )
                        elif model_name in FORGE_MODELS:
                            cfg = auto_training_config(train_size, n_params)
                            # Apply auto-dropout to all layers
                            for m in model.modules():
                                if isinstance(m, nn.Dropout):
                                    m.p = cfg["dropout"]
                            loss_fn = HingeRankingLoss(margin=0.2)
                            model = train_gnn_model(
                                model, train_n, device, loss_fn,
                                max_epochs=cfg["epochs"],
                                weight_decay=cfg["weight_decay"],
                                batch_size=cfg["batch_size"],
                                warmup_epochs=cfg["warmup_epochs"],
                            )
                        else:
                            loss_fn = HingeRankingLoss(margin=0.1)
                            model = train_gnn_model(model, train_n, device, loss_fn)
                        metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)

                        results[key] = {
                            "model": model_name,
                            "task": task,
                            "train_size": train_size,
                            "seed": seed,
                            "benchmark": "transnas",
                            "metrics": {k: float(v) for k, v in metrics.items()},
                            "wall_clock_seconds": round(time.time() - t_start, 2),
                            "n_params": n_params,
                        }
                        del model
                    except Exception as e:
                        log.warning(f"FAILED {key}: {e}")
                        results[key] = {"model": model_name, "task": task,
                                        "train_size": train_size, "seed": seed,
                                        "error": str(e)}

                    save_results(results, results_path)

    log.info("TransNAS experiment complete.")
    return results


# ===================================================================
# Experiment 8: Downstream NAS
# ===================================================================

def run_downstream_nas_experiment(
    output_dir: str,
    seeds: int = DEFAULT_SEEDS,
    quick: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """
    Experiment 8: Downstream NAS evaluation.

    Demonstrates that FORGE's ranking improvements translate to finding
    better architectures in practice. For each predictor:
        1. Train on N=424 architectures (0.1% of NB-101)
        2. Rank all remaining architectures
        3. Measure precision@K (how many of predicted top-K are in true top-K)
        4. Report best architecture found and regret vs global optimum

    Evaluated on NB-101 (variable topology) and NB-201 CIFAR-100 (fixed topology).
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("EXPERIMENT 8: DOWNSTREAM NAS")
    log.info("=" * 70)

    from gnn_nas.search.predictor_nas import run_search_experiment

    results_path = os.path.join(output_dir, "results_downstream_nas.json")
    results = load_results(results_path)

    n_seeds = QUICK_SEEDS if quick else min(seeds, 20)
    hw = detect_hardware()
    device = hw.device

    search_models = ["AFOI_BF", "AFOI", "TA_GATES_OFFICIAL", "GATES_OFFICIAL", "GIN"]
    k_values = [10, 50, 100, 500]

    # ---- NB-101 downstream NAS ----
    log.info("Loading NB-101 for downstream NAS...")
    try:
        nb101_graphs = load_nb101_graphs(logger=log)
        nb101_graphs = make_op_only(nb101_graphs)
        n_pool = len(nb101_graphs)
        train_size = max(10, int(n_pool * 0.001))  # 0.1% = ~424

        # Auto-K: compute once from graph topology
        forge_K = auto_K(nb101_graphs)
        log.info(f"Auto-K (downstream NB-101): {forge_K} layers (from graph diameter)")

        for model_name in search_models:
            for seed in range(n_seeds):
                key = f"nb101__{model_name}__seed{seed}"
                if is_done(results, key):
                    continue

                log.info(f"  NAS search: NB-101 / {model_name} / seed {seed}")
                t_start = time.time()

                try:
                    set_seed(seed)
                    train_g, test_g = split_data(nb101_graphs, train_size, seed)

                    # Add VN if needed
                    needs_vn = model_name in VN_MODELS
                    if needs_vn:
                        train_g = add_virtual_node(train_g)
                        test_g = add_virtual_node(test_g)

                    train_n, test_n, mu, sigma = z_normalize_targets(train_g, test_g)
                    input_dim = train_n[0].x.shape[1]

                    if model_name in FORGE_MODELS:
                        model = create_gnn_model(
                            model_name, input_dim=input_dim, device=device,
                            has_io_nodes=True, num_layers=forge_K, dropout=0.1,
                        )
                    else:
                        model = create_gnn_model(model_name, input_dim=input_dim, device=device,
                                                 has_io_nodes=True)
                    if hasattr(model, 'set_n_train'):
                        model.set_n_train(train_size)

                    if model_name in ("GATES_OFFICIAL", "TA_GATES_OFFICIAL"):
                        loss_fn = HingeRankingLoss(margin=0.1)
                        model = train_gnn_model_gates_official(model, train_n, device, loss_fn)
                    elif model_name in FORGE_MODELS:
                        loss_fn = HingeRankingLoss(margin=0.2)
                        n_params = sum(p.numel() for p in model.parameters())
                        cfg = auto_training_config(train_size, n_params)
                        # Apply auto-dropout to all layers
                        for m in model.modules():
                            if isinstance(m, nn.Dropout):
                                m.p = cfg["dropout"]
                        model = train_gnn_model(
                            model, train_n, device, loss_fn,
                            max_epochs=cfg["epochs"],
                            weight_decay=cfg["weight_decay"],
                            batch_size=cfg["batch_size"],
                            warmup_epochs=cfg["warmup_epochs"],
                        )
                    else:
                        loss_fn = HingeRankingLoss(margin=0.1)
                        model = train_gnn_model(model, train_n, device, loss_fn)

                    # Run search evaluation (use VN-augmented graphs if model needs VN)
                    eval_graphs = add_virtual_node(nb101_graphs) if needs_vn else nb101_graphs
                    search_results = run_search_experiment(
                        predictor=model,
                        graphs=eval_graphs,
                        train_indices=list(range(train_size)),
                        device=device,
                        k_values=k_values,
                    )

                    results[key] = {
                        "benchmark": "nb101",
                        "model": model_name,
                        "seed": seed,
                        "train_size": train_size,
                        "wall_clock_seconds": time.time() - t_start,
                        **search_results,
                    }
                    del model

                except Exception as e:
                    log.warning(f"FAILED {key}: {e}")
                    results[key] = {"model": model_name, "seed": seed, "error": str(e)}

                save_results(results, results_path)

    except Exception as e:
        log.warning(f"NB-101 downstream NAS failed: {e}")

    # ---- NB-201 downstream NAS ----
    log.info("Loading NB-201 (CIFAR-100) for downstream NAS...")
    try:
        nb201_graphs = load_nb201_graphs("cifar100", logger=log)
        n_pool_201 = len(nb201_graphs)
        train_size_201 = 200  # Standard NB-201 training size

        # Auto-K: compute once from graph topology
        forge_K_201 = auto_K(nb201_graphs)
        log.info(f"Auto-K (downstream NB-201): {forge_K_201} layers (from graph diameter)")

        for model_name in search_models:
            for seed in range(n_seeds):
                key = f"nb201__{model_name}__seed{seed}"
                if is_done(results, key):
                    continue

                log.info(f"  NAS search: NB-201 / {model_name} / seed {seed}")
                t_start = time.time()

                try:
                    set_seed(seed)
                    train_g, test_g = split_data(nb201_graphs, train_size_201, seed)

                    # Add VN if needed
                    needs_vn = model_name in VN_MODELS
                    if needs_vn:
                        train_g = add_virtual_node(train_g)
                        test_g = add_virtual_node(test_g)

                    train_n, test_n, mu, sigma = z_normalize_targets(train_g, test_g)
                    input_dim = train_n[0].x.shape[1]

                    if model_name in FORGE_MODELS:
                        model = create_gnn_model(
                            model_name, input_dim=input_dim, device=device,
                            has_io_nodes=False, num_layers=forge_K_201, dropout=0.1,
                        )
                    else:
                        model = create_gnn_model(model_name, input_dim=input_dim, device=device,
                                                 has_io_nodes=False)
                    if hasattr(model, 'set_n_train'):
                        model.set_n_train(train_size_201)

                    if model_name in ("GATES_OFFICIAL", "TA_GATES_OFFICIAL"):
                        loss_fn = HingeRankingLoss(margin=0.1)
                        model = train_gnn_model_gates_official(model, train_n, device, loss_fn)
                    elif model_name in FORGE_MODELS:
                        loss_fn = HingeRankingLoss(margin=0.2)
                        n_params_201 = sum(p.numel() for p in model.parameters())
                        cfg_201 = auto_training_config(train_size_201, n_params_201)
                        # Apply auto-dropout to all layers
                        for m in model.modules():
                            if isinstance(m, nn.Dropout):
                                m.p = cfg_201["dropout"]
                        model = train_gnn_model(
                            model, train_n, device, loss_fn,
                            max_epochs=cfg_201["epochs"],
                            weight_decay=cfg_201["weight_decay"],
                            batch_size=cfg_201["batch_size"],
                            warmup_epochs=cfg_201["warmup_epochs"],
                        )
                    else:
                        loss_fn = HingeRankingLoss(margin=0.1)
                        model = train_gnn_model(model, train_n, device, loss_fn)

                    # Run search (use VN-augmented graphs if model needs VN)
                    eval_graphs = add_virtual_node(nb201_graphs) if needs_vn else nb201_graphs
                    search_results = run_search_experiment(
                        predictor=model,
                        graphs=eval_graphs,
                        train_indices=list(range(train_size_201)),
                        device=device,
                        k_values=k_values,
                        do_hill_climbing=True,
                        hc_iterations=50 if not quick else 10,
                        hc_mutations=20,
                    )

                    results[key] = {
                        "benchmark": "nb201_cifar100",
                        "model": model_name,
                        "seed": seed,
                        "train_size": train_size_201,
                        "wall_clock_seconds": time.time() - t_start,
                        **search_results,
                    }
                    del model

                except Exception as e:
                    log.warning(f"FAILED {key}: {e}")
                    results[key] = {"model": model_name, "seed": seed, "error": str(e)}

                save_results(results, results_path)

    except Exception as e:
        log.warning(f"NB-201 downstream NAS failed: {e}")

    log.info("Downstream NAS experiment complete.")
    return results


# ===================================================================
# Publication material generation
# ===================================================================

def generate_all_publications(
    output_dir: str,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Generate ALL publication materials from saved experiment results.

    Produces LaTeX tables, figures (PDF + PNG), and statistical tests.

    Args:
        output_dir: Base experiments directory containing result JSON files.
        logger: Logger instance.
    """
    log = logger or logging.getLogger(__name__)
    log.info("=" * 70)
    log.info("GENERATING PUBLICATION MATERIALS")
    log.info("=" * 70)

    tables_dir = os.path.join(output_dir, "tables")
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # Load all results
    nb101_results = load_results(os.path.join(output_dir, "results_nb101.json"))
    ablation_results = load_results(os.path.join(output_dir, "results_ablation.json"))
    nb201_results = load_results(os.path.join(output_dir, "results_nb201.json"))
    ensemble_results = load_results(os.path.join(output_dir, "results_ensemble.json"))
    diagnostics_results = load_results(os.path.join(output_dir, "results_diagnostics.json"))
    nb301_results = load_results(os.path.join(output_dir, "results_nb301.json"))
    transnas_results = load_results(os.path.join(output_dir, "results_transnas.json"))
    downstream_nas_results = load_results(os.path.join(output_dir, "results_downstream_nas.json"))

    # --- Statistical tests (all benchmarks) ---
    stat_tests = {}
    if nb101_results:
        stat_tests["nb101"] = _compute_stat_tests_nb101(nb101_results, log)
    if nb201_results:
        stat_tests["nb201"] = _compute_stat_tests_nb101(nb201_results, log)  # same logic, different data
        log.info("  NB-201 Wilcoxon tests computed.")
    if nb301_results:
        stat_tests["nb301"] = _compute_stat_tests_nb101(nb301_results, log)
        log.info("  NB-301 Wilcoxon tests computed.")
    if transnas_results:
        stat_tests["transnas"] = _compute_stat_tests_nb101(transnas_results, log)
        log.info("  TransNAS Wilcoxon tests computed.")
    save_results(stat_tests, os.path.join(output_dir, "statistical_tests.json"))
    log.info("Statistical tests saved (all benchmarks).")

    # --- Tables ---
    if nb101_results:
        _generate_table_main_nb101(nb101_results, tables_dir, log)
    if ablation_results:
        _generate_table_ablation(ablation_results, tables_dir, log)
    if nb201_results:
        _generate_table_nb201(nb201_results, tables_dir, log)
    if ensemble_results:
        _generate_table_ensemble(ensemble_results, tables_dir, log)

    # Cross-benchmark summary (NB-301 + TransNAS)
    if nb301_results or transnas_results:
        _generate_table_cross_benchmark(nb301_results, transnas_results, tables_dir, log)

    # --- Figures ---
    if nb101_results:
        _generate_fig_sample_efficiency(nb101_results, figures_dir, log)
        _generate_fig_scatter(nb101_results, figures_dir, log)
        _generate_fig_precision_at_k(nb101_results, figures_dir, log)
    if ablation_results:
        _generate_fig_ablation(ablation_results, figures_dir, log)
        _generate_fig_less_is_more(ablation_results, figures_dir, log)
    if nb201_results:
        _generate_fig_nb201(nb201_results, figures_dir, log)
    if ensemble_results:
        _generate_fig_ensemble(ensemble_results, figures_dir, log)
    if ablation_results:
        _generate_fig_c_sensitivity(ablation_results, figures_dir, log)
    if diagnostics_results:
        _generate_fig_diagnostics(diagnostics_results, figures_dir, log)
    if downstream_nas_results:
        _generate_fig_downstream_nas(downstream_nas_results, figures_dir, log)

    # --- Raw data summary (always saved for downstream analysis) ---
    raw_summary = {
        "nb101_runs": len([k for k in nb101_results if "error" not in nb101_results.get(k, {})]) if nb101_results else 0,
        "ablation_runs": len([k for k in ablation_results if "error" not in ablation_results.get(k, {})]) if ablation_results else 0,
        "nb201_runs": len([k for k in nb201_results if "error" not in nb201_results.get(k, {})]) if nb201_results else 0,
        "nb301_runs": len([k for k in nb301_results if "error" not in nb301_results.get(k, {})]) if nb301_results else 0,
        "transnas_runs": len([k for k in transnas_results if "error" not in transnas_results.get(k, {})]) if transnas_results else 0,
        "diagnostics": bool(diagnostics_results),
        "ensemble": bool(ensemble_results),
    }
    save_results(raw_summary, os.path.join(output_dir, "experiment_summary.json"))
    log.info(f"Experiment summary: {raw_summary}")

    log.info("All publication materials generated.")


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def _compute_stat_tests_nb101(results: Dict, log: logging.Logger) -> Dict:
    """Run Wilcoxon tests comparing AFOI (FORGE flagship) against each baseline at each size."""
    tests = {}
    # Group results by (model, train_size) -> list of KT values
    # Group by (model, size, seed) for proper seed-paired comparisons
    by_seed = {}  # (model, size, seed) -> kt
    for key, val in results.items():
        if "error" in val or "metrics" not in val:
            continue
        model = val.get("model", "")
        size = val.get("train_size", 0)
        seed = val.get("seed", -1)
        kt = val["metrics"].get("kendall_tau", None)
        if kt is not None:
            by_seed[(model, size, seed)] = kt

    # Also build the old grouped structure for backward compat
    grouped = defaultdict(list)
    for (model, size, seed) in sorted(by_seed.keys()):
        grouped[(model, size)].append(by_seed[(model, size, seed)])

    sizes = sorted(set(s for _, s in grouped.keys()))
    models = sorted(set(m for m, _ in grouped.keys()))

    # Compare AFOI (our flagship: CONCEPTOR, no VN) against all others
    ref_model = "AFOI_BF"
    for size in sizes:
        ref_vals = grouped.get((ref_model, size), [])
        if len(ref_vals) < 3:
            continue
        size_tests = {}
        for model in models:
            if model == ref_model:
                continue
            # Pair by seed explicitly for correct Wilcoxon test
            paired_ref, paired_other = [], []
            all_seeds = set(s for m, sz, s in by_seed if m == ref_model and sz == size)
            for seed in sorted(all_seeds):
                r_kt = by_seed.get((ref_model, size, seed))
                o_kt = by_seed.get((model, size, seed))
                if r_kt is not None and o_kt is not None:
                    paired_ref.append(r_kt)
                    paired_other.append(o_kt)
            if len(paired_ref) < 3:
                continue
            stat, p_val, effect = wilcoxon_test(paired_ref, paired_other)
            size_tests[model] = {
                "statistic": stat,
                "p_value": p_val,
                "effect_size": effect,
                "n_pairs": len(paired_ref),
            }
        tests[f"size_{size}"] = size_tests

    # Bonferroni correction across all comparisons
    all_p = []
    for size_key, model_tests in tests.items():
        for model, t in model_tests.items():
            all_p.append(t["p_value"])

    if all_p:
        corrected = bonferroni_correct(all_p)
        idx = 0
        for size_key, model_tests in tests.items():
            for model in model_tests:
                p_corr, significant = corrected[idx]
                model_tests[model]["p_corrected"] = p_corr
                model_tests[model]["significant"] = significant
                idx += 1

    log.info(f"  Computed {len(all_p)} pairwise statistical tests.")
    return tests


# ---------------------------------------------------------------------------
# LaTeX table generators
# ---------------------------------------------------------------------------

def _collect_metric_by_model_size(
    results: Dict,
    metric_key: str,
    model_field: str = "model",
) -> Dict[str, Dict[int, List[float]]]:
    """Collect metric values grouped by (model, train_size)."""
    grouped = defaultdict(lambda: defaultdict(list))
    for key, val in results.items():
        if "error" in val or "metrics" not in val:
            continue
        model = val.get(model_field, "")
        size = val.get("train_size", 0)
        v = val["metrics"].get(metric_key, None)
        if v is not None:
            grouped[model][size].append(v)
    return dict(grouped)


def _generate_table_main_nb101(results: Dict, tables_dir: str, log: logging.Logger) -> None:
    """Generate the main NB101 comparison table (LaTeX)."""
    log.info("Generating table_main_nb101.tex ...")

    kt_data = _collect_metric_by_model_size(results, "kendall_tau")
    sp_data = _collect_metric_by_model_size(results, "spearman")
    rmse_data = _collect_metric_by_model_size(results, "rmse")
    p1_data = _collect_metric_by_model_size(results, "top1pct_precision")
    p5_data = _collect_metric_by_model_size(results, "top5pct_precision")

    models_order = [
        "AFOI_BF",
        "TA_GATES_OFFICIAL", "GATES_OFFICIAL",
        "GIN", "GAT", "GCN", "RF",
    ]
    display_names = {
        "AFOI_BF": r"\textbf{FORGE (ours)}",
        "AFOI_BF_NOVN": r"FORGE (no VN gate)",
        "AFOI_VN": r"FORGE (no bwd flow) + VN",
        "AFOI": r"FORGE (no bwd flow)",
        "AFOI_scalar": r"FORGE-scalar",
        "FOI": r"FOI-Predictor",
        "TA_GATES_OFFICIAL": r"TA-GATES",
        "TA_GATES": r"TA-GATES (unified)",
        "GATES_OFFICIAL": r"GATES",
        "GATES_OFFICIAL_VN": r"GATES + VN",
        "GATES": r"GATES (unified)",
        "GATES_VN": r"GATES + VN (unified)",
        "GIN": "GIN",
        "GAT": "GAT",
        "GCN": "GCN",
        "RF": "Random Forest",
    }

    sizes = sorted(set(s for d in kt_data.values() for s in d.keys()))

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{NAS-Bench-101 main comparison. Kendall's $\tau$ "
                 r"(mean $\pm$ std) across training set sizes. "
                 r"Best per column in \textbf{bold}.}")
    lines.append(r"\label{tab:main_nb101}")

    n_cols = len(sizes) + 1
    col_spec = "l" + "c" * len(sizes)
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    # Header — use canonical GATES_LABELS for display (positional match)
    header = "Model"
    for i, s in enumerate(sizes):
        label = GATES_LABELS[i] if i < len(GATES_LABELS) else f"{s}?"
        header += f" & $N$={s} ({label})"
    header += r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    # Find best per column
    best_per_size = {}
    for s in sizes:
        best_kt = -1
        for m in models_order:
            vals = kt_data.get(m, {}).get(s, [])
            if vals and np.mean(vals) > best_kt:
                best_kt = np.mean(vals)
        best_per_size[s] = best_kt

    # Rows
    for m in models_order:
        row = display_names.get(m, m)
        for s in sizes:
            vals = kt_data.get(m, {}).get(s, [])
            if vals:
                mean_val = np.mean(vals)
                std_val = np.std(vals, ddof=1) if len(vals) > 1 else 0
                cell = f"{mean_val:.4f} $\\pm$ {std_val:.4f}"
                if abs(mean_val - best_per_size[s]) < 1e-6:
                    cell = r"\textbf{" + cell + "}"
            else:
                cell = "--"
            row += f" & {cell}"
        row += r" \\"
        lines.append(row)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex_path = os.path.join(tables_dir, "table_main_nb101.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines))
    log.info(f"  Saved {tex_path}")

    # Also generate a multi-metric summary table
    _generate_table_features(
        kt_data, sp_data, rmse_data, p1_data, p5_data,
        sizes, models_order, display_names, tables_dir, log,
    )


def _generate_table_features(
    kt_data, sp_data, rmse_data, p1_data, p5_data,
    sizes, models_order, display_names, tables_dir, log,
) -> None:
    """Generate a multi-metric feature correlation table."""
    log.info("Generating table_features.tex ...")

    # Use the largest training size for the feature table
    if not sizes:
        return
    s = sizes[-1]

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    n_seeds = max(len(v) for v in kt_data.values() for v in v.values()) if kt_data else DEFAULT_SEEDS
    lines.append(r"\caption{Multi-metric comparison at $N$=" + str(s) +
                 r" (mean $\pm$ std, " + str(n_seeds) + r" seeds).}")
    lines.append(r"\label{tab:features}")
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & KT $\uparrow$ & Spearman $\uparrow$ & RMSE $\downarrow$ "
                 r"& P@1\% $\uparrow$ & P@5\% $\uparrow$ \\")
    lines.append(r"\midrule")

    for m in models_order:
        row = display_names.get(m, m)
        for data_dict in [kt_data, sp_data, rmse_data, p1_data, p5_data]:
            vals = data_dict.get(m, {}).get(s, [])
            if vals:
                row += f" & {format_mean_std(vals, precision=4)}"
            else:
                row += " & --"
        row += r" \\"
        lines.append(row)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex_path = os.path.join(tables_dir, "table_features.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines))
    log.info(f"  Saved {tex_path}")


def _generate_table_ablation(results: Dict, tables_dir: str, log: logging.Logger) -> None:
    """Generate the ablation results table."""
    log.info("Generating table_ablation.tex ...")

    # FORGE (no VN) is the flagship model; ablation variants remove one component from it.
    # "forge_full" in the data = AFOI_VN; "no_vn" = AFOI = FORGE (our flagship).
    variant_names = {
        "forge_full": r"\textbf{FORGE}",
        "no_bwd_flow": r"$-$ Backward Flow",
        "no_vn_gate": r"$-$ VN Auto-Gate",
        "no_pair": r"$-$ Pair Gate (scalar only)",
        "no_adapt": r"$-$ Adaptive Shrinkage (FOI)",
        "no_beta": r"$-$ Width Shrinkage ($\beta$)",
        "no_bidir": r"$-$ Bidirectional",
        "no_net2net": r"$-$ Zero Init",
        "mse_loss": r"$-$ Hinge (use MSE)",
        "full_features": r"$-$ Op-Only (use 11d)",
        "tagates_baseline": "TA-GATES",
        "gates_baseline": "GATES",
        "gin_baseline": "GIN (no gating)",
    }
    variant_order = [
        "forge_full",  # Full FORGE = flagship (first row, bold)
        "no_bwd_flow", "no_vn_gate", "no_pair", "no_adapt", "no_beta",
        "no_bidir", "no_net2net", "mse_loss", "full_features",
        "tagates_baseline", "gates_baseline", "gin_baseline",
    ]

    # Collect metrics per variant
    grouped = defaultdict(lambda: defaultdict(list))
    for key, val in results.items():
        if "error" in val or "metrics" not in val:
            continue
        variant = val.get("variant", "")
        for metric_name in ["kendall_tau", "spearman", "rmse", "top1pct_precision"]:
            v = val["metrics"].get(metric_name, None)
            if v is not None:
                grouped[variant][metric_name].append(v)

    # Determine training size from the main ablation variants (not C-sensitivity)
    # Main variants are "no_vn", "forge_full", etc. — filter out conceptor_C* variants
    train_sizes_seen = set()
    for key, val in results.items():
        if isinstance(val, dict) and "train_size" in val:
            variant = val.get("variant", "")
            if variant in variant_names:
                train_sizes_seen.add(val["train_size"])
    abl_train_size = max(train_sizes_seen) if train_sizes_seen else 2118

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    # Determine actual seed count from data
    seed_counts = [len(grouped.get(v, {}).get("kendall_tau", [])) for v in variant_order]
    actual_seeds = max(seed_counts) if seed_counts else DEFAULT_SEEDS
    lines.append(r"\caption{Ablation study on NAS-Bench-101 (0.5\% training data, "
                 r"$N$=" + f"{abl_train_size:,}".replace(",", "{,}") + r", " + str(actual_seeds) + r" seeds). "
                 r"All ablation variants remove one component from FORGE.}")
    lines.append(r"\label{tab:ablation}")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{@{}lcccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"Variant & KT $\uparrow$ & Spearman $\uparrow$ "
                 r"& RMSE $\downarrow$ & P@1\% $\uparrow$ \\")
    lines.append(r"\midrule")

    # Midrule separators: after FORGE row, after ablation block, after +VN row
    midrule_after = {"no_vn", "mse_loss", "forge_full"}

    for v in variant_order:
        row = variant_names.get(v, v)
        for mk in ["kendall_tau", "spearman", "rmse", "top1pct_precision"]:
            vals = grouped.get(v, {}).get(mk, [])
            if vals:
                row += f" & {format_mean_std(vals, precision=4)}"
            else:
                row += " & --"
        row += r" \\"
        lines.append(row)
        if v in midrule_after:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex_path = os.path.join(tables_dir, "table_ablation.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines))
    log.info(f"  Saved {tex_path}")


def _generate_table_nb201(results: Dict, tables_dir: str, log: logging.Logger) -> None:
    """Generate the NAS-Bench-201 cross-dataset table."""
    log.info("Generating table_nb201.tex ...")

    model_names = {
        "AFOI_BF": r"\textbf{FORGE (ours)}",
        "AFOI": r"FORGE (no bwd flow)",
        "TA_GATES_OFFICIAL": r"TA-GATES",
        "GATES_OFFICIAL": r"GATES",
        "GIN": "GIN",
        "RF": "Random Forest",
    }
    model_order = ["AFOI_BF", "AFOI", "TA_GATES_OFFICIAL", "GATES_OFFICIAL", "GIN", "RF"]

    # Collect: model -> dataset -> train_size -> [kt values]
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, val in results.items():
        if "error" in val or "metrics" not in val:
            continue
        model = val.get("model", "")
        ds = val.get("dataset", "")
        size = val.get("train_size", 0)
        kt = val["metrics"].get("kendall_tau", None)
        if kt is not None:
            grouped[model][ds][size].append(kt)

    sizes = sorted(set(
        s for md in grouped.values() for dd in md.values() for s in dd.keys()
    ))

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{NAS-Bench-201 cross-dataset results (Kendall's $\tau$, "
                 r"mean $\pm$ std).}")
    lines.append(r"\label{tab:nb201}")

    n_size_cols = len(sizes)
    lines.append(r"\begin{tabular}{ll" + "c" * n_size_cols + "}")
    lines.append(r"\toprule")

    header = "Dataset & Model"
    for s in sizes:
        header += f" & $N$={s}"
    header += r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    for ds in NB201_DATASETS:
        first = True
        for m in model_order:
            ds_label = ds if first else ""
            first = False
            row = f"{ds_label} & {model_names.get(m, m)}"
            for s in sizes:
                vals = grouped.get(m, {}).get(ds, {}).get(s, [])
                if vals:
                    row += f" & {format_mean_std(vals, precision=4)}"
                else:
                    row += " & --"
            row += r" \\"
            lines.append(row)
        lines.append(r"\midrule")

    # Remove last \midrule and add \bottomrule
    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"

    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex_path = os.path.join(tables_dir, "table_nb201.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines))
    log.info(f"  Saved {tex_path}")


def _generate_table_ensemble(results: Dict, tables_dir: str, log: logging.Logger) -> None:
    """Generate the ensemble results table, grouped by model then ensemble size."""
    log.info("Generating table_ensemble.tex ...")

    ens_eval = results.get("ensemble_comparison", {})
    if not ens_eval:
        log.warning("  No ensemble evaluation data found. Skipping.")
        return

    display_names = {
        "FORGE_VN": r"FORGE+VN",
        "GATES": "GATES",
    }

    # Group by model, then by ensemble size
    from collections import defaultdict
    model_groups = defaultdict(dict)  # model -> {size: metrics_list}
    for ens_key, metrics_list in ens_eval.items():
        if not metrics_list:
            continue
        parts = ens_key.rsplit("_ensemble_", 1)
        if len(parts) != 2:
            continue
        model_name, ens_size_str = parts
        model_groups[model_name][int(ens_size_str)] = metrics_list

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Ensemble performance on NAS-Bench-101 (0.5\% training data).}")
    lines.append(r"\label{tab:ensemble}")
    lines.append(r"\begin{tabular}{llcccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & $k$ & KT $\uparrow$ & Spearman $\uparrow$ "
                 r"& RMSE $\downarrow$ & P@1\% $\uparrow$ \\")
    lines.append(r"\midrule")

    for model_name in ["FORGE_VN", "GATES"]:
        if model_name not in model_groups:
            continue
        sizes = sorted(model_groups[model_name].keys())
        for i, ens_size in enumerate(sizes):
            metrics_list = model_groups[model_name][ens_size]
            model_col = display_names.get(model_name, model_name) if i == 0 else ""
            row = f"{model_col} & {ens_size}"
            for mk in ["kendall_tau", "spearman", "rmse", "top1pct_precision"]:
                vals = [m.get(mk, np.nan) for m in metrics_list if mk in m]
                if vals:
                    row += f" & {format_mean_std(vals, precision=4)}"
                else:
                    row += " & --"
            row += r" \\"
            lines.append(row)
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines.pop()

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex_path = os.path.join(tables_dir, "table_ensemble.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines))
    log.info(f"  Saved {tex_path}")


def _generate_table_cross_benchmark(
    nb301_results: Optional[Dict], transnas_results: Optional[Dict],
    tables_dir: str, log: logging.Logger,
) -> None:
    """Generate cross-benchmark generalization table (NB-301 + TransNAS)."""
    log.info("Generating table_cross_benchmark.tex ...")

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Cross-benchmark generalization: Kendall's $\tau$ on NB-301 and TransNAS-Bench-101.}")
    lines.append(r"\label{tab:cross_benchmark}")
    lines.append(r"\begin{tabular}{llcc}")
    lines.append(r"\toprule")
    lines.append(r"Benchmark & Model & KT $\uparrow$ & Spearman $\uparrow$ \\")
    lines.append(r"\midrule")

    model_order = ["AFOI_BF", "AFOI", "TA_GATES_OFFICIAL", "GATES_OFFICIAL", "GIN"]
    display = {
        "AFOI_BF": r"\textbf{FORGE (ours)}",
        "AFOI": r"FORGE (no bwd flow)",
        "TA_GATES_OFFICIAL": "TA-GATES",
        "GATES_OFFICIAL": "GATES",
        "GIN": "GIN",
    }

    for label, results in [("NB-301", nb301_results), ("TransNAS", transnas_results)]:
        if not results:
            continue
        grouped = defaultdict(list)
        for k, v in results.items():
            if not isinstance(v, dict) or 'metrics' not in v:
                continue
            grouped[v['model']].append(v['metrics'])
        first = True
        for model in model_order:
            if model not in grouped:
                continue
            kts = [m['kendall_tau'] for m in grouped[model] if 'kendall_tau' in m]
            sps = [m['spearman'] for m in grouped[model] if 'spearman' in m]
            if not kts:
                continue
            bench_col = label if first else ""
            first = False
            lines.append(
                f"{bench_col} & {display.get(model, model)} "
                f"& {format_mean_std(kts)} & {format_mean_std(sps)} \\\\"
            )
        lines.append(r"\midrule")

    # Remove trailing midrule
    if lines[-1] == r"\midrule":
        lines.pop()

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex_path = os.path.join(tables_dir, "table_cross_benchmark.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines))
    log.info(f"  Saved {tex_path}")


# ---------------------------------------------------------------------------
# Figure generators
# ---------------------------------------------------------------------------

def _generate_fig_sample_efficiency(
    results: Dict, figures_dir: str, log: logging.Logger,
) -> None:
    """Generate sample efficiency figure: KT vs training size with CI bands."""
    log.info("Generating fig_sample_efficiency ...")

    kt_data = _collect_metric_by_model_size(results, "kendall_tau")

    # Convert to the format expected by plot_sample_efficiency
    # {method_name: {train_size: [values]}}
    if not kt_data:
        log.warning("  No KT data available. Skipping figure.")
        return

    display = {
        "AFOI_BF": "FORGE (ours)",
        "AFOI_VN": "FORGE (no bwd)+VN",
        "AFOI": "FORGE (no bwd)",
        "AFOI_scalar": "FORGE-scalar",
        "FOI": "FOI-Predictor",
        "TA_GATES_OFFICIAL": "TA-GATES",
        "GATES_OFFICIAL": "GATES",
        "GATES_OFFICIAL_VN": "GATES+VN",
        "GATES": "GATES (unified)",
        "GATES_VN": "GATES+VN (unified)",
        "GIN": "GIN",
        "GAT": "GAT",
        "GCN": "GCN",
        "RF": "Random Forest",
    }

    plot_data = {}
    for model, size_dict in kt_data.items():
        label = display.get(model, model)
        plot_data[label] = {int(s): vals for s, vals in size_dict.items()}

    output_path = os.path.join(figures_dir, "fig_sample_efficiency")
    plot_sample_efficiency(
        plot_data,
        output_path,
        metric_name="Kendall's $\\tau$",
        xlabel="Training set size $N$",
        title="NAS-Bench-101: Sample Efficiency",
    )
    log.info(f"  Saved {output_path}.pdf and .png")


def _generate_fig_scatter(results: Dict, figures_dir: str, log: logging.Logger) -> None:
    """
    Generate prediction scatter plot for the best FORGE run at the
    largest training size.

    Note: Since we do not store per-architecture predictions in the main
    experiment (to save space), this figure uses a placeholder message
    if individual predictions are unavailable. The ensemble experiment
    does store individual predictions and can be used instead.
    """
    log.info("Generating fig_scatter (placeholder -- requires individual predictions)...")

    # Check ensemble results for individual predictions
    ens_path = os.path.join(os.path.dirname(figures_dir), "results_ensemble.json")
    ens_results = load_results(ens_path)

    # Try FORGE predictions first, then GATES for comparison
    for model_key, title in [
        ("predictions_FORGE_VN", "FORGE+VN: Predicted vs True (NB101, 0.5%)"),
        ("predictions_GATES", "GATES: Predicted vs True (NB101, 0.5%)"),
    ]:
        model_preds = ens_results.get(model_key, {})
        seed_data = model_preds.get("seed_0", {})
        if "predictions" in seed_data and "test_targets" in seed_data:
            preds = np.array(seed_data["predictions"])
            targets = np.array(seed_data["test_targets"])
            safe_name = model_key.replace("predictions_", "").lower()
            output_path = os.path.join(figures_dir, f"fig_scatter_{safe_name}")
            plot_prediction_scatter(preds, targets, output_path, title=title)
            log.info(f"  Saved {output_path}.pdf and .png")

    if not ens_results:
        log.info("  Skipped: no ensemble prediction data available.")


def _generate_fig_ablation(results: Dict, figures_dir: str, log: logging.Logger) -> None:
    """Generate ablation bar chart."""
    log.info("Generating fig_ablation ...")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # FORGE full (BF + VN auto-gate) is the reference
    variant_labels = {
        "forge_full": "FORGE",
        "no_bwd_flow": "-Backward Flow",
        "no_vn_gate": "-VN Auto-Gate",
        "no_pair": "-Pair Gate (scalar)",
        "no_adapt": "-Adaptive (FOI)",
        "no_beta": "-Width Shrinkage (β)",
        "no_bidir": "-Bidir",
        "no_net2net": "-Zero Init",
        "mse_loss": "-Hinge (MSE)",
        "full_features": "-OpOnly (11d)",
        "tagates_baseline": "TA-GATES",
        "gates_baseline": "GATES",
        "gin_baseline": "GIN",
    }
    variant_order = [
        "forge_full", "no_bwd_flow", "no_vn_gate", "no_pair", "no_adapt", "no_beta",
        "no_bidir", "no_net2net", "mse_loss", "full_features",
        "tagates_baseline", "gates_baseline", "gin_baseline",
    ]

    grouped = defaultdict(list)
    for key, val in results.items():
        if "error" in val or "metrics" not in val:
            continue
        variant = val.get("variant", "")
        kt = val["metrics"].get("kendall_tau", None)
        if kt is not None:
            grouped[variant].append(kt)

    labels, means, stds = [], [], []
    for v in variant_order:
        vals = grouped.get(v, [])
        if vals:
            labels.append(variant_labels.get(v, v))
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)

    if not labels:
        log.warning("  No ablation data. Skipping figure.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("colorblind", n_colors=len(labels))
    colors[0] = sns.color_palette("colorblind")[2]  # Make FORGE (flagship) stand out
    bars = ax.barh(labels, means, xerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Kendall's $\\tau$")
    ax.set_title("Ablation Study (NB101, 0.5% training data)")
    ax.set_xlim(left=min(means) - 0.05 if means else 0)
    ax.invert_yaxis()  # Best at top

    _save_figure(fig, os.path.join(figures_dir, "fig_ablation.pdf"))
    log.info(f"  Saved fig_ablation.pdf and .png")


def _generate_fig_less_is_more(results: Dict, figures_dir: str, log: logging.Logger) -> None:
    """Generate 'Less is More' figure: op-only vs full features across training sizes."""
    log.info("Generating fig_less_is_more ...")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import defaultdict

    # Collect less-is-more results (keyed as lim_op_only / lim_full_features)
    data = defaultdict(lambda: defaultdict(list))  # mode -> size -> [kt]
    for k, v in results.items():
        if not isinstance(v, dict) or 'metrics' not in v:
            continue
        variant = v.get('variant', '')
        if not variant.startswith('lim_'):
            continue
        mode = variant.replace('lim_', '')
        size = v['train_size']
        kt = v['metrics'].get('kendall_tau')
        if kt is not None:
            data[mode][size].append(kt)

    if not data:
        log.warning("  No less-is-more data. Skipping figure.")
        return

    styles = {
        "op_only": {"color": "#0072B2", "marker": "o", "label": "Op-only (5d)"},  # colorblind-safe
        "full_features": {"color": "#E69F00", "marker": "s", "label": "Full features (11d)"},
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    for mode in ["op_only", "full_features"]:
        if mode not in data:
            continue
        sizes = sorted(data[mode].keys())
        means = [np.mean(data[mode][s]) for s in sizes]
        stds = [np.std(data[mode][s], ddof=1) if len(data[mode][s]) > 1 else 0 for s in sizes]
        s = styles[mode]
        ax.errorbar(sizes, means, yerr=stds, marker=s["marker"], capsize=4,
                    color=s["color"], linewidth=2, markersize=8, label=s["label"])

    ax.set_xlabel("Training size (N)")
    ax.set_ylabel("Kendall's $\\tau$")
    ax.set_title("Less is More: Op-only vs Full Features (NB-101)")
    ax.set_xscale("log")
    ax.legend()

    _save_figure(fig, os.path.join(figures_dir, "fig_less_is_more.pdf"))
    log.info(f"  Saved fig_less_is_more.pdf and .png")


def _generate_fig_nb201(results: Dict, figures_dir: str, log: logging.Logger) -> None:
    """Generate NB201 grouped bar chart by dataset."""
    log.info("Generating fig_nb201 ...")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Collect KT at the LARGEST training size only (avoid mixing sizes)
    # First find the largest training size per model-dataset pair
    max_size_per = defaultdict(int)
    for key, val in results.items():
        if "error" in val or "metrics" not in val:
            continue
        model = val.get("model", "")
        ds = val.get("dataset", "")
        size = val.get("train_size", 0)
        max_size_per[(model, ds)] = max(max_size_per[(model, ds)], size)

    grouped = defaultdict(lambda: defaultdict(list))
    for key, val in results.items():
        if "error" in val or "metrics" not in val:
            continue
        model = val.get("model", "")
        ds = val.get("dataset", "")
        size = val.get("train_size", 0)
        kt = val["metrics"].get("kendall_tau", None)
        # Only include results at the largest training size
        if kt is not None and size == max_size_per.get((model, ds), 0):
            grouped[model][ds].append(kt)

    if not grouped:
        log.warning("  No NB201 data. Skipping figure.")
        return

    model_order = ["AFOI_BF", "AFOI", "TA_GATES_OFFICIAL", "GATES_OFFICIAL", "GIN", "RF"]
    display = {
        "AFOI_BF": "FORGE (ours)", "AFOI": "FORGE (no bwd)",
        "TA_GATES_OFFICIAL": "TA-GATES", "GATES_OFFICIAL": "GATES",
        "GIN": "GIN", "RF": "RF",
    }

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, ds in zip(axes, NB201_DATASETS):
        means, stds, labels = [], [], []
        for m in model_order:
            vals = grouped.get(m, {}).get(ds, [])
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)
                labels.append(display.get(m, m))

        if labels:
            colors = sns.color_palette("colorblind", n_colors=len(labels))
            ax.bar(labels, means, yerr=stds, capsize=4, color=colors,
                   edgecolor="black", linewidth=0.5)
        ax.set_title(ds)
        ax.set_ylabel("Kendall's $\\tau$" if ax == axes[0] else "")
        ax.tick_params(axis='x', rotation=30)
        for tick in ax.get_xticklabels():
            tick.set_ha('right')

    fig.suptitle("NAS-Bench-201 Cross-Dataset Results")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_figure(fig, os.path.join(figures_dir, "fig_nb201.pdf"))
    log.info(f"  Saved fig_nb201.pdf and .png")


def _generate_fig_ensemble(results: Dict, figures_dir: str, log: logging.Logger) -> None:
    """Generate comparative ensemble scaling curves (FORGE vs GATES)."""
    log.info("Generating fig_ensemble ...")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ens_eval = results.get("ensemble_comparison", {})
    if not ens_eval:
        log.warning("  No ensemble data. Skipping figure.")
        return

    # Group by model name, then by ensemble size
    model_data = {}  # model_name -> {size: [kt_vals]}
    for ens_key, metrics_list in ens_eval.items():
        if not metrics_list:
            continue
        parts = ens_key.rsplit("_ensemble_", 1)
        if len(parts) != 2:
            continue
        model_name, ens_size_str = parts
        try:
            ens_size = int(ens_size_str)
        except ValueError:
            continue
        kt_vals = [m.get("kendall_tau", np.nan) for m in metrics_list if "kendall_tau" in m]
        if kt_vals:
            model_data.setdefault(model_name, {})
            model_data[model_name][ens_size] = kt_vals

    if not model_data:
        log.warning("  No ensemble KT data. Skipping figure.")
        return

    colors = {"FORGE_VN": "#0072B2", "GATES": "#E69F00"}  # colorblind-safe (Wong 2011)
    markers = {"FORGE_VN": "o", "GATES": "s"}
    display = {"FORGE_VN": "FORGE+VN (ours)", "GATES": "GATES"}

    fig, ax = plt.subplots(figsize=(6, 4))
    for model_name in ["FORGE_VN", "GATES"]:
        if model_name not in model_data:
            continue
        sizes = sorted(model_data[model_name].keys())
        means = [np.mean(model_data[model_name][s]) for s in sizes]
        stds = [np.std(model_data[model_name][s], ddof=1)
                if len(model_data[model_name][s]) > 1 else 0 for s in sizes]
        ax.errorbar(sizes, means, yerr=stds,
                    marker=markers.get(model_name, "^"), capsize=4,
                    color=colors.get(model_name, "gray"),
                    linewidth=2, markersize=8,
                    label=display.get(model_name, model_name))

    ax.set_xlabel("Ensemble size (k)")
    ax.set_ylabel("Kendall's $\\tau$")
    ax.set_title("Ensemble Scaling (NB-101, 0.5\\% training)")
    ax.legend()

    _save_figure(fig, os.path.join(figures_dir, "fig_ensemble.pdf"))
    log.info(f"  Saved fig_ensemble.pdf and .png")


def _generate_fig_c_sensitivity(results: Dict, figures_dir: str, log: logging.Logger) -> None:
    """Generate conceptor C sensitivity figure: KT vs C at multiple training sizes."""
    log.info("Generating fig_c_sensitivity ...")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Collect conceptor_C* variants
    from collections import defaultdict
    # size -> C -> [kt]
    data = defaultdict(lambda: defaultdict(list))
    for k, v in results.items():
        if not isinstance(v, dict) or 'metrics' not in v:
            continue
        variant = v.get('variant', '')
        if not variant.startswith('conceptor_C'):
            continue
        c_val = v.get('conceptor_C', 0.1)
        size = v['train_size']
        kt = v['metrics'].get('kendall_tau')
        if kt is not None:
            data[size][c_val].append(kt)

    if not data:
        log.warning("  No C sensitivity data. Skipping figure.")
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(data)))

    for idx, size in enumerate(sorted(data.keys())):
        c_vals = sorted(data[size].keys())
        means = [np.mean(data[size][c]) for c in c_vals]
        stds = [np.std(data[size][c], ddof=1) if len(data[size][c]) > 1 else 0 for c in c_vals]
        label_pct = GATES_LABELS[idx] if idx < len(GATES_LABELS) else f"{size}?"
        ax.errorbar(c_vals, means, yerr=stds, marker="o", capsize=4,
                    color=colors[idx], linewidth=2, markersize=7,
                    label=f"N={size} ({label_pct})")

    ax.set_xlabel("Conceptor constant $C$")
    ax.set_ylabel("Kendall's $\\tau$")
    ax.set_title("Sensitivity to Regularization Scale $C$ (NB-101)")
    ax.set_xscale("log")
    ax.legend(fontsize=9)

    _save_figure(fig, os.path.join(figures_dir, "fig_c_sensitivity.pdf"))
    log.info(f"  Saved fig_c_sensitivity.pdf and .png")


def _generate_fig_diagnostics(results: Dict, figures_dir: str, log: logging.Logger) -> None:
    """Generate adaptive gate behavior figure (mean alpha vs training size)."""
    log.info("Generating fig_diagnostics ...")

    from collections import defaultdict
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Group by training size
    size_data = defaultdict(lambda: {"alphas": [], "active": []})
    for key, val in results.items():
        if key == "variance_decomposition":
            continue
        if "mean_conceptor" in val:
            size = val.get("train_size", 0)
            size_data[size]["alphas"].append(val["mean_conceptor"])
            size_data[size]["active"].append(val["active_dims"])

    if not size_data:
        log.info("  No diagnostics data — skipping figure")
        return

    sizes = sorted(size_data.keys())
    mean_alphas = [np.mean(size_data[s]["alphas"]) for s in sizes]
    mean_active = [np.mean(size_data[s]["active"]) / 64 * 100 for s in sizes]  # percentage (hidden_dim=64)

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax2 = ax1.twinx()

    color1 = '#1f77b4'
    color2 = '#ff7f0e'

    ax1.plot(sizes, mean_alphas, 'o-', color=color1, label=r'Mean $\bar{\alpha}$', linewidth=2)
    ax2.plot(sizes, mean_active, 's--', color=color2, label='Active dims (%)', linewidth=2)

    # Annotate values
    for s, a, d in zip(sizes, mean_alphas, mean_active):
        ax1.annotate(f'{a:.2f}', (s, a), textcoords="offset points", xytext=(10, 5),
                     fontsize=9, color=color1)
        ax2.annotate(f'{d:.0f}%', (s, d), textcoords="offset points", xytext=(10, -10),
                     fontsize=9, color=color2)

    ax1.set_xlabel('Training size (N)')
    ax1.set_ylabel(r'Mean shrinkage coefficient $\bar{\alpha}$', color=color1)
    ax2.set_ylabel(r'Active dimensions (% with $\alpha_k > 0.5$)', color=color2)
    ax1.set_xscale('log')
    ax1.set_title('Adaptive Gate Behavior (NAS-Bench-101)')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right')

    fig.tight_layout()
    _save_figure(fig, os.path.join(figures_dir, "fig_diagnostics"))
    log.info(f"  Saved fig_diagnostics.pdf and .png")


def _generate_fig_downstream_nas(results: Dict, figures_dir: str, log: logging.Logger) -> None:
    """Generate downstream NAS figure (precision@K by predictor)."""
    log.info("Generating fig_downstream_nas ...")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from collections import defaultdict

    # Group results by benchmark and model
    bench_model_data = defaultdict(lambda: defaultdict(list))
    for key, val in results.items():
        if "error" in val or "precision_at_100" not in val:
            continue
        bench = val.get("benchmark", "unknown")
        model = val.get("model", "unknown")
        bench_model_data[bench][model].append(val["precision_at_100"])

    if not bench_model_data:
        log.info("  No downstream NAS data — skipping figure")
        return

    model_display = {
        "AFOI_BF": "FORGE",
        "AFOI": "FORGE\n(no bwd)",
        "TA_GATES_OFFICIAL": "TA-GATES",
        "GATES_OFFICIAL": "GATES",
        "GIN": "GIN",
    }

    benchmarks = sorted(bench_model_data.keys())
    n_bench = len(benchmarks)

    fig, axes = plt.subplots(1, n_bench, figsize=(5 * n_bench, 5), sharey=True)
    if n_bench == 1:
        axes = [axes]

    colors = sns.color_palette("colorblind", n_colors=5)

    for ax, bench in zip(axes, benchmarks):
        models_data = bench_model_data[bench]
        model_names = sorted(models_data.keys(),
                             key=lambda m: -np.mean(models_data[m]))
        x = range(len(model_names))
        means = [np.mean(models_data[m]) for m in model_names]
        stds = [np.std(models_data[m]) for m in model_names]
        labels = [model_display.get(m, m) for m in model_names]

        bars = ax.bar(x, means, yerr=stds, capsize=4,
                      color=colors[:len(model_names)], alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(bench.replace("_", " ").title())
        ax.set_ylabel("Precision@100" if ax == axes[0] else "")

    fig.suptitle("Downstream NAS: Predictor-Guided Architecture Search", fontsize=13)
    fig.tight_layout()
    _save_figure(fig, os.path.join(figures_dir, "fig_downstream_nas"))
    log.info(f"  Saved fig_downstream_nas.pdf and .png")


def _generate_fig_precision_at_k(
    results: Dict, figures_dir: str, log: logging.Logger,
) -> None:
    """Generate P@top-K figure: precision at top-1% and top-5% across training sizes.

    Shows how well each predictor identifies the truly best architectures --
    the practical metric for predictor-guided NAS.
    """
    log.info("Generating fig_precision_at_k ...")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p1_data = _collect_metric_by_model_size(results, "top1pct_precision")
    p5_data = _collect_metric_by_model_size(results, "top5pct_precision")

    if not p1_data and not p5_data:
        log.warning("  No precision@K data available. Skipping figure.")
        return

    models_order = [
        "AFOI_BF", "TA_GATES_OFFICIAL", "GATES_OFFICIAL", "GIN", "RF",
    ]
    display = {
        "AFOI_BF": "FORGE (ours)",
        "TA_GATES_OFFICIAL": "TA-GATES",
        "GATES_OFFICIAL": "GATES",
        "GIN": "GIN",
        "RF": "Random Forest",
    }
    # Colorblind-safe palette (Wong 2011, Nature Methods)
    colors = {
        "AFOI_BF": "#0072B2",       # blue
        "TA_GATES_OFFICIAL": "#E69F00",  # orange
        "GATES_OFFICIAL": "#009E73",     # green
        "GIN": "#CC79A7",               # pink
        "RF": "#999999",                 # grey
    }
    markers = {
        "AFOI_BF": "o",
        "TA_GATES_OFFICIAL": "s",
        "GATES_OFFICIAL": "^",
        "GIN": "D",
        "RF": "v",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, (metric_data, metric_label) in zip(axes, [
        (p1_data, "P@top-1%"),
        (p5_data, "P@top-5%"),
    ]):
        if not metric_data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12)
            ax.set_title(metric_label)
            continue

        for model in models_order:
            size_dict = metric_data.get(model, {})
            if not size_dict:
                continue
            sizes = sorted(size_dict.keys())
            means = [np.mean(size_dict[s]) for s in sizes]
            stds = [np.std(size_dict[s], ddof=1) if len(size_dict[s]) > 1 else 0
                    for s in sizes]
            ax.errorbar(
                sizes, means, yerr=stds,
                marker=markers.get(model, "o"), capsize=4,
                color=colors.get(model, "gray"),
                linewidth=2, markersize=7,
                label=display.get(model, model),
            )

        ax.set_xlabel("Training set size $N$")
        ax.set_ylabel(metric_label)
        ax.set_title(f"NAS-Bench-101: {metric_label}")
        ax.set_xscale("log")
        ax.legend(fontsize=8)

    fig.tight_layout()
    _save_figure(fig, os.path.join(figures_dir, "fig_precision_at_k"))
    log.info(f"  Saved fig_precision_at_k.pdf and .png")


# ===================================================================
# Main CLI
# ===================================================================

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="FORGE -- Comprehensive Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_experiments.py --experiment nb101
  python scripts/run_experiments.py --experiment all --quick
  python scripts/run_experiments.py --experiment ablation --seeds 10
  python scripts/run_experiments.py --experiment all --seeds 50
        """,
    )
    parser.add_argument(
        "--experiment",
        type=str,
        choices=["nb101", "nb201", "nb301", "transnas", "ablation", "ensemble", "diagnostics", "all"],
        required=True,
        help="Which experiment to run.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick validation mode: 2 seeds, reduced training sizes.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_SEEDS,
        help=f"Number of random seeds per configuration (default: {DEFAULT_SEEDS}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for results (default: experiments/publication_YYYYMMDD).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the experiment runner."""
    args = parse_args()

    # Output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(
            str(PROJECT_ROOT), "experiments", f"publication_{timestamp}"
        )
    os.makedirs(output_dir, exist_ok=True)

    log = setup_logging(output_dir, f"experiment_{args.experiment}")

    log.info("FORGE Experiment Runner")
    log.info(f"  Experiment:  {args.experiment}")
    log.info(f"  Seeds:       {QUICK_SEEDS if args.quick else args.seeds}")
    log.info(f"  Quick mode:  {args.quick}")
    log.info(f"  Output dir:  {output_dir}")
    hw = _get_hw()
    log.info(f"  Device:      {hw.device} ({hw.device_name})")
    log.info(f"  Memory:      {hw.total_memory_gb:.1f} GB")
    log.info(f"  Batch size:  {hw.optimal_batch_size} (auto)")
    log.info(f"  Workers:     {hw.optimal_workers}")
    log.info(f"  Timestamp:   {datetime.now().isoformat()}")
    log.info("")

    t0 = time.time()

    experiments_to_run = []
    if args.experiment == "all":
        experiments_to_run = ["nb101", "ablation", "nb201", "nb301", "transnas", "ensemble", "diagnostics", "downstream_nas"]
    else:
        experiments_to_run = [args.experiment]

    for exp_name in experiments_to_run:
        exp_t0 = time.time()

        if exp_name == "nb101":
            run_nb101_experiment(
                output_dir, seeds=args.seeds, quick=args.quick, logger=log,
            )
        elif exp_name == "ablation":
            run_ablation_experiment(
                output_dir, seeds=args.seeds, quick=args.quick, logger=log,
            )
        elif exp_name == "nb201":
            run_nb201_experiment(
                output_dir, seeds=args.seeds, quick=args.quick, logger=log,
            )
        elif exp_name == "ensemble":
            run_ensemble_experiment(
                output_dir, seeds=args.seeds, quick=args.quick, logger=log,
            )
        elif exp_name == "diagnostics":
            run_diagnostics_experiment(
                output_dir, seeds=args.seeds, quick=args.quick, logger=log,
            )
        elif exp_name == "nb301":
            run_nb301_experiment(
                output_dir, seeds=args.seeds, quick=args.quick, logger=log,
            )
        elif exp_name == "transnas":
            run_transnas_experiment(
                output_dir, seeds=args.seeds, quick=args.quick, logger=log,
            )
        elif exp_name == "downstream_nas":
            run_downstream_nas_experiment(
                output_dir, seeds=args.seeds, quick=args.quick, logger=log,
            )

        elapsed = time.time() - exp_t0
        log.info(f"Experiment '{exp_name}' completed in {elapsed/60:.1f} minutes.")

    # Generate all publication materials
    log.info("")
    generate_all_publications(output_dir, logger=log)

    total_elapsed = time.time() - t0
    log.info("")
    log.info(f"All done. Total time: {total_elapsed/3600:.2f} hours.")
    log.info(f"Results directory: {output_dir}")


if __name__ == "__main__":
    main()
