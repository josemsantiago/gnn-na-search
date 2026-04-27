"""Model utilities."""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional
import logging


logger = logging.getLogger(__name__)


def count_parameters(model: nn.Module) -> int:
    """
    Count number of trainable parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(
    model: nn.Module,
    save_path: str,
    metadata: Optional[Dict[str, Any]] = None
):
    """
    Save model to disk.

    Args:
        model: Model to save
        save_path: Path to save model
        metadata: Optional metadata to save with model
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {
        'model_state_dict': model.state_dict(),
        'model_config': model.get_config() if hasattr(model, 'get_config') else {},
    }

    if metadata:
        save_dict['metadata'] = metadata

    torch.save(save_dict, save_path)
    logger.info(f"Saved model to {save_path}")


def load_model(
    model: nn.Module,
    load_path: str,
    device: str = 'cpu'
) -> nn.Module:
    """
    Load model from disk.

    Args:
        model: Model instance to load weights into
        load_path: Path to saved model
        device: Device to load model on

    Returns:
        Loaded model
    """
    load_path = Path(load_path)

    if not load_path.exists():
        raise FileNotFoundError(f"Model file not found: {load_path}")

    checkpoint = torch.load(load_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    logger.info(f"Loaded model from {load_path}")

    return model


def get_model_size_mb(model: nn.Module) -> float:
    """
    Get model size in megabytes.

    Args:
        model: PyTorch model

    Returns:
        Model size in MB
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_mb = (param_size + buffer_size) / (1024 ** 2)
    return size_mb


def auto_training_config(
    n_train: int,
    n_params: int,
    base_epochs: int = 200,
    base_batch_size: int = 512,
    base_weight_decay: float = 1e-4,
    base_lr: float = 0.001,
) -> dict:
    """
    Auto-compute training hyperparameters from data and model properties.

    Part of FORGE's self-configuring philosophy: the model adapts its
    functional complexity via shrinkage/VN-gate/backward-flow, and the
    training budget auto-scales with the data/model ratio. No manual
    tuning needed across benchmarks.

    The formulas are calibrated to the NAS predictor regime:
    - Small N (50-500): more epochs, stronger regularization
    - Large N (1000-5000): moderate epochs, lighter regularization
    - Model size ~1M params: weight decay scales with overparameterization

    Args:
        n_train: Number of training architectures.
        n_params: Number of trainable model parameters.
        base_epochs: Base epoch count (default 200).
        base_batch_size: Base batch size cap (default 512).
        base_weight_decay: Base weight decay (default 1e-4).
        base_lr: Learning rate (fixed, not auto-scaled).

    Returns:
        Dict with: epochs, warmup_epochs, batch_size, weight_decay, lr
    """
    import math

    # --- Epochs: scale with sqrt(n_train) ---
    # More data → more epochs to extract signal. sqrt scaling prevents
    # excessive training at very large N.
    # At n_train=1000: epochs=200 (base). At n_train=100: ~140. At n_train=5000: ~316.
    epoch_scale = math.sqrt(max(n_train, 10) / 1000.0)
    epochs = max(100, min(500, int(base_epochs * epoch_scale)))

    # --- Warmup: disabled by default ---
    # Ad-hoc validation (5 seeds, NB-101 N=2118) showed warmup=0 matches
    # warmup=10. The backward flow converges fine without warmup.
    warmup_epochs = 0

    # --- Batch size: min(n_train, base) ---
    # Full-batch for small N, capped for large N.
    batch_size = min(n_train, base_batch_size)

    # --- Weight decay: scale with overparameterization ratio ---
    # Higher params/data ratio → stronger regularization.
    # At ratio=1000 (1M params / 1K data): wd=1e-4 (base).
    # At ratio=200 (1M / 5K): wd=2e-5.
    # At ratio=5000 (1M / 200): wd=5e-4.
    ratio = n_params / max(n_train, 1)
    wd = min(1e-3, max(1e-5, base_weight_decay * ratio / 1000.0))

    # --- Dropout: coordinate with weight decay and β ---
    has_beta = True  # FORGE always has hierarchical β
    dp = auto_dropout(wd, has_beta=has_beta)

    return {
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "batch_size": batch_size,
        "weight_decay": wd,
        "lr": base_lr,
        "dropout": dp,
    }


def auto_h(n_train: int, C_width: float = 1.0, base_h: int = 64,
           epsilon: float = 0.001) -> int:
    """
    Auto-compute hidden dimension ceiling from shrinkage saturation analysis.

    Derived from the hierarchical Wiener shrinkage formula:

        β_j = var_j / (var_j + C_width · log(h) / N)

    The shrinkage pressure λ_w = C_width · log(h) / N becomes negligible
    when N exceeds a threshold, causing β → 1 for all neurons (no pruning).
    At that point, h is a binding ceiling and should increase.

    The saturation threshold is:
        N_threshold = log(base_h) / epsilon

    For N > N_threshold, h scales as:
        h = base_h · sqrt(N / N_threshold)

    This keeps λ_w ≈ epsilon (meaningful β pressure) at any N.

    No hardcoded thresholds — everything derives from C_width and base_h.

    Args:
        n_train: Number of training samples.
        C_width: Fixed width shrinkage constant (default 1.0).
        base_h: Base hidden dimension (default 64, optimal for small-medium N).
        epsilon: Shrinkage pressure floor (default 0.001).

    Returns:
        Hidden dimension, rounded to a standard size.

    Examples:
        N=200  → h=64  (below threshold, β operates healthily)
        N=4000 → h=64  (at threshold)
        N=8000 → h=96  (β saturated at h=64, scale up)
        N=16000→ h=128 (further scaling)
    """
    import math

    # Saturation threshold: derived from when λ_w = Cw·log(h)/N < epsilon
    N_threshold = math.log(max(base_h, 2)) / epsilon

    if n_train <= N_threshold:
        return base_h

    # Scale h so β maintains meaningful pressure at larger N
    h_raw = base_h * math.sqrt(n_train / N_threshold)

    # Round to nearest standard size (powers-of-2-ish for GPU efficiency)
    sizes = [32, 48, 64, 96, 128, 192, 256, 384]
    h = min(sizes, key=lambda s: abs(s - h_raw))

    return h


def auto_K(graphs, min_K: int = 3, max_K: int = 7) -> int:
    """
    Auto-compute optimal number of GNN layers from graph topology.

    The number of message-passing rounds should match the graph diameter
    so that information can propagate between any two nodes. We use:

        K = clamp(ceil(mean_diameter) + 1, min_K, max_K)

    The +1 accounts for the readout needing one extra aggregation beyond
    the diameter for full receptive field coverage.

    Benchmark calibration:
        NB-101: diameter 3.0±0.5 → K=4-5 (variable DAGs, 4-7 nodes)
        NB-201: diameter 1.0±0.0 → K=3   (fixed 4-node fully-connected)
        NB-301: diameter ~3-4    → K=4-5  (DARTS cells, 7-10 nodes)
        TransNAS: diameter ~1    → K=3    (fixed topology like NB-201)

    Args:
        graphs: List of PyG Data objects (samples a subset for efficiency).
        min_K: Minimum layers (default 3 — enough for any connected graph).
        max_K: Maximum layers (default 7 — diminishing returns beyond this).

    Returns:
        Optimal number of GNN layers.
    """
    import math
    import numpy as np

    try:
        from torch_geometric.utils import to_networkx
        import networkx as nx
    except ImportError:
        return 5  # safe default

    # Sample up to 200 graphs for efficiency
    sample_size = min(200, len(graphs))
    rng = np.random.RandomState(0)
    sample_idx = rng.choice(len(graphs), sample_size, replace=False)

    diameters = []
    for i in sample_idx:
        g = graphs[i]
        G = to_networkx(g, to_undirected=True)
        if nx.is_connected(G):
            diameters.append(nx.diameter(G))

    if not diameters:
        return 5  # safe default

    mean_diam = np.mean(diameters)
    K = int(math.ceil(mean_diam)) + 1
    K = max(min_K, min(max_K, K))

    return K


def auto_dropout(
    weight_decay: float,
    has_beta: bool = True,
    base_dropout: float = 0.15,
) -> float:
    """
    Auto-compute dropout rate, coordinating with weight decay and β.

    Dropout and weight decay both regularize — using both at full strength
    causes over-regularization. Additionally, when hierarchical β is active,
    it already suppresses low-variance neurons, making heavy dropout redundant.

    Formula:
        dropout = base_dropout * wd_factor * beta_factor

    where:
        wd_factor = 1 / (1 + wd / 1e-4)    — backs off as wd increases
        beta_factor = 0.5 if β active, 1.0 otherwise

    Calibration:
        wd=0, no β:      dropout = 0.15  (full regularization from dropout)
        wd=1e-4, no β:   dropout = 0.075 (split regularization budget)
        wd=1e-4, with β: dropout = 0.038 (β handles most suppression)
        wd=1e-3, with β: dropout = 0.007 (heavy wd + β → minimal dropout)

    Args:
        weight_decay: Weight decay value from auto_training_config.
        has_beta: Whether hierarchical β (neuron shrinkage) is active.
        base_dropout: Maximum dropout when no other regularization is active.

    Returns:
        Dropout rate in [0.0, base_dropout].
    """
    # Weight decay factor: more wd → less dropout
    wd_factor = 1.0 / (1.0 + weight_decay / 1e-4)

    # β factor: if β is active, it handles neuron suppression
    beta_factor = 0.5 if has_beta else 1.0

    dropout = base_dropout * wd_factor * beta_factor
    return round(max(0.0, min(base_dropout, dropout)), 4)
