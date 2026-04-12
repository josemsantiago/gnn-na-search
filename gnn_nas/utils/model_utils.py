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

    return {
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "batch_size": batch_size,
        "weight_decay": wd,
        "lr": base_lr,
    }
