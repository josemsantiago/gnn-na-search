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
