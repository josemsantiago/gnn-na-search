"""
Data loader utilities for creating train/val/test data loaders.
"""

import logging
from typing import Tuple, Optional, Dict, Any
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as PyGDataLoader

from gnn_nas.data.dataset import NASBench101Dataset, collate_fn


logger = logging.getLogger(__name__)


def create_data_loaders(
    data_path: str,
    batch_size: int = 64,
    num_workers: int = 4,
    target_metric: str = 'validation_accuracy',
    cache_dir: Optional[str] = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    normalize_target: bool = True,
    max_samples: Optional[int] = None,
    **kwargs
) -> Tuple[PyGDataLoader, PyGDataLoader, PyGDataLoader, Dict[str, Any]]:
    """
    Create train, validation, and test data loaders.

    Args:
        data_path: Path to NAS-Bench-101 data file
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        target_metric: Target metric to predict
        cache_dir: Directory for caching processed data
        train_ratio: Training data ratio
        val_ratio: Validation data ratio
        test_ratio: Test data ratio
        seed: Random seed
        normalize_target: Whether to normalize targets
        max_samples: Maximum number of samples (for debugging)
        **kwargs: Additional arguments passed to DataLoader

    Returns:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        metadata: Dictionary with dataset statistics and information
    """
    logger.info("Creating data loaders...")

    # Create training dataset first to get normalization statistics
    train_dataset = NASBench101Dataset(
        data_path=data_path,
        split='train',
        target_metric=target_metric,
        cache_dir=cache_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        normalize_target=normalize_target,
        max_samples=max_samples,
    )

    # Get training statistics for consistent normalization across all splits
    train_stats = train_dataset.get_statistics()

    # Create val and test datasets using training statistics
    val_dataset = NASBench101Dataset(
        data_path=data_path,
        split='val',
        target_metric=target_metric,
        cache_dir=cache_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        normalize_target=normalize_target,
        max_samples=max_samples,
        normalization_stats=train_stats,  # Use training stats for proper ML practice
    )

    test_dataset = NASBench101Dataset(
        data_path=data_path,
        split='test',
        target_metric=target_metric,
        cache_dir=cache_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        normalize_target=normalize_target,
        max_samples=max_samples,
        normalization_stats=train_stats,  # Use training stats for proper ML practice
    )

    # Create data loaders
    train_loader = PyGDataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        **kwargs
    )

    val_loader = PyGDataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        **kwargs
    )

    test_loader = PyGDataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        **kwargs
    )

    # Gather metadata
    metadata = {
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset),
        'total_size': len(train_dataset) + len(val_dataset) + len(test_dataset),
        'statistics': train_dataset.get_statistics(),
        'target_metric': target_metric,
        'normalize_target': normalize_target,
    }

    logger.info(f"Created data loaders:")
    logger.info(f"  Train: {metadata['train_size']} samples, "
               f"{len(train_loader)} batches")
    logger.info(f"  Val: {metadata['val_size']} samples, "
               f"{len(val_loader)} batches")
    logger.info(f"  Test: {metadata['test_size']} samples, "
               f"{len(test_loader)} batches")

    return train_loader, val_loader, test_loader, metadata
