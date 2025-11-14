"""
NAS-Bench-101 Dataset Loader

This module provides data loading utilities for the NAS-Bench-101 dataset.
It handles:
- Loading architecture specifications from tfrecord format
- Converting to PyTorch Geometric Data objects
- Train/val/test splitting with stratification
- Efficient batching and caching
"""

import os
import pickle
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import warnings

import numpy as np
import torch
from torch_geometric.data import Dataset, Data
from tqdm import tqdm

from gnn_nas.data.graph_converter import architecture_to_graph

logger = logging.getLogger(__name__)

# Use official NAS-Bench-101 API through adapter
from gnn_nas.data.nasbench_api_adapter import load_nasbench_adapter, verify_installation


class NASBench101Dataset(Dataset):
    """
    PyTorch Geometric Dataset for NAS-Bench-101.

    The dataset contains 423,624 unique neural network architectures,
    each evaluated on CIFAR-10. This provides ground truth performance
    without needing to train networks.

    Args:
        root: Root directory for data storage
        nasbench_path: Path to nasbench_full.tfrecord file
        split: 'train', 'val', or 'test'
        train_ratio: Fraction of data for training (default: 0.8)
        val_ratio: Fraction of data for validation (default: 0.1)
        test_ratio: Fraction of data for testing (default: 0.1)
        max_samples: Maximum number of samples to load (None = all)
        cache_graphs: Whether to cache converted graphs (default: True)
        seed: Random seed for splitting
    """

    def __init__(
        self,
        root: str,
        nasbench_path: str,
        split: str = 'train',
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        max_samples: Optional[int] = None,
        cache_graphs: bool = True,
        seed: int = 42
    ):
        self.nasbench_path = nasbench_path
        self.split = split
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.max_samples = max_samples
        self.cache_graphs = cache_graphs
        self.seed = seed

        # Validate split ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
        assert split in ['train', 'val', 'test'], \
            f"Split must be 'train', 'val', or 'test', got {split}"

        # Check if nasbench file exists
        if not os.path.exists(nasbench_path):
            raise FileNotFoundError(
                f"NAS-Bench-101 file not found at {nasbench_path}\n"
                f"Download with: wget https://storage.googleapis.com/nasbench/nasbench_full.tfrecord"
            )

        super().__init__(root)

        # Load the dataset
        self._load_data()

    @property
    def raw_file_names(self) -> List[str]:
        return [os.path.basename(self.nasbench_path)]

    @property
    def processed_file_names(self) -> List[str]:
        """Names of processed files"""
        cache_file = f'nasbench_cache_{self.split}_seed{self.seed}.pkl'
        if self.max_samples is not None:
            cache_file = f'nasbench_cache_{self.split}_n{self.max_samples}_seed{self.seed}.pkl'
        return [cache_file]

    def _load_data(self):
        """Load and process NAS-Bench-101 data"""
        cache_path = Path(self.processed_dir) / self.processed_file_names[0]

        if cache_path.exists() and self.cache_graphs:
            logger.info(f"Loading cached dataset from {cache_path}")
            with open(cache_path, 'rb') as f:
                cache = pickle.load(f)
                self.data_list = cache['data_list']
                self.hash_to_idx = cache['hash_to_idx']
            logger.info(f"Loaded {len(self.data_list)} graphs from cache")
            return

        logger.info(f"Loading NAS-Bench-101 from {self.nasbench_path}")
        nasbench = load_nasbench_adapter(self.nasbench_path)

        # Get all unique architectures
        all_hashes = nasbench.get_all_hashes()
        logger.info(f"Found {len(all_hashes)} unique architectures in NAS-Bench-101")

        # Deterministic shuffle
        np.random.seed(self.seed)
        np.random.shuffle(all_hashes)

        # Split into train/val/test
        n_total = len(all_hashes)
        n_train = int(n_total * self.train_ratio)
        n_val = int(n_total * self.val_ratio)

        if self.split == 'train':
            hashes = all_hashes[:n_train]
        elif self.split == 'val':
            hashes = all_hashes[n_train:n_train + n_val]
        else:  # test
            hashes = all_hashes[n_train + n_val:]

        # Limit number of samples if specified
        if self.max_samples is not None:
            hashes = hashes[:self.max_samples]

        logger.info(f"Processing {len(hashes)} {self.split} architectures...")

        # Convert to PyG graphs
        self.data_list = []
        self.hash_to_idx = {}

        for idx, h in enumerate(tqdm(hashes, desc=f"Converting {self.split} graphs")):
            try:
                # Get architecture specification
                fixed_metrics, computed_metrics = nasbench.get_metrics(h)
                spec = fixed_metrics['module_adjacency']
                ops = fixed_metrics['module_operations']

                # Get mean validation accuracy (averaged over runs, 108 epochs)
                # This is the target we want to predict
                val_accs = []
                for run in computed_metrics:
                    # Use final validation accuracy (108 epochs)
                    if 108 in run:
                        val_accs.append(run[108]['final_validation_accuracy'])

                if len(val_accs) == 0:
                    logger.warning(f"No validation accuracy found for hash {h}, skipping")
                    continue

                target = float(np.mean(val_accs))

                # Convert to PyG graph
                graph = architecture_to_graph(
                    adjacency=spec,
                    operations=ops,
                    target=target
                )

                # Store hash as metadata (not in the batched data)
                graph.hash = h

                self.data_list.append(graph)
                self.hash_to_idx[h] = idx

            except Exception as e:
                logger.warning(f"Error processing architecture {h}: {e}")
                continue

        logger.info(f"Successfully converted {len(self.data_list)} {self.split} graphs")

        # Cache if requested
        if self.cache_graphs:
            logger.info(f"Caching dataset to {cache_path}")
            os.makedirs(self.processed_dir, exist_ok=True)
            with open(cache_path, 'wb') as f:
                pickle.dump({
                    'data_list': self.data_list,
                    'hash_to_idx': self.hash_to_idx
                }, f)

    def len(self) -> int:
        return len(self.data_list)

    def get(self, idx: int) -> Data:
        return self.data_list[idx]

    def get_by_hash(self, h: str) -> Optional[Data]:
        """Get graph by NAS-Bench-101 hash"""
        idx = self.hash_to_idx.get(h)
        if idx is not None:
            return self.data_list[idx]
        return None


def create_nasbench_dataloaders(
    nasbench_path: str,
    root: str = 'data/processed',
    batch_size: int = 64,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    num_workers: int = 0,
    seed: int = 42
) -> Tuple:
    """
    Create train/val/test data loaders for NAS-Bench-101.

    Args:
        nasbench_path: Path to nasbench_full.tfrecord
        root: Root directory for cached data
        batch_size: Batch size for training
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for testing
        max_train_samples: Max training samples (None = all)
        max_val_samples: Max validation samples (None = all)
        max_test_samples: Max test samples (None = all)
        num_workers: Number of data loading workers
        seed: Random seed

    Returns:
        (train_loader, val_loader, test_loader)
    """
    from torch_geometric.loader import DataLoader

    # Create datasets
    train_dataset = NASBench101Dataset(
        root=root,
        nasbench_path=nasbench_path,
        split='train',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        max_samples=max_train_samples,
        seed=seed
    )

    val_dataset = NASBench101Dataset(
        root=root,
        nasbench_path=nasbench_path,
        split='val',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        max_samples=max_val_samples,
        seed=seed
    )

    test_dataset = NASBench101Dataset(
        root=root,
        nasbench_path=nasbench_path,
        split='test',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        max_samples=max_test_samples,
        seed=seed
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    logger.info(f"Created data loaders:")
    logger.info(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    logger.info(f"  Val: {len(val_dataset)} samples, {len(val_loader)} batches")
    logger.info(f"  Test: {len(test_dataset)} samples, {len(test_loader)} batches")

    return train_loader, val_loader, test_loader
