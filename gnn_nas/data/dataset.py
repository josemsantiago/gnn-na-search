"""
NAS-Bench-101 Dataset loader with graph conversion.

This module provides a PyTorch-compatible dataset for loading NAS-Bench-101
architectures and converting them to graph representations.
"""

import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import logging
from tqdm import tqdm

try:
    from nasbench import api
except ImportError:
    api = None
    logging.warning("nasbench not installed. Install with: pip install nasbench")

from gnn_nas.data.graph_converter import architecture_to_graph


logger = logging.getLogger(__name__)


class NASBench101Dataset(Dataset):
    """
    Dataset for NAS-Bench-101 architectures as graphs.

    NAS-Bench-101 contains 423,624 unique neural network architectures,
    each trained and evaluated on CIFAR-10.
    """

    def __init__(
        self,
        data_path: str,
        split: str = 'train',
        target_metric: str = 'validation_accuracy',
        cache_dir: Optional[str] = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
        normalize_target: bool = True,
        max_samples: Optional[int] = None,
    ):
        """
        Initialize NAS-Bench-101 dataset.

        Args:
            data_path: Path to nasbench_only108.tfrecord file
            split: 'train', 'val', or 'test'
            target_metric: Metric to predict ('validation_accuracy', 'test_accuracy', 'training_time')
            cache_dir: Directory to cache processed graphs
            train_ratio: Ratio of data for training
            val_ratio: Ratio of data for validation
            test_ratio: Ratio of data for testing
            seed: Random seed for splitting
            normalize_target: Whether to normalize target values
            max_samples: Maximum number of samples to load (for debugging)
        """
        super().__init__()

        self.data_path = data_path
        self.split = split
        self.target_metric = target_metric
        self.cache_dir = cache_dir
        self.normalize_target = normalize_target
        self.max_samples = max_samples

        # Validate splits
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

        # Setup cache
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            self.cache_file = os.path.join(
                cache_dir,
                f"nasbench101_{split}_{target_metric}_seed{seed}.pkl"
            )
        else:
            self.cache_file = None

        # Load or process data
        self.data: List[Data] = []
        self.statistics: Dict[str, float] = {}

        self._load_data()

    def _load_data(self):
        """Load and process NAS-Bench-101 data."""
        # Try to load from cache first
        if self.cache_file and os.path.exists(self.cache_file):
            logger.info(f"Loading cached data from {self.cache_file}")
            with open(self.cache_file, 'rb') as f:
                cache_data = pickle.load(f)
                self.data = cache_data['data']
                self.statistics = cache_data['statistics']
            logger.info(f"Loaded {len(self.data)} graphs from cache")
            return

        # Load from NAS-Bench-101
        logger.info(f"Loading NAS-Bench-101 from {self.data_path}")

        if api is None:
            raise ImportError(
                "nasbench is not installed. Please install it with:\n"
                "pip install nasbench"
            )

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"NAS-Bench-101 data file not found at {self.data_path}\n"
                "Download it from: https://github.com/google-research/nasbench\n"
                "Place it in data/raw/nasbench_only108.tfrecord"
            )

        # Load NAS-Bench-101 API
        nasbench = api.NASBench(self.data_path)

        # Get all architecture hashes
        all_hashes = list(nasbench.hash_iterator())
        logger.info(f"Total architectures in NAS-Bench-101: {len(all_hashes)}")

        # Limit samples if specified
        if self.max_samples:
            np.random.seed(self.seed)
            all_hashes = np.random.choice(
                all_hashes,
                size=min(self.max_samples, len(all_hashes)),
                replace=False
            ).tolist()
            logger.info(f"Limited to {len(all_hashes)} samples")

        # Split data
        split_indices = self._split_data(len(all_hashes))

        # Process architectures
        all_targets = []
        all_graphs = []

        logger.info(f"Processing {len(split_indices)} architectures for {self.split} split")

        for idx in tqdm(split_indices, desc=f"Loading {self.split} data"):
            arch_hash = all_hashes[idx]

            # Get architecture specification
            try:
                fixed_metrics, computed_metrics = nasbench.get_metrics_from_hash(arch_hash)

                # Get matrix and operations
                matrix = fixed_metrics['module_adjacency']
                operations = fixed_metrics['module_operations']

                # Get target metric (average over multiple runs)
                target = self._extract_target(computed_metrics)

                if target is None:
                    continue

                all_targets.append(target)

                # Convert to graph (target will be added after normalization)
                graph = architecture_to_graph(matrix, operations, target=None)
                graph.arch_hash = arch_hash  # Store hash for reference

                all_graphs.append(graph)

            except Exception as e:
                logger.warning(f"Failed to process architecture {arch_hash}: {e}")
                continue

        # Compute statistics
        all_targets = np.array(all_targets)
        self.statistics = {
            'mean': float(np.mean(all_targets)),
            'std': float(np.std(all_targets)),
            'min': float(np.min(all_targets)),
            'max': float(np.max(all_targets)),
            'median': float(np.median(all_targets)),
        }

        logger.info(f"Target statistics: {self.statistics}")

        # Normalize targets and add to graphs
        if self.normalize_target:
            # Normalize to [0, 1]
            targets_norm = (all_targets - self.statistics['min']) / \
                          (self.statistics['max'] - self.statistics['min'])
        else:
            targets_norm = all_targets

        for graph, target in zip(all_graphs, targets_norm):
            graph.y = torch.tensor([target], dtype=torch.float32)

        self.data = all_graphs

        # Cache processed data
        if self.cache_file:
            logger.info(f"Caching processed data to {self.cache_file}")
            with open(self.cache_file, 'wb') as f:
                pickle.dump({
                    'data': self.data,
                    'statistics': self.statistics,
                }, f)

        logger.info(f"Loaded {len(self.data)} graphs for {self.split} split")

    def _split_data(self, total_size: int) -> List[int]:
        """Split data indices into train/val/test."""
        np.random.seed(self.seed)
        indices = np.random.permutation(total_size)

        train_end = int(total_size * self.train_ratio)
        val_end = train_end + int(total_size * self.val_ratio)

        if self.split == 'train':
            return indices[:train_end].tolist()
        elif self.split == 'val':
            return indices[train_end:val_end].tolist()
        elif self.split == 'test':
            return indices[val_end:].tolist()
        else:
            raise ValueError(f"Invalid split: {self.split}")

    def _extract_target(self, computed_metrics: Dict) -> Optional[float]:
        """
        Extract target metric from computed metrics.

        NAS-Bench-101 has multiple runs (3 different seeds) and epochs (4, 12, 36, 108).
        We typically use the final epoch (108) and average over runs.
        """
        try:
            # Get metrics at final epoch (108)
            final_epoch = 108

            if self.target_metric == 'validation_accuracy':
                # Average validation accuracy over all runs at final epoch
                accuracies = [
                    run[final_epoch - 1]['final_validation_accuracy']
                    for run in computed_metrics[final_epoch]
                ]
                return float(np.mean(accuracies))

            elif self.target_metric == 'test_accuracy':
                # Average test accuracy over all runs at final epoch
                accuracies = [
                    run[final_epoch - 1]['final_test_accuracy']
                    for run in computed_metrics[final_epoch]
                ]
                return float(np.mean(accuracies))

            elif self.target_metric == 'training_time':
                # Average training time over all runs at final epoch
                times = [
                    run[final_epoch - 1]['final_training_time']
                    for run in computed_metrics[final_epoch]
                ]
                return float(np.mean(times))

            else:
                raise ValueError(f"Unknown target metric: {self.target_metric}")

        except (KeyError, IndexError) as e:
            logger.warning(f"Failed to extract target metric: {e}")
            return None

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.data)

    def __getitem__(self, idx: int) -> Data:
        """Get a single graph."""
        return self.data[idx]

    def denormalize_target(self, normalized_value: float) -> float:
        """
        Convert normalized target back to original scale.

        Args:
            normalized_value: Normalized target value in [0, 1]

        Returns:
            Original scale target value
        """
        if not self.normalize_target:
            return normalized_value

        return (normalized_value * (self.statistics['max'] - self.statistics['min']) +
                self.statistics['min'])

    def get_statistics(self) -> Dict[str, float]:
        """Get dataset statistics."""
        return self.statistics.copy()


class NASBench101InMemoryDataset(Dataset):
    """
    In-memory variant for faster access (useful for smaller subsets).
    Preloads all graphs into memory.
    """

    def __init__(self, graphs: List[Data]):
        """
        Initialize with preloaded graphs.

        Args:
            graphs: List of PyG Data objects
        """
        super().__init__()
        self.data = graphs

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Data:
        return self.data[idx]


def collate_fn(batch: List[Data]) -> Data:
    """
    Custom collate function for batching graphs.

    This is handled by PyTorch Geometric's batching mechanism.
    """
    from torch_geometric.data import Batch
    return Batch.from_data_list(batch)
