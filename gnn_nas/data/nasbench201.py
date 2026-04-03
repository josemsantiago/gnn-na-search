"""
NAS-Bench-201 Dataset Integration for GNN-NAS.

NAS-Bench-201 (NATS-Bench) provides a different search space from NAS-Bench-101:
- 15,625 unique architectures (vs 423,624 in NAS-Bench-101)
- Cell-based search space with 4 nodes and 6 edges
- 5 operation choices per edge: none, skip_connect, nor_conv_1x1, nor_conv_3x3, avg_pool_3x3
- Results on CIFAR-10, CIFAR-100, and ImageNet-16-120

This module enables:
1. Loading NAS-Bench-201 data
2. Converting architectures to graph representations
3. Cross-benchmark transfer learning experiments
4. Multi-dataset evaluation

Reference: Dong & Yang, "NAS-Bench-201: Extending the Scope of Reproducible
Neural Architecture Search" (ICLR 2020)

Author: Jose Santiago Echevarria
"""

import os
import json
import logging
import pickle
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm

from gnn_nas.constants import NASBench201
from gnn_nas.exceptions import (
    DataNotFoundError,
    DataLoadingError,
    DataValidationError,
    ArchitectureProcessingError,
    ErrorAggregator,
)

logger = logging.getLogger(__name__)


# =============================================================================
# NAS-Bench-201 API Wrapper
# =============================================================================

# Try to import NATS-Bench API
try:
    from nats_bench import create as create_nats_bench
    NATS_BENCH_AVAILABLE = True
except ImportError:
    NATS_BENCH_AVAILABLE = False
    create_nats_bench = None
    logger.warning(
        "NATS-Bench not installed. Install with: pip install nats_bench\n"
        "Download data from: https://github.com/D-X-Y/NATS-Bench"
    )


@dataclass
class NASBench201Architecture:
    """
    Container for a single NAS-Bench-201 architecture.

    Attributes:
        arch_str: Architecture string representation (e.g., "|nor_conv_3x3~0|+|...")
        arch_index: Index in the benchmark
        operations: List of operations for each edge
        accuracies: Dict mapping dataset -> accuracy
        training_time: Dict mapping dataset -> training time
        params: Number of parameters
        flops: FLOPs count
    """
    arch_str: str
    arch_index: int
    operations: List[str]
    accuracies: Dict[str, float] = field(default_factory=dict)
    training_time: Dict[str, float] = field(default_factory=dict)
    params: float = 0.0
    flops: float = 0.0
    latency: float = 0.0


class NASBench201API:
    """
    Wrapper for NAS-Bench-201 / NATS-Bench API.

    Provides a unified interface for accessing benchmark data, handling
    different API versions and data formats.
    """

    # NAS-Bench-201 constants
    OPERATIONS = NASBench201.OPERATIONS
    NUM_OPERATIONS = NASBench201.NUM_OPERATIONS
    NUM_NODES = NASBench201.NUM_NODES
    NUM_EDGES = NASBench201.NUM_EDGES
    DATASETS = NASBench201.DATASETS
    TOTAL_ARCHITECTURES = NASBench201.TOTAL_ARCHITECTURES

    def __init__(
        self,
        data_path: str,
        verbose: bool = True,
        hp: str = '200',  # Training epochs: '12', '200'
        fast_mode: bool = False,  # False for single bz2-pickle file, True for directory
    ):
        """
        Initialize NAS-Bench-201 API.

        Args:
            data_path: Path to NATS-Bench data directory or file
            verbose: Whether to print loading progress
            hp: Hyperparameter setting ('12' or '200' epochs)
            fast_mode: If False, load from single bz2-pickle file (slower but works with .tar)
                       If True, load from extracted directory (faster)
        """
        self.data_path = Path(data_path)
        self.verbose = verbose
        self.hp = hp
        self.fast_mode = fast_mode
        self._api = None
        self._cache: Dict[int, NASBench201Architecture] = {}

        self._load_api()

    def _load_api(self) -> None:
        """Load the NATS-Bench API."""
        if not NATS_BENCH_AVAILABLE:
            raise DataNotFoundError(
                path=str(self.data_path),
                message=(
                    "NATS-Bench package not installed. "
                    "Install with: pip install nats_bench"
                ),
            )

        if not self.data_path.exists():
            raise DataNotFoundError(
                path=str(self.data_path),
                message=(
                    f"NATS-Bench data not found at {self.data_path}. "
                    "Download from: https://github.com/D-X-Y/NATS-Bench"
                ),
            )

        try:
            logger.info(f"Loading NATS-Bench from {self.data_path} (fast_mode={self.fast_mode})...")
            self._api = create_nats_bench(
                str(self.data_path),
                search_space='tss',  # Topology Search Space
                fast_mode=self.fast_mode,
                verbose=self.verbose,
            )
            logger.info(f"Loaded NATS-Bench with {len(self._api)} architectures")
        except Exception as e:
            raise DataLoadingError(
                source=str(self.data_path),
                message=f"Failed to load NATS-Bench API: {e}",
            )

    def __len__(self) -> int:
        """Return number of architectures."""
        return len(self._api) if self._api else 0

    def get_architecture(
        self,
        index: int,
        dataset: str = 'cifar10',
    ) -> NASBench201Architecture:
        """
        Get architecture information by index.

        Args:
            index: Architecture index (0 to 15624)
            dataset: Dataset to get accuracy for

        Returns:
            NASBench201Architecture with all information
        """
        if index < 0 or index >= self.TOTAL_ARCHITECTURES:
            raise DataValidationError(message=f'Architecture index {index} out of range', field='arch_index', actual=index, expected=f"Must be between 0 and {self.TOTAL_ARCHITECTURES - 1}",
            )

        # Check cache
        cache_key = (index, dataset)
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            # Get architecture string
            arch_str = self._api.arch(index)

            # Parse operations from arch string
            operations = self._parse_arch_str(arch_str)

            # Get accuracy information
            info = self._api.get_more_info(
                index,
                dataset=dataset,
                hp=self.hp,
                is_random=False,
            )

            # Get cost info (params, flops, latency)
            cost_info = self._api.get_cost_info(
                index,
                dataset=dataset,
            )

            # Build architecture object
            arch = NASBench201Architecture(
                arch_str=arch_str,
                arch_index=index,
                operations=operations,
                accuracies={dataset: info.get('test-accuracy', 0.0) / 100.0},
                training_time={dataset: info.get('train-all-time', 0.0)},
                params=cost_info.get('params', 0.0),
                flops=cost_info.get('flops', 0.0),
                latency=cost_info.get('latency', 0.0),
            )

            # Cache result
            self._cache[cache_key] = arch
            return arch

        except Exception as e:
            raise ArchitectureProcessingError(
                arch_hash=str(index),
                message=f"Failed to load architecture {index}: {e}",
            )

    def get_all_accuracies(
        self,
        index: int,
    ) -> Dict[str, float]:
        """
        Get accuracies for all datasets for an architecture.

        Args:
            index: Architecture index

        Returns:
            Dict mapping dataset name -> accuracy
        """
        accuracies = {}
        for dataset in self.DATASETS:
            try:
                info = self._api.get_more_info(
                    index,
                    dataset=dataset,
                    hp=self.hp,
                    is_random=False,
                )
                accuracies[dataset] = info.get('test-accuracy', 0.0) / 100.0
            except Exception as e:
                logger.warning(f"Failed to get {dataset} accuracy for arch {index}: {e}")
                accuracies[dataset] = 0.0
        return accuracies

    def _parse_arch_str(self, arch_str: str) -> List[str]:
        """
        Parse architecture string into operation list.

        NAS-Bench-201 arch string format:
        |op0~0|+|op1~0|op2~1|+|op3~0|op4~1|op5~2|

        Returns:
            List of 6 operations corresponding to edges
        """
        operations = []

        # Remove outer pipes and split by '|+'
        parts = arch_str.replace('|', '').split('+')

        for part in parts:
            # Each part contains operation~node pairs
            edges = part.split('~')
            for i in range(0, len(edges) - 1, 2):
                if edges[i]:
                    operations.append(edges[i].strip())

        # Should have exactly 6 operations
        if len(operations) != self.NUM_EDGES:
            # Handle edge cases in parsing
            operations = self._robust_parse(arch_str)

        return operations

    def _robust_parse(self, arch_str: str) -> List[str]:
        """
        Robust parsing of architecture string.

        Handles edge cases in the NATS-Bench format.
        """
        import re
        # Match operation names followed by ~digit
        pattern = r'([a-z_0-9x]+)~\d'
        matches = re.findall(pattern, arch_str)

        if len(matches) != self.NUM_EDGES:
            logger.warning(
                f"Unexpected number of operations in '{arch_str}': "
                f"got {len(matches)}, expected {self.NUM_EDGES}"
            )
            # Pad or truncate
            while len(matches) < self.NUM_EDGES:
                matches.append('none')
            matches = matches[:self.NUM_EDGES]

        return matches

    def iterate_architectures(
        self,
        dataset: str = 'cifar10',
        limit: Optional[int] = None,
    ):
        """
        Iterate over all architectures.

        Args:
            dataset: Dataset to get accuracy for
            limit: Maximum number of architectures to yield

        Yields:
            NASBench201Architecture objects
        """
        total = min(limit, self.TOTAL_ARCHITECTURES) if limit else self.TOTAL_ARCHITECTURES

        for i in tqdm(range(total), desc="Loading architectures"):
            try:
                yield self.get_architecture(i, dataset=dataset)
            except Exception as e:
                logger.warning(f"Skipping architecture {i}: {e}")
                continue


# =============================================================================
# Graph Converter for NAS-Bench-201
# =============================================================================

class NASBench201GraphConverter:
    """
    Converts NAS-Bench-201 architectures to PyTorch Geometric graphs.

    The NAS-Bench-201 cell has a specific structure:
    - 4 nodes (0=input, 1-3=intermediate)
    - 6 edges connecting nodes: (0,1), (0,2), (1,2), (0,3), (1,3), (2,3)
    - Each edge has one of 5 operations

    Node features include:
    - Position in the cell (input, intermediate, or output aggregation)
    - Aggregated operation information from incoming edges
    - In/out degree statistics
    """

    # Edge connections in NAS-Bench-201 cell
    # Format: (from_node, to_node)
    EDGE_CONNECTIONS = [
        (0, 1),  # Edge 0: Input -> Node 1
        (0, 2),  # Edge 1: Input -> Node 2
        (1, 2),  # Edge 2: Node 1 -> Node 2
        (0, 3),  # Edge 3: Input -> Node 3
        (1, 3),  # Edge 4: Node 1 -> Node 3
        (2, 3),  # Edge 5: Node 2 -> Node 3
    ]

    def __init__(
        self,
        operations: List[str] = None,
        include_edge_features: bool = True,
        include_global_features: bool = True,
    ):
        """
        Initialize the graph converter.

        Args:
            operations: List of operation names (defaults to NAS-Bench-201 ops)
            include_edge_features: Whether to include edge features
            include_global_features: Whether to include global graph features
        """
        self.operations = operations or NASBench201.OPERATIONS
        self.op_to_idx = {op: i for i, op in enumerate(self.operations)}
        self.include_edge_features = include_edge_features
        self.include_global_features = include_global_features

        # Feature dimensions
        self.num_ops = len(self.operations)
        self.node_feature_dim = self._compute_node_feature_dim()
        self.edge_feature_dim = self.num_ops if include_edge_features else 0

    def _compute_node_feature_dim(self) -> int:
        """Compute dimension of node features."""
        dim = 0
        dim += 4  # One-hot node position (input, inter1, inter2, output_agg)
        dim += self.num_ops  # Aggregated operation type from incoming edges
        dim += 4  # In-degree, out-degree, depth, reach
        return dim

    def convert(
        self,
        arch: Union[NASBench201Architecture, List[str]],
        target: Optional[float] = None,
    ) -> Data:
        """
        Convert architecture to PyTorch Geometric Data object.

        Args:
            arch: NASBench201Architecture or list of operation names
            target: Target value (accuracy) for training

        Returns:
            PyTorch Geometric Data object
        """
        if isinstance(arch, NASBench201Architecture):
            operations = arch.operations
        else:
            operations = arch

        if len(operations) != len(self.EDGE_CONNECTIONS):
            raise ArchitectureProcessingError(
                arch_hash=str(operations),
                message=f"Expected {len(self.EDGE_CONNECTIONS)} operations, got {len(operations)}",
            )

        # Build adjacency
        edge_index, edge_features = self._build_edges(operations)

        # Build node features
        node_features = self._build_node_features(operations)

        # Create Data object
        data = Data(
            x=node_features,
            edge_index=edge_index,
        )

        if self.include_edge_features and edge_features is not None:
            data.edge_attr = edge_features

        if target is not None:
            data.y = torch.tensor([target], dtype=torch.float32)

        # Add metadata
        if isinstance(arch, NASBench201Architecture):
            data.arch_str = arch.arch_str
            data.arch_index = arch.arch_index

        return data

    def _build_edges(
        self,
        operations: List[str],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Build edge index and features.

        Filters out 'none' operations as they represent no connection.
        """
        source_nodes = []
        target_nodes = []
        edge_features = []

        for i, (src, dst) in enumerate(self.EDGE_CONNECTIONS):
            op = operations[i]

            # Skip 'none' operations (no edge)
            if op == 'none':
                continue

            source_nodes.append(src)
            target_nodes.append(dst)

            if self.include_edge_features:
                # One-hot operation encoding
                op_idx = self.op_to_idx.get(op, 0)
                one_hot = torch.zeros(self.num_ops)
                one_hot[op_idx] = 1.0
                edge_features.append(one_hot)

        if not source_nodes:
            # Handle degenerate case (all 'none' operations)
            # Add a dummy self-loop on input node
            source_nodes = [0]
            target_nodes = [0]
            if self.include_edge_features:
                edge_features.append(torch.zeros(self.num_ops))

        edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)

        edge_attr = None
        if self.include_edge_features and edge_features:
            edge_attr = torch.stack(edge_features)

        return edge_index, edge_attr

    def _build_node_features(self, operations: List[str]) -> torch.Tensor:
        """
        Build node feature matrix.

        For each node:
        - Position encoding (one-hot)
        - Aggregated incoming operation types
        - Structural features (degrees, depth)
        """
        num_nodes = 4  # NAS-Bench-201 has 4 nodes
        features = []

        # Compute in-degree and incoming operations for each node
        in_degrees = [0] * num_nodes
        out_degrees = [0] * num_nodes
        incoming_ops = [[] for _ in range(num_nodes)]

        for i, (src, dst) in enumerate(self.EDGE_CONNECTIONS):
            op = operations[i]
            if op != 'none':
                in_degrees[dst] += 1
                out_degrees[src] += 1
                incoming_ops[dst].append(op)

        for node_idx in range(num_nodes):
            node_feat = []

            # 1. Position encoding (one-hot for 4 positions)
            pos_encoding = [0.0] * 4
            pos_encoding[node_idx] = 1.0
            node_feat.extend(pos_encoding)

            # 2. Aggregated incoming operation types
            op_counts = torch.zeros(self.num_ops)
            for op in incoming_ops[node_idx]:
                op_idx = self.op_to_idx.get(op, 0)
                op_counts[op_idx] += 1.0
            # Normalize
            if op_counts.sum() > 0:
                op_counts = op_counts / op_counts.sum()
            node_feat.extend(op_counts.tolist())

            # 3. Structural features
            # Normalized in-degree (max possible is 3 for node 3)
            node_feat.append(in_degrees[node_idx] / 3.0)
            # Normalized out-degree (max possible is 3 for node 0)
            node_feat.append(out_degrees[node_idx] / 3.0)
            # Depth (topological distance from input)
            node_feat.append(node_idx / 3.0)
            # Reachability (can reach output? simplified)
            node_feat.append(1.0 if out_degrees[node_idx] > 0 or node_idx == 3 else 0.0)

            features.append(node_feat)

        return torch.tensor(features, dtype=torch.float32)


# =============================================================================
# Dataset Class
# =============================================================================

class NASBench201Dataset(InMemoryDataset):
    """
    PyTorch Geometric Dataset for NAS-Bench-201.

    Supports:
    - Multiple target datasets (CIFAR-10, CIFAR-100, ImageNet-16-120)
    - Caching for fast loading
    - Train/val/test splits
    - Cross-dataset transfer learning
    """

    def __init__(
        self,
        root: str,
        benchmark_path: str,
        dataset: str = 'cifar10',
        split: str = 'train',
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        seed: int = 42,
        transform=None,
        pre_transform=None,
        force_reload: bool = False,
    ):
        """
        Initialize NAS-Bench-201 dataset.

        Args:
            root: Root directory for processed data cache
            benchmark_path: Path to NATS-Bench data
            dataset: Target dataset ('cifar10', 'cifar100', 'ImageNet16-120')
            split: Data split ('train', 'val', 'test', 'all')
            train_ratio: Fraction of data for training
            val_ratio: Fraction of data for validation
            seed: Random seed for splitting
            transform: Optional transform applied at access time
            pre_transform: Optional transform applied during processing
            force_reload: If True, reprocess even if cache exists
        """
        self.benchmark_path = benchmark_path
        self.target_dataset = dataset
        self.split = split
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.force_reload = force_reload

        # These will be set during processing (use _ prefix to avoid conflicts with InMemoryDataset)
        self._mean_accuracy = 0.0
        self._std_accuracy = 1.0
        self._num_node_features = 0
        self._split_indices = {}
        # Initialize _split_data before super().__init__ because parent class may call len()/get()
        self._split_data = None

        super().__init__(root, transform, pre_transform)

        # Load appropriate split (weights_only=False needed for PyTorch Geometric Data objects)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

        # Load metadata
        metadata_path = Path(self.processed_dir) / 'metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self._mean_accuracy = metadata['mean_accuracy']
                self._std_accuracy = metadata['std_accuracy']
                self._num_node_features = metadata['num_features']
                self._split_indices = metadata['split_indices']

        # Apply split - use _split_data to avoid conflict with PyG's internal _data_list cache
        if split != 'all':
            indices = self._split_indices.get(split, [])
            # Use explicit super() form since bare super() doesn't work in list comprehensions
            parent_get = InMemoryDataset.get
            self._split_data = [parent_get(self, i) for i in indices]
        else:
            self._split_data = None

    @property
    def raw_file_names(self) -> List[str]:
        """Raw files are the NATS-Bench data (handled externally)."""
        return []

    @property
    def processed_file_names(self) -> List[str]:
        """Processed file names."""
        return [f'nasbench201_{self.target_dataset}.pt']

    def download(self):
        """Download is not supported - user must provide data."""
        pass

    def process(self):
        """Process raw data into graphs."""
        logger.info(f"Processing NAS-Bench-201 ({self.target_dataset})...")

        # Initialize API (verbose=False to reduce log spam)
        api = NASBench201API(self.benchmark_path, verbose=False)
        converter = NASBench201GraphConverter()

        # Process all architectures
        data_list = []
        accuracies = []
        error_aggregator = ErrorAggregator("NASBench201 Processing")

        for arch in api.iterate_architectures(dataset=self.target_dataset):
            try:
                # Get accuracy
                accuracy = arch.accuracies.get(self.target_dataset, 0.0)
                accuracies.append(accuracy)

                # Convert to graph
                data = converter.convert(arch, target=accuracy)
                data_list.append(data)

            except Exception as e:
                error_aggregator.add(e, {'arch_index': arch.arch_index})

        error_aggregator.raise_if_errors(threshold=0.1)

        logger.info(f"Processed {len(data_list)} architectures")

        # Compute statistics
        accuracies = np.array(accuracies)
        mean_accuracy = float(np.mean(accuracies))
        std_accuracy = float(np.std(accuracies))

        logger.info(f"Accuracy stats: mean={mean_accuracy:.4f}, std={std_accuracy:.4f}")

        # Z-score normalize targets (with safety check for near-zero std)
        if std_accuracy > 1e-8:
            for data in data_list:
                data.y = (data.y - mean_accuracy) / std_accuracy
        else:
            logger.warning("Target std near zero in NAS-Bench-201, keeping unnormalized")
            for data in data_list:
                data.y = data.y - mean_accuracy

        # Create splits
        n_samples = len(data_list)
        indices = list(range(n_samples))

        rng = np.random.RandomState(self.seed)
        rng.shuffle(indices)

        n_train = int(n_samples * self.train_ratio)
        n_val = int(n_samples * self.val_ratio)

        split_indices = {
            'train': indices[:n_train],
            'val': indices[n_train:n_train + n_val],
            'test': indices[n_train + n_val:],
        }

        # Apply pre_transform
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        # Save
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

        # Save metadata
        metadata = {
            'mean_accuracy': mean_accuracy,
            'std_accuracy': std_accuracy,
            'num_features': data_list[0].x.shape[1] if data_list else 0,
            'num_samples': n_samples,
            'split_indices': split_indices,
            'target_dataset': self.target_dataset,
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'seed': self.seed,
        }
        metadata_path = Path(self.processed_dir) / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved processed data to {self.processed_paths[0]}")

    def len(self) -> int:
        """Return number of samples."""
        if self._split_data is not None:
            return len(self._split_data)
        return super().len()

    def get(self, idx: int) -> Data:
        """Get a single sample."""
        if self._split_data is not None:
            return self._split_data[idx]
        return super().get(idx)

    def get_metadata(self) -> Dict[str, Any]:
        """Return dataset metadata."""
        return {
            'mean_accuracy': self._mean_accuracy,
            'std_accuracy': self._std_accuracy,
            'num_features': self._num_node_features,
            'num_samples': len(self),
            'target_dataset': self.target_dataset,
            'split': self.split,
        }


# =============================================================================
# Data Loader Creation
# =============================================================================

def create_nasbench201_loaders(
    benchmark_path: str,
    cache_dir: str = 'data/processed/nasbench201',
    dataset: str = 'cifar10',
    batch_size: int = 64,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """
    Create train/val/test data loaders for NAS-Bench-201.

    Args:
        benchmark_path: Path to NATS-Bench data
        cache_dir: Directory for processed data cache
        dataset: Target dataset ('cifar10', 'cifar100', 'ImageNet16-120')
        batch_size: Batch size for data loaders
        train_ratio: Fraction of data for training
        val_ratio: Fraction of data for validation
        seed: Random seed for splitting
        num_workers: Number of data loading workers

    Returns:
        Tuple of (train_loader, val_loader, test_loader, metadata)
    """
    from torch_geometric.loader import DataLoader

    # Create datasets for each split
    train_dataset = NASBench201Dataset(
        root=cache_dir,
        benchmark_path=benchmark_path,
        dataset=dataset,
        split='train',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    val_dataset = NASBench201Dataset(
        root=cache_dir,
        benchmark_path=benchmark_path,
        dataset=dataset,
        split='val',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    test_dataset = NASBench201Dataset(
        root=cache_dir,
        benchmark_path=benchmark_path,
        dataset=dataset,
        split='test',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    # Collect metadata
    metadata = train_dataset.get_metadata()
    metadata.update({
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset),
        'batch_size': batch_size,
    })

    logger.info(
        f"Created NAS-Bench-201 loaders: "
        f"train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}"
    )

    return train_loader, val_loader, test_loader, metadata


# =============================================================================
# Cross-Benchmark Transfer Utilities
# =============================================================================

def adapt_nasbench101_model_to_201(
    model: torch.nn.Module,
    input_dim_101: int = 11,
    input_dim_201: int = 13,
) -> torch.nn.Module:
    """
    Adapt a model trained on NAS-Bench-101 to NAS-Bench-201.

    The main difference is the input feature dimension:
    - NAS-Bench-101: 11 features (5 operations + 6 structural)
    - NAS-Bench-201: 13 features (4 position + 5 ops + 4 structural)

    This function adds an input projection layer if needed.

    Args:
        model: Model trained on NAS-Bench-101
        input_dim_101: Input dimension for NAS-Bench-101
        input_dim_201: Input dimension for NAS-Bench-201

    Returns:
        Modified model compatible with NAS-Bench-201
    """
    # Get the first layer that expects input_dim_101
    # This depends on the model architecture

    logger.warning(
        "Cross-benchmark adaptation is experimental. "
        "For best results, fine-tune on NAS-Bench-201 data."
    )

    # Create a wrapper that projects input features
    class InputProjectionWrapper(torch.nn.Module):
        def __init__(self, base_model, in_dim, out_dim):
            super().__init__()
            self.projection = torch.nn.Linear(in_dim, out_dim)
            self.base_model = base_model

        def forward(self, data):
            # Project node features
            data.x = self.projection(data.x)
            return self.base_model(data)

    wrapped_model = InputProjectionWrapper(model, input_dim_201, input_dim_101)
    return wrapped_model
