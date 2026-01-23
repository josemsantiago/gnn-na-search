"""
NAS-Bench-101 Dataset loader with graph conversion.

This module provides a PyTorch-compatible dataset for loading NAS-Bench-101
architectures and converting them to graph representations.

Author: Jose Santiago Echevarria
"""

# Set protobuf implementation BEFORE any imports that might load protobuf
import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import logging
from tqdm import tqdm

from gnn_nas.constants import NASBench101, NumericalConstants
from gnn_nas.exceptions import (
    DataNotFoundError,
    DataLoadingError,
    DataValidationError,
    ArchitectureProcessingError,
    CacheError,
    ErrorAggregator,
)


def _patch_tensorflow_for_nasbench() -> bool:
    """
    Patch TensorFlow 2.x for nasbench compatibility.

    TensorFlow 2.x removed several tf.train classes that nasbench expects.
    This function patches them with dummy implementations to allow nasbench
    to import without errors.

    Returns:
        bool: True if patching succeeded or was unnecessary, False otherwise

    Note:
        This is a workaround for TensorFlow 1.x -> 2.x API changes.
        It should be called before importing nasbench.
    """
    try:
        import tensorflow as tf

        class DummyClass:
            """Placeholder class for missing TensorFlow 1.x classes."""
            pass

        class DummyException(Exception):
            """Placeholder exception for missing TensorFlow 1.x exceptions."""
            pass

        patches_applied = []

        # Patch missing tf.train classes needed by nasbench
        if not hasattr(tf.train, 'SessionRunHook'):
            tf.train.SessionRunHook = DummyClass
            patches_applied.append('SessionRunHook')

        if not hasattr(tf.train, 'CheckpointSaverListener'):
            tf.train.CheckpointSaverListener = DummyClass
            patches_applied.append('CheckpointSaverListener')

        if not hasattr(tf.train, 'NanLossDuringTrainingError'):
            tf.train.NanLossDuringTrainingError = DummyException
            patches_applied.append('NanLossDuringTrainingError')

        if not hasattr(tf.train, 'SessionRunArgs'):
            tf.train.SessionRunArgs = DummyClass
            patches_applied.append('SessionRunArgs')

        # Patch tf.python_io for TF2 (moved to tf.io)
        if not hasattr(tf, 'python_io'):
            class PythonIO:
                """Compatibility shim for tf.python_io removed in TF2."""

                @staticmethod
                def tf_record_iterator(path: str):
                    """Iterate over records in a TFRecord file."""
                    dataset = tf.data.TFRecordDataset(path)
                    for record in dataset:
                        yield record.numpy()

            tf.python_io = PythonIO()
            patches_applied.append('python_io')

        if patches_applied:
            logging.debug(f"Applied TensorFlow compatibility patches: {patches_applied}")

        return True

    except ImportError:
        # TensorFlow not installed - this is fine, patching not needed
        logging.debug("TensorFlow not installed, skipping patches")
        return True
    except AttributeError as e:
        logging.warning(f"TensorFlow patching partially failed: {e}")
        return False


# Apply TF patches before importing nasbench
_tf_patched = _patch_tensorflow_for_nasbench()

# Import nasbench API with proper error handling
api = None
_nasbench_import_error: Optional[str] = None

try:
    from nasbench import api as nasbench_api
    api = nasbench_api
except ImportError as e:
    _nasbench_import_error = f"nasbench package not installed: {e}"
    logging.info(_nasbench_import_error)
except AttributeError as e:
    _nasbench_import_error = f"nasbench import failed (TensorFlow compatibility issue): {e}"
    logging.warning(_nasbench_import_error)

from gnn_nas.data.graph_converter import architecture_to_graph


logger = logging.getLogger(__name__)


class NASBench101Dataset(Dataset):
    """
    Dataset for NAS-Bench-101 architectures as graphs.

    NAS-Bench-101 contains 423,624 unique neural network architectures,
    each trained and evaluated on CIFAR-10. This dataset converts each
    architecture into a graph representation suitable for GNN processing.

    Attributes:
        data: List of PyTorch Geometric Data objects
        statistics: Dictionary of target value statistics (mean, std, min, max, median)
        split: Current data split ('train', 'val', or 'test')
        error_summary: Summary of any errors encountered during loading

    Example:
        >>> dataset = NASBench101Dataset(
        ...     data_path='data/raw/nasbench_only108.tfrecord',
        ...     split='train',
        ... )
        >>> print(f"Loaded {len(dataset)} architectures")
        >>> graph = dataset[0]
        >>> print(f"Graph has {graph.num_nodes} nodes")
    """

    # Valid values for validation
    VALID_SPLITS = ('train', 'val', 'test')
    VALID_METRICS = ('validation_accuracy', 'test_accuracy', 'training_time')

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
        normalization_stats: Optional[Dict[str, float]] = None,
        error_threshold: float = 0.01,  # Max acceptable error rate during loading
    ):
        """
        Initialize NAS-Bench-101 dataset.

        Args:
            data_path: Path to nasbench_only108.tfrecord file
            split: Data split - one of 'train', 'val', or 'test'
            target_metric: Metric to predict - one of 'validation_accuracy',
                          'test_accuracy', or 'training_time'
            cache_dir: Directory to cache processed graphs (speeds up subsequent loads)
            train_ratio: Fraction of data for training (default: 0.8)
            val_ratio: Fraction of data for validation (default: 0.1)
            test_ratio: Fraction of data for testing (default: 0.1)
            seed: Random seed for reproducible splitting
            normalize_target: Whether to apply z-score normalization to targets
            max_samples: Maximum samples to load (useful for debugging/testing)
            normalization_stats: Pre-computed normalization statistics to use
                               (required for val/test to match training distribution)
            error_threshold: Maximum acceptable fraction of failed architecture loads

        Raises:
            DataValidationError: If parameters are invalid
            DataNotFoundError: If data file doesn't exist
            DataLoadingError: If too many architectures fail to load
        """
        super().__init__()

        # Validate inputs before proceeding
        self._validate_inputs(
            split, target_metric, train_ratio, val_ratio, test_ratio, max_samples
        )

        self.data_path = data_path
        self.split = split
        self.target_metric = target_metric
        self.cache_dir = cache_dir
        self.normalize_target = normalize_target
        self.max_samples = max_samples
        self.normalization_stats = normalization_stats
        self.error_threshold = error_threshold

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

        # Setup cache - include all relevant parameters in cache key
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            norm_type = "zscore" if normalize_target else "raw"
            self.cache_file = os.path.join(
                cache_dir,
                f"nasbench101_{split}_{target_metric}_{norm_type}_seed{seed}.pkl"
            )
        else:
            self.cache_file = None

        # Initialize data storage
        self.data: List[Data] = []
        self.statistics: Dict[str, float] = {}
        self.error_summary: Optional[Dict[str, Any]] = None

        # Load data
        self._load_data()

    def _validate_inputs(
        self,
        split: str,
        target_metric: str,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        max_samples: Optional[int],
    ) -> None:
        """
        Validate all input parameters.

        Raises:
            DataValidationError: If any parameter is invalid
        """
        # Validate split
        if split not in self.VALID_SPLITS:
            raise DataValidationError(
                message=f"Invalid split: '{split}'",
                expected=self.VALID_SPLITS,
                actual=split,
                field='split',
            )

        # Validate target metric
        if target_metric not in self.VALID_METRICS:
            raise DataValidationError(
                message=f"Invalid target metric: '{target_metric}'",
                expected=self.VALID_METRICS,
                actual=target_metric,
                field='target_metric',
            )

        # Validate split ratios
        ratio_sum = train_ratio + val_ratio + test_ratio
        if abs(ratio_sum - 1.0) > NumericalConstants.FLOAT_TOLERANCE:
            raise DataValidationError(
                message=f"Split ratios must sum to 1.0, got {ratio_sum:.6f}",
                expected=1.0,
                actual=ratio_sum,
                field='split_ratios',
            )

        for name, ratio in [('train', train_ratio), ('val', val_ratio), ('test', test_ratio)]:
            if not 0.0 <= ratio <= 1.0:
                raise DataValidationError(
                    message=f"{name}_ratio must be between 0 and 1",
                    expected="0.0 <= ratio <= 1.0",
                    actual=ratio,
                    field=f'{name}_ratio',
                )

        # Validate max_samples
        if max_samples is not None and max_samples <= 0:
            raise DataValidationError(
                message="max_samples must be positive",
                expected="> 0",
                actual=max_samples,
                field='max_samples',
            )

    def _load_data(self) -> None:
        """
        Load and process NAS-Bench-101 data.

        This method tries to load from cache first, then falls back to
        processing the raw tfrecord file. It tracks errors during loading
        and can fail if too many architectures fail to process.

        Raises:
            DataNotFoundError: If data file doesn't exist
            DataLoadingError: If nasbench is not available or too many errors
            CacheError: If cache loading fails
        """
        # Try to load from cache first
        if self.cache_file and os.path.exists(self.cache_file):
            try:
                logger.info(f"Loading cached data from {self.cache_file}")
                with open(self.cache_file, 'rb') as f:
                    cache_data = pickle.load(f)
                    self.data = cache_data['data']
                    self.statistics = cache_data['statistics']
                    self.error_summary = cache_data.get('error_summary')
                logger.info(f"Loaded {len(self.data)} graphs from cache")
                return
            except (pickle.PickleError, KeyError, EOFError) as e:
                logger.warning(f"Cache loading failed, will reprocess: {e}")
                # Continue to load from scratch

        # Load from NAS-Bench-101
        logger.info(f"Loading NAS-Bench-101 from {self.data_path}")

        # Check nasbench availability
        if api is None:
            raise DataLoadingError(
                message="nasbench is not available",
                file_path=self.data_path,
                cause=ImportError(_nasbench_import_error or "Unknown import error"),
            )

        # Check data file exists
        if not os.path.exists(self.data_path):
            raise DataNotFoundError(
                path=self.data_path,
                data_type="NAS-Bench-101 tfrecord",
                download_url=NASBench101.DATA_URL,
            )

        # Load NAS-Bench-101 API
        try:
            nasbench = api.NASBench(self.data_path)
        except Exception as e:
            raise DataLoadingError(
                message="Failed to initialize NAS-Bench-101 API",
                file_path=self.data_path,
                cause=e,
            )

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

        # Process architectures with error tracking
        all_targets: List[float] = []
        all_graphs: List[Data] = []
        error_aggregator = ErrorAggregator(f"NASBench101 {self.split} loading")

        logger.info(f"Processing {len(split_indices)} architectures for {self.split} split")

        for idx in tqdm(split_indices, desc=f"Loading {self.split} data"):
            arch_hash = all_hashes[idx]
            error_aggregator.increment_processed()

            try:
                # Get architecture specification
                fixed_metrics, computed_metrics = nasbench.get_metrics_from_hash(arch_hash)

                # Get matrix and operations
                matrix = fixed_metrics['module_adjacency']
                operations = fixed_metrics['module_operations']

                # Get target metric (average over multiple runs)
                target = self._extract_target(computed_metrics)

                if target is None:
                    error_aggregator.add(
                        ValueError("Target extraction returned None"),
                        context={'arch_hash': arch_hash, 'metric': self.target_metric}
                    )
                    continue

                all_targets.append(target)

                # Convert to graph (target will be added after normalization)
                graph = architecture_to_graph(matrix, operations, target=None)
                graph.arch_hash = arch_hash  # Store hash for reference

                all_graphs.append(graph)

            except KeyError as e:
                error_aggregator.add(e, context={'arch_hash': arch_hash, 'type': 'missing_key'})
            except IndexError as e:
                error_aggregator.add(e, context={'arch_hash': arch_hash, 'type': 'index_error'})
            except ValueError as e:
                error_aggregator.add(e, context={'arch_hash': arch_hash, 'type': 'value_error'})
            except Exception as e:
                error_aggregator.add(e, context={'arch_hash': arch_hash, 'type': 'unknown'})

        # Log and check error summary
        error_aggregator.log_summary()
        self.error_summary = error_aggregator.get_summary()

        if error_aggregator.error_rate > self.error_threshold:
            raise DataLoadingError(
                message=f"Too many architectures failed to load: "
                        f"{error_aggregator.error_count}/{error_aggregator.total_processed} "
                        f"({error_aggregator.error_rate:.2%} > {self.error_threshold:.2%} threshold)",
                file_path=self.data_path,
            )

        if len(all_graphs) == 0:
            raise DataLoadingError(
                message="No architectures were successfully loaded",
                file_path=self.data_path,
            )

        # Compute or use provided statistics
        all_targets_arr = np.array(all_targets)

        if self.normalization_stats is not None:
            # Use provided statistics (e.g., from training set)
            self.statistics = self.normalization_stats
            logger.info(f"Using provided normalization statistics: mean={self.statistics['mean']:.6f}, std={self.statistics['std']:.6f}")
        else:
            # Compute statistics from this split
            self.statistics = {
                'mean': float(np.mean(all_targets_arr)),
                'std': float(np.std(all_targets_arr)),
                'min': float(np.min(all_targets_arr)),
                'max': float(np.max(all_targets_arr)),
                'median': float(np.median(all_targets_arr)),
            }
            logger.info(f"Computed target statistics: mean={self.statistics['mean']:.6f}, std={self.statistics['std']:.6f}")

        # Normalize targets and add to graphs
        if self.normalize_target:
            # Use z-score normalization for better gradient flow
            # This is critical for NAS-Bench-101 where targets are highly concentrated
            mean_val = self.statistics['mean']
            std_val = self.statistics['std']
            if std_val > NumericalConstants.EPS:
                targets_norm = (all_targets_arr - mean_val) / std_val
            else:
                logger.warning("Target standard deviation near zero, using unnormalized values")
                targets_norm = np.zeros_like(all_targets_arr)
        else:
            targets_norm = all_targets_arr

        for graph, target in zip(all_graphs, targets_norm):
            graph.y = torch.tensor([target], dtype=torch.float32)

        self.data = all_graphs

        # Cache processed data
        if self.cache_file:
            try:
                logger.info(f"Caching processed data to {self.cache_file}")
                with open(self.cache_file, 'wb') as f:
                    pickle.dump({
                        'data': self.data,
                        'statistics': self.statistics,
                        'error_summary': self.error_summary,
                    }, f)
            except (pickle.PickleError, IOError) as e:
                logger.warning(f"Failed to cache data: {e}")

        logger.info(f"Loaded {len(self.data)} graphs for {self.split} split "
                   f"(errors: {error_aggregator.error_count})")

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

    def _extract_target(self, computed_metrics: Dict[int, List[Dict[str, float]]]) -> Optional[float]:
        """
        Extract target metric from computed metrics.

        NAS-Bench-101 evaluates each architecture multiple times (3 runs) at different
        training epochs (4, 12, 36, 108). We use the final epoch (108) and average
        over all runs for stable performance estimates.

        Args:
            computed_metrics: Dictionary mapping epoch -> list of run results.
                             Each run result contains 'final_validation_accuracy',
                             'final_test_accuracy', 'final_training_time', etc.

        Returns:
            Average metric value across all runs at final epoch, or None if unavailable.

        Note:
            Using FINAL_EPOCH from constants ensures consistency if benchmark changes.
        """
        try:
            # Get metrics at final epoch using constant
            final_epoch = NASBench101.FINAL_EPOCH

            # computed_metrics[108] is a list of run dicts
            runs = computed_metrics.get(final_epoch, [])
            if not runs:
                logger.debug(f"No runs found for epoch {final_epoch}")
                return None

            # Map target metric name to the key in run dict
            metric_key_map = {
                'validation_accuracy': 'final_validation_accuracy',
                'test_accuracy': 'final_test_accuracy',
                'training_time': 'final_training_time',
            }

            metric_key = metric_key_map.get(self.target_metric)
            if metric_key is None:
                # This shouldn't happen due to validation, but handle gracefully
                logger.error(f"Unknown target metric: {self.target_metric}")
                return None

            # Extract metric values from all runs
            values = []
            for run in runs:
                if metric_key in run:
                    values.append(run[metric_key])
                else:
                    logger.debug(f"Missing key '{metric_key}' in run data")

            if not values:
                return None

            # Return average across runs
            return float(np.mean(values))

        except (KeyError, TypeError) as e:
            logger.debug(f"Failed to extract target metric: {e}")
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
            normalized_value: Z-score normalized target value

        Returns:
            Original scale target value
        """
        if not self.normalize_target:
            return normalized_value

        # Reverse z-score normalization
        return normalized_value * self.statistics['std'] + self.statistics['mean']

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
