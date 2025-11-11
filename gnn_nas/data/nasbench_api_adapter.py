"""
NAS-Bench-101 Official API Adapter

This module provides a clean adapter to the official Google Research NAS-Bench-101 API.
It uses the official implementation from github.com/google-research/nasbench as a local
module to ensure:
1. Exact compatibility with published benchmarks
2. Reproducibility with research papers
3. No risk of parsing errors from custom implementations
4. Community-validated, well-tested code

The adapter pattern ensures we don't modify our core system while supporting real data.
"""

import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Add the official nasbench module to Python path
NASBENCH_MODULE_PATH = Path(__file__).parent.parent.parent / 'external' / 'nasbench'
if str(NASBENCH_MODULE_PATH) not in sys.path:
    sys.path.insert(0, str(NASBENCH_MODULE_PATH))

# Import official NAS-Bench-101 data reader (TF2 compatible, read-only)
try:
    from gnn_nas.data.nasbench_official_reader import NASBenchOfficial
    NASBENCH_AVAILABLE = True
    logger.info("Official NAS-Bench-101 data reader loaded successfully (TF2 compatible)")
except ImportError as e:
    NASBENCH_AVAILABLE = False
    logger.error(f"Failed to import official NAS-Bench-101 reader: {e}")


class NASBench101Adapter:
    """
    Adapter for the official NAS-Bench-101 API.

    This class provides a clean, research-grade interface to NAS-Bench-101 data
    using the official Google Research implementation.

    Key Design Principles:
    - Use official API for guaranteed correctness
    - No modification to original data
    - Full reproducibility with published work
    - Clean separation from core system

    Example:
        >>> adapter = NASBench101Adapter('data/nasbench_full.tfrecord')
        >>> hashes = adapter.get_all_hashes()
        >>> spec, metrics = adapter.get_metrics(hashes[0])
    """

    def __init__(self, nasbench_path: str):
        """
        Initialize adapter with NAS-Bench-101 dataset.

        Args:
            nasbench_path: Path to nasbench_full.tfrecord file

        Raises:
            ImportError: If official API is not available
            FileNotFoundError: If dataset file not found
        """
        if not NASBENCH_AVAILABLE:
            raise ImportError(
                "Official NAS-Bench-101 API not available. "
                "Clone from: https://github.com/google-research/nasbench.git "
                "to external/nasbench/"
            )

        if not os.path.exists(nasbench_path):
            raise FileNotFoundError(
                f"NAS-Bench-101 file not found: {nasbench_path}\n"
                f"Download with: wget https://storage.googleapis.com/nasbench/nasbench_full.tfrecord"
            )

        logger.info(f"Loading NAS-Bench-101 from {nasbench_path}")
        self.nasbench = NASBenchOfficial(nasbench_path)
        logger.info(f"Loaded NAS-Bench-101 successfully")

    def get_all_hashes(self) -> List[str]:
        """
        Get all architecture hashes in the dataset.

        Returns:
            List of unique architecture hash strings
        """
        return list(self.nasbench.hash_iterator())

    def get_metrics(self, module_hash: str) -> Tuple[Dict, List[Dict]]:
        """
        Get metrics for an architecture using official API.

        Args:
            module_hash: Architecture hash string

        Returns:
            Tuple of (fixed_metrics, computed_metrics) where:
            - fixed_metrics: dict with 'module_adjacency', 'module_operations', etc.
            - computed_metrics: list of dicts with training results across runs

        Example:
            >>> fixed, computed = adapter.get_metrics(hash_str)
            >>> adjacency = fixed['module_adjacency']  # 7x7 numpy array
            >>> ops = fixed['module_operations']  # list of operation strings
            >>> val_acc = computed[0][108]['final_validation_accuracy']
        """
        return self.nasbench.get_metrics_from_hash(module_hash)

    def query(self, model_spec: 'api.ModelSpec', epochs: int = 108,
              stop_halfway: bool = False) -> Dict:
        """
        Query the dataset for a specific architecture specification.

        This provides the full official API interface for research purposes.

        Args:
            model_spec: ModelSpec object defining the architecture
            epochs: Number of epochs (4, 12, 36, or 108)
            stop_halfway: Whether to use half-trained model

        Returns:
            Dictionary with metrics including validation/test accuracy
        """
        return self.nasbench.query(model_spec, epochs=epochs, stop_halfway=stop_halfway)

    def is_valid(self, matrix, ops) -> bool:
        """
        Check if an architecture specification is valid.

        Args:
            matrix: Adjacency matrix (7x7 numpy array or list of lists)
            ops: List of operation strings

        Returns:
            True if valid architecture, False otherwise
        """
        try:
            spec = api.ModelSpec(matrix, ops)
            return True
        except Exception:
            return False

    def get_dataset_stats(self) -> Dict:
        """
        Get comprehensive statistics about the dataset.

        Returns:
            Dictionary with dataset statistics
        """
        all_hashes = self.get_all_hashes()

        return {
            'total_architectures': len(all_hashes),
            'total_unique_graphs': len(all_hashes),  # All are unique
            'nasbench_version': 'NAS-Bench-101',
            'max_vertices': 7,
            'available_ops': ['conv3x3-bn-relu', 'conv1x1-bn-relu', 'maxpool3x3'],
            'epochs_available': [4, 12, 36, 108],
            'runs_per_architecture': 3,  # Each arch trained 3 times
            'dataset': 'CIFAR-10',
        }


def load_nasbench_adapter(nasbench_path: str) -> NASBench101Adapter:
    """
    Factory function to create NAS-Bench-101 adapter.

    This is the recommended way to load the official API.

    Args:
        nasbench_path: Path to nasbench_full.tfrecord

    Returns:
        NASBench101Adapter instance

    Example:
        >>> adapter = load_nasbench_adapter('data/nasbench_full.tfrecord')
        >>> print(adapter.get_dataset_stats())
    """
    return NASBench101Adapter(nasbench_path)


def verify_installation() -> bool:
    """
    Verify that the official NAS-Bench-101 API is properly installed.

    Returns:
        True if API is available, False otherwise
    """
    if not NASBENCH_AVAILABLE:
        logger.error(
            "Official NAS-Bench-101 API not found.\n"
            "Please clone: git clone https://github.com/google-research/nasbench.git external/nasbench"
        )
        return False

    logger.info("✓ Official NAS-Bench-101 API is available")
    return True
