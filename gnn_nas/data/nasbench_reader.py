"""
Direct NAS-Bench-101 TFRecord Reader

This module reads NAS-Bench-101 data directly from tfrecord format
without requiring the nasbench package.
"""

import json
import logging
from typing import Dict, List, Tuple, Optional
import tensorflow as tf
import numpy as np

logger = logging.getLogger(__name__)


class NASBench101Reader:
    """
    Direct reader for NAS-Bench-101 tfrecord files.

    This avoids the dependency on the nasbench package which has
    installation issues with modern setuptools.
    """

    def __init__(self, tfrecord_path: str):
        """
        Initialize reader.

        Args:
            tfrecord_path: Path to nasbench_full.tfrecord
        """
        self.tfrecord_path = tfrecord_path
        self._architectures = {}
        self._hashes = []

        logger.info(f"Loading NAS-Bench-101 from {tfrecord_path}")
        self._load_data()
        logger.info(f"Loaded {len(self._hashes)} unique architectures")

    def _load_data(self):
        """Load all architectures from tfrecord"""
        # Define the feature description for parsing
        feature_description = {
            'module_adjacency': tf.io.FixedLenFeature([49], tf.int64),  # 7x7 adjacency matrix flattened
            'module_operations': tf.io.VarLenFeature(tf.string),
            'trainable_parameters': tf.io.FixedLenFeature([], tf.int64),
            'training_time': tf.io.FixedLenFeature([], tf.float32),
            'train_accuracy': tf.io.FixedLenFeature([], tf.float32),
            'validation_accuracy': tf.io.FixedLenFeature([], tf.float32),
            'test_accuracy': tf.io.FixedLenFeature([], tf.float32),
        }

        dataset = tf.data.TFRecordDataset(self.tfrecord_path)

        for i, raw_record in enumerate(dataset):
            try:
                # Parse the record
                example = tf.io.parse_single_example(raw_record, feature_description)

                # Extract adjacency matrix (7x7)
                adjacency_flat = example['module_adjacency'].numpy()
                adjacency = adjacency_flat.reshape(7, 7)

                # Extract operations
                ops_sparse = example['module_operations']
                ops = [op.decode('utf-8') for op in ops_sparse.values.numpy()]

                # Extract metrics
                trainable_parameters = int(example['trainable_parameters'].numpy())
                training_time = float(example['training_time'].numpy())
                train_acc = float(example['train_accuracy'].numpy())
                val_acc = float(example['validation_accuracy'].numpy())
                test_acc = float(example['test_accuracy'].numpy())

                # Create a simple hash from adjacency and operations
                # This won't match the official NAS-Bench-101 hashes, but it's unique
                hash_str = f"{adjacency.tobytes().hex()}_{','.join(ops)}"

                self._architectures[hash_str] = {
                    'adjacency': adjacency,
                    'operations': ops,
                    'trainable_parameters': trainable_parameters,
                    'training_time': training_time,
                    'train_accuracy': train_acc,
                    'validation_accuracy': val_acc,
                    'test_accuracy': test_acc
                }
                self._hashes.append(hash_str)

                if (i + 1) % 50000 == 0:
                    logger.info(f"Loaded {i + 1} architectures...")

            except Exception as e:
                logger.warning(f"Error parsing record {i}: {e}")
                continue

    def get_all_hashes(self) -> List[str]:
        """Get all architecture hashes"""
        return self._hashes.copy()

    def get_architecture(self, hash_str: str) -> Optional[Dict]:
        """Get architecture by hash"""
        return self._architectures.get(hash_str)

    def get_metrics(self, hash_str: str) -> Optional[Dict]:
        """
        Get metrics for an architecture.

        Returns format compatible with original nasbench API.
        """
        arch = self._architectures.get(hash_str)
        if arch is None:
            return None

        # Format similar to original nasbench API
        fixed_metrics = {
            'module_adjacency': arch['adjacency'],
            'module_operations': arch['operations'],
            'trainable_parameters': arch['trainable_parameters'],
        }

        computed_metrics = [{
            108: {  # 108 epochs
                'final_train_accuracy': arch['train_accuracy'],
                'final_validation_accuracy': arch['validation_accuracy'],
                'final_test_accuracy': arch['test_accuracy'],
                'final_training_time': arch['training_time']
            }
        }]

        return fixed_metrics, computed_metrics


def load_nasbench_data(tfrecord_path: str) -> NASBench101Reader:
    """
    Load NAS-Bench-101 data from tfrecord file.

    Args:
        tfrecord_path: Path to nasbench_full.tfrecord

    Returns:
        NASBench101Reader instance
    """
    return NASBench101Reader(tfrecord_path)
