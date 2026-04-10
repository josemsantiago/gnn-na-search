"""
TransNAS-Bench-101 Integration for FORGE.

TransNAS-Bench-101 is a tabular benchmark evaluating architectures across
7 diverse tasks, designed to study cross-task transferability:
- 4,096 architectures (micro search space)
- 7 tasks: scene/object classification, autoencoder, surface normal,
  jigsaw, room layout, semantic segmentation
- Ops on nodes: none, skip_connect, nor_conv_1x1, nor_conv_3x3, avg_pool_3x3
- Fully connected 4-node DAG
- Actual training results (not surrogate)

Reference: Duan et al., "TransNAS-Bench-101: Improving Transferability
and Generalizability of Cross-Task Neural Architecture Search" (CVPR 2021).

Author: Anonymous
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

# TransNAS operation vocabulary (micro search space)
TRANS_OPS = ['none', 'skip_connect', 'nor_conv_1x1', 'nor_conv_3x3', 'avg_pool_3x3']
TRANS_OP_TO_IDX = {op: i for i, op in enumerate(TRANS_OPS)}
TRANS_NUM_OPS = len(TRANS_OPS)  # 5

# Available tasks
TRANS_TASKS = [
    'class_scene', 'class_object', 'autoencoder',
    'normal', 'jigsaw', 'room_layout', 'segmentsemantic',
]

# Try to import TransNAS-Bench API
# TransNAS is not pip-installable; cloned to vendor/TransNASBench/
import sys
from pathlib import Path
_vendor_path = str(Path(__file__).resolve().parent.parent.parent / "vendor" / "TransNASBench")
if _vendor_path not in sys.path:
    sys.path.insert(0, _vendor_path)
try:
    from api import TransNASBenchAPI
    TRANSNAS_AVAILABLE = True
except ImportError:
    TRANSNAS_AVAILABLE = False
    TransNASBenchAPI = None
    logger.info(
        "TransNAS-Bench API not found. Install with:\n"
        "  git clone --depth 1 https://github.com/yawen-d/TransNASBench.git vendor/TransNASBench"
    )


def parse_arch_string(arch_str: str) -> List[int]:
    """
    Parse TransNAS architecture string to operation indices.

    TransNAS micro architectures are encoded as strings like '64-41414-4111114'.
    The digits encode the operation type at each node position.

    Args:
        arch_str: Architecture string from TransNAS-Bench.

    Returns:
        List of operation indices for each node.
    """
    # Remove the prefix (e.g., '64-') and dashes
    parts = arch_str.split('-')
    ops = []
    for part in parts:
        for char in part:
            if char.isdigit():
                ops.append(int(char))
    return ops


def arch_to_pyg(arch_str: str, accuracy: float) -> Data:
    """
    Convert a TransNAS architecture to a PyG Data object.

    TransNAS micro space: 4 nodes, fully connected DAG, ops on nodes.
    This is similar to NAS-Bench-101 but with fixed topology.

    Args:
        arch_str: Architecture string.
        accuracy: Performance metric.

    Returns:
        PyG Data object.
    """
    op_indices = parse_arch_string(arch_str)

    n_nodes = len(op_indices)

    # One-hot node features
    x = torch.zeros(n_nodes, TRANS_NUM_OPS)
    for i, op_idx in enumerate(op_indices):
        if 0 <= op_idx < TRANS_NUM_OPS:
            x[i, op_idx] = 1.0
        else:
            x[i, 0] = 1.0  # fallback to 'none'

    # Fully connected DAG (lower-triangular connections)
    edges_src = []
    edges_dst = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            edges_src.append(i)
            edges_dst.append(j)

    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    y = torch.tensor([accuracy], dtype=torch.float)

    return Data(x=x, edge_index=edge_index, y=y)


def load_transnas_graphs(
    data_path: str,
    task: str = 'class_scene',
    search_space: str = 'micro',
    logger: Optional[logging.Logger] = None,
) -> List[Data]:
    """
    Load all architectures from TransNAS-Bench for a specific task.

    Args:
        data_path: Path to TransNAS-Bench data file (.pth).
        task: One of the 7 available tasks.
        search_space: 'micro' or 'macro'.
        logger: Logger instance.

    Returns:
        List of PyG Data objects.
    """
    log = logger or logging.getLogger(__name__)

    if not TRANSNAS_AVAILABLE:
        raise ImportError(
            "TransNAS-Bench API not found. Install with:\n"
            "  git clone --depth 1 https://github.com/yawen-d/TransNASBench.git vendor/TransNASBench"
        )

    if task not in TRANS_TASKS:
        raise ValueError(f"Unknown task: {task}. Available: {TRANS_TASKS}")

    log.info(f"Loading TransNAS-Bench from {data_path}...")
    api = TransNASBenchAPI(data_path)

    log.info(f"Converting {search_space} architectures for task '{task}'...")
    graphs = []

    arch_list = api.all_arch_dict.get(search_space, [])
    log.info(f"  Found {len(arch_list)} {search_space} architectures")

    # Different tasks use different metrics
    TASK_METRICS = {
        'class_scene': 'valid_top1',
        'class_object': 'valid_top1',
        'room_layout': 'valid_neg_loss',
        'jigsaw': 'valid_top1',
        'segmentsemantic': 'valid_mIoU',
        'normal': 'valid_ssim',
        'autoencoder': 'valid_ssim',
    }
    metric_name = TASK_METRICS.get(task, 'valid_top1')

    for arch_str in arch_list:
        try:
            accuracy = api.get_single_metric(arch_str, task, metric_name, mode='best')

            # Normalize accuracy to [0, 1] if percentage
            if accuracy > 1.0:
                accuracy = accuracy / 100.0

            graph = arch_to_pyg(arch_str, accuracy)
            graphs.append(graph)
        except Exception as e:
            log.warning(f"Failed to process {arch_str}: {e}")
            continue

    log.info(f"Loaded {len(graphs)} TransNAS graphs for task '{task}'")
    return graphs
