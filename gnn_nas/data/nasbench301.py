"""
NAS-Bench-301 Integration for FORGE.

NAS-Bench-301 is a surrogate benchmark for the DARTS search space:
- ~10^18 possible architectures (continuous space, not tabular)
- Surrogate-based: queries return predicted performance, not actual
- DARTS cells: 4 intermediate nodes, 2 input nodes, 8 operation types
- Two cell types: normal and reduction
- Each node selects 2 incoming edges (operation + source node)

Architecture representation: DARTS Genotype -> DAG -> PyG Data

The key challenge: DARTS has operations on EDGES, not nodes. We convert
to an op-on-node representation compatible with FORGE by creating a node
for each selected operation and connecting via the DARTS dataflow edges.

Reference: Zela et al., "NAS-Bench-301 and the Case for Surrogate
Benchmarks for Neural Architecture Search" (2022).

Author: Jose Santiago Echevarria
"""

import logging
import random
from collections import namedtuple
from typing import Dict, List, Optional, Tuple

import os
import numpy as np
import torch
from torch_geometric.data import Data

logger = logging.getLogger(__name__)

# DARTS genotype format
Genotype = namedtuple('Genotype', 'normal normal_concat reduce reduce_concat')

# DARTS operation vocabulary
DARTS_OPS = [
    'max_pool_3x3',
    'avg_pool_3x3',
    'skip_connect',
    'sep_conv_3x3',
    'sep_conv_5x5',
    'dil_conv_3x3',
    'dil_conv_5x5',
]

DARTS_OP_TO_IDX = {op: i for i, op in enumerate(DARTS_OPS)}
DARTS_NUM_OPS = len(DARTS_OPS)  # 7

# Try to import NB-301 API
try:
    import nasbench301 as nb301
    NB301_AVAILABLE = True
except ImportError:
    NB301_AVAILABLE = False
    nb301 = None
    logger.info(
        "NAS-Bench-301 not installed. Install with: pip install nasbench301\n"
        "Also download surrogate models from github.com/automl/nasbench301"
    )


def sample_random_genotype() -> Genotype:
    """
    Sample a uniformly random DARTS genotype.

    Each cell has 4 intermediate nodes, each selecting 2 edges
    (operation + source node) from available inputs.

    Returns:
        A random DARTS Genotype.
    """
    def _sample_cell():
        cell = []
        for node_idx in range(4):  # 4 intermediate nodes
            available = list(range(node_idx + 2))  # inputs 0, 1, ..., node_idx+1
            inputs = random.sample(available, 2)
            for inp in inputs:
                op = random.choice(DARTS_OPS)
                cell.append((op, inp))
        return cell

    return Genotype(
        normal=_sample_cell(),
        normal_concat=[2, 3, 4, 5],
        reduce=_sample_cell(),
        reduce_concat=[2, 3, 4, 5],
    )


def genotype_to_pyg(genotype: Genotype, accuracy: float,
                     cell_type: str = 'normal') -> Data:
    """
    Convert a DARTS genotype cell to a PyG Data object.

    Converts ops-on-edges to ops-on-nodes: each selected operation
    becomes a node, with edges representing dataflow.

    The resulting graph has:
    - 2 input nodes (node 0 = c_{k-2}, node 1 = c_{k-1})
    - 8 operation nodes (4 intermediate x 2 edges each)
    - 4 intermediate aggregation nodes
    - 1 output node (concatenation)
    - Total: up to 15 nodes

    Args:
        genotype: DARTS Genotype namedtuple.
        accuracy: Performance metric for this architecture.
        cell_type: 'normal' or 'reduce'.

    Returns:
        PyG Data object with node features and edge_index.
    """
    cell = genotype.normal if cell_type == 'normal' else genotype.reduce

    # Build the graph
    # Node types: 0=input_0, 1=input_1, 2-9=operations, 10-13=intermediates, 14=output
    nodes = []
    edges_src = []
    edges_dst = []

    # Input nodes (special type, use extra indices beyond DARTS_OPS)
    INPUT_TYPE = DARTS_NUM_OPS      # index 7
    OUTPUT_TYPE = DARTS_NUM_OPS + 1  # index 8
    INTER_TYPE = DARTS_NUM_OPS + 2   # index 9
    total_types = DARTS_NUM_OPS + 3  # 10 total node types

    nodes.append(INPUT_TYPE)   # node 0: input c_{k-2}
    nodes.append(INPUT_TYPE)   # node 1: input c_{k-1}

    node_idx = 2  # next available node index
    intermediate_nodes = []

    for inter_idx in range(4):  # 4 intermediate nodes
        op_nodes_for_inter = []

        for edge_within_node in range(2):  # 2 edges per intermediate node
            edge_idx = inter_idx * 2 + edge_within_node
            op_name, src_node_in_cell = cell[edge_idx]

            # Map cell src_node (0,1 = inputs; 2,3,4,5 = intermediates)
            if src_node_in_cell < 2:
                actual_src = src_node_in_cell  # input node
            else:
                # intermediate node — map to the aggregation node
                inter_offset = src_node_in_cell - 2
                if inter_offset < len(intermediate_nodes):
                    actual_src = intermediate_nodes[inter_offset]
                else:
                    actual_src = 0  # fallback (shouldn't happen in valid genotype)

            # Create operation node
            op_type = DARTS_OP_TO_IDX[op_name]
            nodes.append(op_type)
            op_node = node_idx
            node_idx += 1

            # Edge: source -> operation
            edges_src.append(actual_src)
            edges_dst.append(op_node)

            op_nodes_for_inter.append(op_node)

        # Create intermediate aggregation node
        nodes.append(INTER_TYPE)
        inter_node = node_idx
        node_idx += 1
        intermediate_nodes.append(inter_node)

        # Edges: operations -> intermediate
        for op_n in op_nodes_for_inter:
            edges_src.append(op_n)
            edges_dst.append(inter_node)

    # Output node: concatenation of all intermediates
    nodes.append(OUTPUT_TYPE)
    output_node = node_idx

    for inter_n in intermediate_nodes:
        edges_src.append(inter_n)
        edges_dst.append(output_node)

    # Build one-hot features
    x = torch.zeros(len(nodes), total_types)
    for i, ntype in enumerate(nodes):
        x[i, ntype] = 1.0

    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    y = torch.tensor([accuracy], dtype=torch.float)

    return Data(x=x, edge_index=edge_index, y=y)


def load_nb301_graphs(
    surrogate_dir: str,
    n_samples: int = 10000,
    cell_type: str = 'normal',
    seed: int = 0,
    with_noise: bool = False,
    logger: Optional[logging.Logger] = None,
) -> List[Data]:
    """
    Sample architectures from NAS-Bench-301 and convert to graphs.

    Args:
        surrogate_dir: Path to NB-301 surrogate model directory.
        n_samples: Number of architectures to sample.
        cell_type: 'normal' or 'reduce' cell.
        seed: Random seed for reproducible sampling.
        with_noise: Add evaluation noise to surrogate predictions.
        logger: Logger instance.

    Returns:
        List of PyG Data objects.
    """
    log = logger or logging.getLogger(__name__)

    if not NB301_AVAILABLE:
        raise ImportError(
            "NAS-Bench-301 not installed. Install with: pip install nasbench301"
        )

    # NB301 load_ensemble expects the path to a specific model (e.g., gnn_gin_v1.0)
    gin_model_dir = os.path.join(surrogate_dir, "gnn_gin_v1.0")
    if not os.path.exists(gin_model_dir):
        # Try the surrogate_dir directly in case it points to the model dir itself
        gin_model_dir = surrogate_dir
    log.info(f"Loading NB-301 surrogate from {gin_model_dir}...")
    performance_model = nb301.load_ensemble(gin_model_dir)

    log.info(f"Sampling {n_samples} random architectures (seed={seed})...")
    random.seed(seed)
    np.random.seed(seed)

    graphs = []
    for i in range(n_samples):
        genotype = sample_random_genotype()

        try:
            accuracy = performance_model.predict(
                config=genotype,
                representation='genotype',
                with_noise=with_noise,
            )
            graph = genotype_to_pyg(genotype, accuracy, cell_type)
            graphs.append(graph)
        except Exception as e:
            log.warning(f"Failed to process architecture {i}: {e}")
            continue

        if (i + 1) % 1000 == 0:
            log.info(f"  Sampled {i + 1}/{n_samples} architectures...")

    log.info(f"Loaded {len(graphs)} NB-301 graphs ({cell_type} cell)")
    return graphs
