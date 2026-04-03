"""
Virtual Node augmentation for architecture graphs.

Adds a global relay node connected bidirectionally to all real nodes.
This reduces the effective graph diameter to 2, allowing every node
to access a summary of the entire architecture from the first message
passing layer.

Theoretical justification:
    - Gilmer et al. (2017): virtual node in MPNN improves molecular property prediction
    - Hu et al. (2020): virtual node is standard in OGB benchmarks
    - GPS (Rampasek et al., NeurIPS 2022): uses virtual node as cheap global attention

    For NAS prediction specifically: architecture DAGs are small (5-7 nodes)
    but directed, meaning information flows one way. The input node never
    receives information from downstream nodes in forward message passing.
    The virtual node breaks this limitation by acting as a global memory
    that all nodes read from and write to at every layer.

    Empirically: +0.011 KT on NAS-Bench-101 at N=423 (5 seeds).

Author: Jose Santiago Echevarria
"""

import torch
from torch_geometric.data import Data
from typing import List


def add_virtual_node(graphs: List[Data], num_real_ops: int = 5) -> List[Data]:
    """
    Add a virtual node to each graph.

    The VN is connected bidirectionally to all real nodes. Its operation
    type is a new type (index = num_real_ops), encoded as an extra
    one-hot dimension appended to node features.

    Args:
        graphs: List of PyG Data objects with op-type one-hot features.
        num_real_ops: Number of real operation types (5 for NB-101).

    Returns:
        New list of Data objects with VN added (num_real_ops+1 feature dims).
    """
    new_graphs = []
    feat_dim = num_real_ops + 1  # extra dim for VN type

    for g in graphs:
        n = g.x.shape[0]

        # Expand features: copy real ops, add VN one-hot
        new_x = torch.zeros(n + 1, feat_dim)
        new_x[:n, :num_real_ops] = g.x[:, :num_real_ops]
        new_x[n, num_real_ops] = 1.0  # VN gets its own type

        # Add VN edges: VN <-> all real nodes (bidirectional)
        vn_idx = n
        vn_to_real = torch.stack([
            torch.full((n,), vn_idx, dtype=torch.long),
            torch.arange(n, dtype=torch.long),
        ])
        real_to_vn = torch.stack([
            torch.arange(n, dtype=torch.long),
            torch.full((n,), vn_idx, dtype=torch.long),
        ])
        new_edges = torch.cat([g.edge_index, vn_to_real, real_to_vn], dim=1)

        new_g = Data(x=new_x, edge_index=new_edges, y=g.y)

        # Preserve rev_edge_index if present
        if hasattr(g, 'rev_edge_index') and g.rev_edge_index is not None:
            # VN edges are symmetric, so reversed VN edges are the same
            rev_vn_to = torch.stack([
                torch.arange(n, dtype=torch.long),
                torch.full((n,), vn_idx, dtype=torch.long),
            ])
            rev_to_vn = torch.stack([
                torch.full((n,), vn_idx, dtype=torch.long),
                torch.arange(n, dtype=torch.long),
            ])
            new_g.rev_edge_index = torch.cat([
                g.rev_edge_index, rev_vn_to, rev_to_vn,
            ], dim=1)

        new_graphs.append(new_g)

    return new_graphs
