"""
Backward Flow Module for FORGE.

Implements the backward (gradient-flow simulation) stream that runs in
parallel with FORGE's forward and reverse AFOI layers. The backward
stream is a lightweight GCN that captures training dynamics information
and uses it to iteratively refine operation embeddings at each depth level.

This is NOT a preprocessing step — it is mathematically integrated into
FORGE's layer stack. At each depth ℓ:

    1. Forward AFOI layer processes h_fwd with pair-conditioned gating
    2. Reverse AFOI layer processes h_rev with pair-conditioned gating
    3. Backward GCN processes h_bwd on transposed adjacency (lightweight)
    4. EmbeddingRefinement updates op_embs using forward + backward context
    5. Subsequent layers use the refined embeddings

The backward stream captures how information flows from output back to
input (analogous to gradient backpropagation during training). This is
orthogonal to FORGE's pair-conditioned gating — the backward stream
refines WHAT the operations represent, while pair gating controls
HOW operation interactions are weighted.

Inspired by TA-GATES (Ning et al., NeurIPS 2022) but fundamentally
different: TA-GATES uses backward flow to update embeddings outside
the main GCN stack; FORGE integrates it within each layer, so pair
gating directly benefits from depth-wise refined embeddings.

Author: Anonymous
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add
from typing import Optional


class BackwardGCNLayer(nn.Module):
    """Lightweight GCN layer for the backward (gradient-flow) stream.

    Simulates information flowing from output nodes back through the DAG,
    analogous to gradient propagation during training. Uses simple GCN
    message passing without pair-conditioned gating — the backward stream
    is intentionally lightweight to keep the parameter overhead small.

    The backward GCN uses operation embeddings for destination-only gating
    (similar to GATES), providing operation-awareness without the full
    pair decomposition used in the forward/reverse AFOI layers.
    """

    def __init__(self, hidden_dim: int, op_embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.weight = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.op_gate = nn.Linear(op_embed_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                op_embs: torch.Tensor, op_indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node hidden states [N, hidden_dim].
            edge_index: Edge connectivity [2, E] (should be REVERSED edges
                        for backward flow).
            op_embs: Operation embedding table [num_ops, op_embed_dim].
            op_indices: Operation type per node [N].

        Returns:
            Updated node hidden states [N, hidden_dim].
        """
        src, dst = edge_index
        n = x.size(0)

        support = self.weight(x)
        agg = scatter_add(support[src], dst, dim=0, dim_size=n)
        agg = agg + support  # plus_I: include self in gated aggregation

        # Destination-only operation gating (lightweight, no pair gate)
        gate = torch.sigmoid(self.op_gate(op_embs[op_indices]))
        out = gate * agg + support

        return self.dropout(F.relu(self.norm(out)))


class EmbeddingRefinement(nn.Module):
    """Per-layer operation embedding refinement.

    Takes the current operation embeddings along with forward and backward
    context, and produces a delta that refines the embeddings. Only
    parametrized operations (convolutions) get updated — skip connections,
    pooling, and input/output nodes keep their original embeddings.

    This is the mathematical integration point between the three streams:
    forward AFOI + reverse AFOI + backward GCN all inform how operation
    embeddings evolve across depth.
    """

    def __init__(self, op_embed_dim: int, hidden_dim: int):
        super().__init__()
        # Input: op_embs + forward_context + backward_context (per-type averages)
        self.mlp = nn.Sequential(
            nn.Linear(op_embed_dim + hidden_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, op_embed_dim),
        )
        # Learnable scale factor (initialized small for stability)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, op_embs: torch.Tensor,
                fwd_context: torch.Tensor, bwd_context: torch.Tensor,
                op_indices: torch.Tensor, param_mask: torch.Tensor,
                num_ops: int) -> torch.Tensor:
        """
        Refine operation embeddings using forward + backward context.

        Args:
            op_embs: Current operation embeddings [num_ops, op_embed_dim].
            fwd_context: Forward node representations [N, hidden_dim].
            bwd_context: Backward node representations [N, hidden_dim].
            op_indices: Operation type per node [N].
            param_mask: Per-type mask [num_ops, 1] — 1.0 for parametrized ops.
            num_ops: Number of operation types.

        Returns:
            Refined operation embeddings [num_ops, op_embed_dim].
        """
        device = op_embs.device

        # Aggregate forward/backward context per operation type
        fwd_per_type = torch.zeros(num_ops, fwd_context.size(-1), device=device)
        bwd_per_type = torch.zeros(num_ops, bwd_context.size(-1), device=device)
        counts = torch.zeros(num_ops, 1, device=device)

        # Scatter-add per-node representations to per-type.
        # Asymmetric detachment by design:
        #   - fwd_context is detached: forward AFOI layers should not receive
        #     gradient signal from the embedding refinement path (they have
        #     their own loss gradient through the main prediction head).
        #   - bwd_context is NOT detached: the backward stream's role is to
        #     provide gradient-carrying context for embedding refinement,
        #     analogous to how actual training gradients inform parameter updates.
        fwd_per_type.scatter_add_(0, op_indices.unsqueeze(-1).expand_as(fwd_context),
                                  fwd_context.detach())
        bwd_per_type.scatter_add_(0, op_indices.unsqueeze(-1).expand_as(bwd_context),
                                  bwd_context)
        counts.scatter_add_(0, op_indices.unsqueeze(-1),
                            torch.ones(op_indices.size(0), 1, device=device))

        # Average (avoid division by zero)
        counts = counts.clamp(min=1)
        fwd_per_type = fwd_per_type / counts
        bwd_per_type = bwd_per_type / counts

        # Compute delta
        combined = torch.cat([op_embs.detach(), fwd_per_type, bwd_per_type], dim=-1)
        delta = self.mlp(combined)

        # Apply update only to parametrized operations
        refined = op_embs + self.scale * param_mask * delta

        return refined
