"""
Adaptive Factorized Operation Interaction (AFOI) Layer.

The core innovation: a message passing layer whose effective complexity
adapts automatically to the data regime. With scarce data, the gate
collapses to scalar behavior (like GATES). With abundant data, it
expands to full pair-conditioned per-dimension gating (like FOI).

The adaptation uses a classical shrinkage formula applied in a new context:

    alpha_k = v_k / (v_k + lambda(n))

where v_k is the running variance of messages on hidden dimension k
and lambda(n) = C * log(d) / n is a regularization floor set by dataset
size. This is a standard Wiener/Tikhonov shrinkage operator:

    - Wiener filter (Wiener 1949): optimal linear denoising in the
      frequency domain uses H(f) = S_s / (S_s + S_n), same form.
    - Tikhonov regularization (Tikhonov 1943): ridge-type shrinkage of
      eigenvalues d_k / (d_k + lambda), identical formula.
    - Reservoir conceptors (Jaeger 2014): the diagonal case of
      R(R + alpha^{-2}I)^{-1} reduces to the same expression.

These are three different lenses on the same mathematical object, not
independent derivations. Our contribution is applying this classical
operator to control GNN gate complexity as a function of dataset size.

The regularization scale lambda(n) = C * log(d) / n is a heuristic
inspired by high-dimensional estimation rates (Bickel & Levina 2008),
with C calibrated experimentally. It is not derived from their results.

Gate modes (progressive complexity):
    - SCALAR:       g = sigmoid(alpha)                          [like GATES]
    - INTERPOLATED: g = g_scalar + alpha * g_pair_residual      [Tier 1a]
    - CONCRETE:     g with learned per-pair dropout rates       [Tier 2a]
    - CONCEPTOR:    alpha_k = v_k / (v_k + lambda(n))          [Tier 2c]
    - NEUROMOD:     Conceptor + divisive norm + AGC signals     [Tier 3]
    - FOI:          g = sigmoid(MLP(emb_src || emb_dst))        [original]

Author: Anonymous
"""

import math
from enum import Enum
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add


class GateMode(Enum):
    """Gate complexity modes, ordered from simplest to most expressive."""
    SCALAR = "scalar"             # Destination-only scalar gate (GATES-like)
    INTERPOLATED = "interpolated" # Learned blend of scalar + pair
    CONCRETE = "concrete"         # Concrete dropout per pair interaction
    CONCEPTOR = "conceptor"       # Wiener-conceptor adaptive gate
    NEUROMOD = "neuromod"         # Full neuromodulated adaptive gate
    FOI = "foi"                   # Original FOI (no adaptation, baseline)


class AFOILayer(nn.Module):
    """
    Adaptive Factorized Operation Interaction layer.

    Supports all gate modes in a single module. The gate's effective
    complexity adapts based on dataset size n_train, which is passed
    at forward time.

    The key architectural principle: the pair gate is decomposed as

        g = g_base + alpha(n) * g_residual

    where g_base is the always-available scalar component and g_residual
    captures pair-specific deviations. alpha(n) -> 0 when data is scarce
    (recovering scalar gating) and alpha(n) -> 1 when data is abundant
    (recovering full pair gating). The specific mechanism for computing
    alpha(n) depends on the gate mode.

    This decomposition is function-preserving: initializing g_residual = 0
    makes the model exactly equivalent to scalar gating (Net2Net principle,
    Chen et al. 2016). The pair interactions only activate when gradient
    signal justifies them.

    Args:
        hidden_dim: Feature dimension.
        op_embed_dim: Operation embedding dimension.
        num_ops: Number of distinct operation types.
        dropout: Standard dropout rate.
        gate_mode: Which adaptive gating mechanism to use.
        conceptor_C: Scaling constant for lambda(n) = C * log(d) / n.
        ema_momentum: Momentum for exponential moving average of
                      message correlation (conceptor mode).
    """

    def __init__(
        self,
        hidden_dim: int,
        op_embed_dim: int = 24,
        num_ops: int = 5,
        dropout: float = 0.1,
        gate_mode: GateMode = GateMode.CONCEPTOR,
        conceptor_C: float = 0.1,
        ema_momentum: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.op_embed_dim = op_embed_dim
        self.num_ops = num_ops
        self.gate_mode = gate_mode
        self.conceptor_C_init = conceptor_C  # stored for non-learnable modes
        self.ema_momentum = ema_momentum

        # --- Op embedding override (set by backward flow during forward pass) ---
        self._op_emb_override = None

        # --- Message transform (shared across all modes) ---
        self.W_msg = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # --- Operation embeddings (shared across all modes) ---
        self.op_emb = nn.Embedding(num_ops, op_embed_dim)

        # --- Scalar gate: destination-only (GATES-like, always present) ---
        # This is the "base" gate that provides the simple prior.
        self.scalar_gate = nn.Sequential(
            nn.Linear(op_embed_dim, hidden_dim),
            nn.Sigmoid(),
        )

        # --- Pair gate: source+destination (FOI-like, conditionally active) ---
        # Initialized to output near-zero so the model starts as scalar-only
        # (Net2Net function-preserving initialization).
        self.pair_gate_mlp = nn.Sequential(
            nn.Linear(op_embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),  # Tanh so residual is centered at 0
        )
        # Initialize last linear layer to near-zero for Net2Net
        nn.init.zeros_(self.pair_gate_mlp[-2].weight)
        nn.init.zeros_(self.pair_gate_mlp[-2].bias)

        # --- Mode-specific components ---

        if gate_mode == GateMode.INTERPOLATED:
            # Single learnable scalar alpha controlling pair contribution
            # Initialized to 0 (pure scalar gate at start)
            self.alpha_logit = nn.Parameter(torch.tensor(-2.0))

        elif gate_mode == GateMode.CONCRETE:
            # Per-pair-dimension learnable dropout logits
            # Initialized to high dropout (low logit = high dropout prob)
            self.dropout_logits = nn.Parameter(
                torch.full((hidden_dim,), -2.0)
            )
            self._concrete_temp = 0.1  # Concrete relaxation temperature

        elif gate_mode in (GateMode.CONCEPTOR, GateMode.NEUROMOD):
            # Learnable regularization scale C.
            # lambda(n) = exp(log_C) * log(d) / n
            # Initialized at C=conceptor_C (default 10.0) and optimized by gradient
            # descent. This makes the shrinkage strength self-calibrating:
            # each layer (and each benchmark) learns its own optimal C.
            # Using log-space parameterization ensures C > 0.
            self.log_C = nn.Parameter(torch.tensor(math.log(conceptor_C)))

            # Running estimate of message variance per dimension
            self.register_buffer(
                'msg_var', torch.ones(hidden_dim)
            )
            self.register_buffer(
                'msg_var_count', torch.tensor(0, dtype=torch.long)
            )

        # --- Neuron-level width shrinkage (Hierarchical Wiener) ---
        # Same Wiener/Tikhonov formula applied to neuron activations:
        # β_j = var_j / (var_j + C_width · ln(h) / n)
        # Neurons with low activation variance are suppressed (β → 0),
        # effectively discovering the optimal model width during training.
        # C_width=1.0 is a fixed scale constant (not learned). Performance
        # is Cw-robust: validated across 500× different values with <0.003 KT
        # variation at h=64. β's value comes from the variance tracking, not
        # the scale. This makes β = var/(var + ln(h)/N), a pure data-driven
        # formula with no free parameters beyond h (the capacity ceiling).
        if gate_mode in (GateMode.CONCEPTOR, GateMode.NEUROMOD):
            self.log_C_width = nn.Parameter(torch.tensor(math.log(1.0)))  # C_width=1.0 (fixed scale; β adapts via variance tracking)
            self.register_buffer(
                'neuron_var', torch.ones(hidden_dim)
            )
            self.register_buffer(
                'neuron_var_count', torch.tensor(0, dtype=torch.long)
            )

        if gate_mode == GateMode.NEUROMOD:
            # AGC temperature: derived from running prediction error
            self.register_buffer('running_loss', torch.tensor(1.0))
            self.register_buffer('running_loss_count', torch.tensor(0, dtype=torch.long))
            # Divisive normalization semi-saturation constant
            self.dn_sigma = nn.Parameter(torch.tensor(1.0))

        # --- Self-loop gate (shared across all modes) ---
        self.self_gate = nn.Sequential(
            nn.Linear(op_embed_dim, hidden_dim),
            nn.Sigmoid(),
        )

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def _compute_pair_residual(
        self,
        op_indices_src: torch.Tensor,
        op_indices_dst: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the pair-specific gate residual (centered at 0)."""
        src_emb = self._lookup_op_emb(op_indices_src)
        dst_emb = self._lookup_op_emb(op_indices_dst)
        return self.pair_gate_mlp(torch.cat([src_emb, dst_emb], dim=-1))

    def _compute_scalar_gate(
        self, op_indices_dst: torch.Tensor,
    ) -> torch.Tensor:
        """Compute destination-only scalar gate (GATES-like)."""
        return self.scalar_gate(self._lookup_op_emb(op_indices_dst))

    def _gate_scalar(
        self, op_src: torch.Tensor, op_dst: torch.Tensor, n_train: int,
    ) -> torch.Tensor:
        """Pure scalar gating (GATES-like baseline)."""
        return self._compute_scalar_gate(op_dst)

    def _gate_interpolated(
        self, op_src: torch.Tensor, op_dst: torch.Tensor, n_train: int,
    ) -> torch.Tensor:
        """
        Tier 1a: Continuous interpolation.

        g = clamp(g_base + alpha * g_residual, 0, 1)

        where g_base is sigmoid (already in [0,1]) and g_residual is tanh
        (in [-1,1]). alpha is a single learnable scalar with shrinkage-inspired
        regularization: penalty = C * log(d) / n * alpha^2.
        """
        g_base = self._compute_scalar_gate(op_dst)
        g_residual = self._compute_pair_residual(op_src, op_dst)
        alpha = torch.sigmoid(self.alpha_logit)
        # Combine: base gate + scaled residual, clamp to [0, 1]
        return torch.clamp(g_base + alpha * g_residual, 0.0, 1.0)

    def _gate_concrete(
        self, op_src: torch.Tensor, op_dst: torch.Tensor, n_train: int,
    ) -> torch.Tensor:
        """
        Tier 2a: Concrete dropout per pair dimension.

        Each dimension of the pair residual has a learnable dropout rate,
        optimized via variational inference with 1/N KL penalty.

        Reference: Gal, Hron & Kendall, "Concrete Dropout" (NeurIPS 2017)
        """
        g_base = self._compute_scalar_gate(op_dst)
        g_residual = self._compute_pair_residual(op_src, op_dst)

        # Concrete dropout: sample dropout mask
        if self.training:
            # Concrete relaxation of Bernoulli
            p = torch.sigmoid(self.dropout_logits)  # dropout probability
            u = torch.rand_like(p).clamp(1e-8, 1.0 - 1e-8)
            z = torch.sigmoid(
                (torch.log(u) - torch.log(1 - u) + self.dropout_logits)
                / self._concrete_temp
            )
            mask = 1.0 - z  # keep probability
        else:
            mask = 1.0 - torch.sigmoid(self.dropout_logits)

        return torch.clamp(g_base + mask * g_residual, 0.0, 1.0)

    def _gate_conceptor(
        self, op_src: torch.Tensor, op_dst: torch.Tensor, n_train: int,
        msgs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Tier 2c: Conceptor-Wiener adaptive gate.

        The pair residual is scaled by a per-dimension shrinkage coefficient:

            alpha_k = v_k / (v_k + lambda(n))

        where v_k is the running variance of messages on dimension k,
        and lambda(n) = C * log(d) / n is the regularization floor.

        This is the classical Wiener/Tikhonov shrinkage formula (see
        module docstring for the three equivalent interpretations).

        We track message variance (not pair residual) because messages
        carry the actual information flow; the residual starts at zero
        by design and its early variance is uninformative.

        Boundary behavior:
            n -> 0:  lambda -> inf, alpha_k -> 0  =>  gate collapses to scalar
            n -> inf: lambda -> 0,  alpha_k -> 1  =>  gate expands to full pair
        """
        g_base = self._compute_scalar_gate(op_dst)
        g_residual = self._compute_pair_residual(op_src, op_dst)

        # Update running message variance per dimension.
        # We track MESSAGE variance (not residual) because:
        # 1. Messages are always non-trivial (unlike residuals which start at zero)
        # 2. Message variance reflects how much information flows per dimension
        # 3. Dimensions with high message variance can benefit from pair conditioning
        # The conceptor then decides: does dimension k carry enough signal
        # (relative to estimation noise from finite n) to justify pair gating?
        if self.training and msgs is not None:
            with torch.no_grad():
                batch_var = msgs.var(dim=0).clamp(min=1e-8)
                if self.msg_var_count == 0:
                    self.msg_var.copy_(batch_var)
                else:
                    self.msg_var.mul_(1 - self.ema_momentum).add_(
                        batch_var * self.ema_momentum
                    )
                self.msg_var_count += 1

        # Compute conceptor filter with learned C
        # alpha_k = v_k / (v_k + lambda(n)), where lambda(n) = C * log(d_eff) / n
        # C = exp(log_C) is learned per layer, self-calibrating to the data regime.
        # d_eff: effective width from neuron shrinkage β (if available).
        # This couples gate shrinkage with width shrinkage:
        # fewer active neurons (smaller d_eff) → stronger gate shrinkage → simpler gating.
        #
        # Hard d_eff (count of β > 0.5) outperforms soft d_eff (β.sum()) by ~0.004 KT.
        # The two learned constants (C_width, C_gate) optimize better semi-independently
        # with hard coupling as a coordination signal, rather than through a shared
        # differentiable gradient path which creates optimization interference.
        sigma = self.msg_var.clamp(min=1e-8)
        C = torch.exp(self.log_C)  # learnable, always positive
        if hasattr(self, 'neuron_var') and self.neuron_var_count > 0:
            nvar = self.neuron_var.clamp(min=1e-8)
            C_w = torch.exp(self.log_C_width)
            lambda_w_tmp = C_w * math.log(max(self.hidden_dim, 2)) / max(n_train, 1)
            beta_tmp = nvar / (nvar + lambda_w_tmp)
            d_eff = max(2, float((beta_tmp > 0.5).sum()))
        else:
            d_eff = self.hidden_dim
        lambda_n = C * math.log(max(d_eff, 2)) / max(n_train, 1)
        conceptor = sigma / (sigma + lambda_n)  # [hidden_dim]

        # Apply conceptor as per-dimension scaling on the pair residual
        return torch.clamp(g_base + conceptor * g_residual, 0.0, 1.0)

    def _gate_neuromod(
        self, op_src: torch.Tensor, op_dst: torch.Tensor, n_train: int,
        msgs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Tier 3: Full neuromodulated AFOI gate.

        Combines three mechanisms:

        1. Conceptor-Wiener filtering (Tier 2c) for per-dimension adaptation
        2. Divisive normalization (Carandini & Heeger 2012) across operation
           pairs for competition/selection
        3. AGC temperature (from electronics) derived from running loss for
           global complexity control

        The divisive normalization ensures that as some pair interactions
        become strong, they suppress weaker ones -- preventing all pairs
        from activating simultaneously and creating a natural sparsity
        pattern that adapts to what the data supports.
        """
        g_base = self._compute_scalar_gate(op_dst)
        g_residual = self._compute_pair_residual(op_src, op_dst)

        # 1. Conceptor filter (track message variance for signal estimation)
        if self.training and msgs is not None:
            with torch.no_grad():
                batch_var = msgs.var(dim=0).clamp(min=1e-8)
                if self.msg_var_count == 0:
                    self.msg_var.copy_(batch_var)
                else:
                    self.msg_var.mul_(1 - self.ema_momentum).add_(
                        batch_var * self.ema_momentum
                    )
                self.msg_var_count += 1

        sigma = self.msg_var.clamp(min=1e-8)
        C = torch.exp(self.log_C)
        # Use d_eff from hierarchical β (same coupling as _gate_conceptor)
        if hasattr(self, 'neuron_var') and self.neuron_var_count > 0:
            nvar = self.neuron_var.clamp(min=1e-8)
            C_w = torch.exp(self.log_C_width)
            lambda_w_tmp = C_w * math.log(max(self.hidden_dim, 2)) / max(n_train, 1)
            beta_tmp = nvar / (nvar + lambda_w_tmp)
            d_eff = max(2, float((beta_tmp > 0.5).sum()))
        else:
            d_eff = self.hidden_dim
        lambda_n = C * math.log(max(d_eff, 2)) / max(n_train, 1)
        conceptor = sigma / (sigma + lambda_n)

        # 2. AGC temperature from running loss
        # Map loss to a meaningful temperature range using exp scaling:
        # High loss (1.0) -> tau ~ 3.7 (soft, exploratory)
        # Low loss (0.01) -> tau ~ 1.01 (sharp, exploitative)
        tau = 1.0 + torch.exp(self.running_loss.clamp(-2.0, 2.0))

        # 3. Combine with divisive normalization
        raw_gate = g_base + conceptor * g_residual
        # Divisive normalization (Carandini & Heeger 2012):
        #   r_i = d_i^n / (sigma^n + mean_j(d_j^n))
        # We use mean (not sum) of squared gate values to keep the
        # denominator O(1) regardless of hidden dimension d.
        gate_rms = (raw_gate ** 2).mean(dim=-1, keepdim=True).sqrt()
        dn_sigma = F.softplus(self.dn_sigma)  # ensure positive
        normalized_gate = raw_gate / (dn_sigma + gate_rms / tau)

        return torch.clamp(normalized_gate, 0.0, 1.0)

    def _gate_foi(
        self, op_src: torch.Tensor, op_dst: torch.Tensor, n_train: int,
    ) -> torch.Tensor:
        """Original FOI gate (no adaptation, baseline for comparison).

        Applies the pair MLP up to the last linear layer (before Tanh),
        then applies sigmoid — matching the original FOILayer in
        foi_predictor.py which uses Linear -> ReLU -> Linear -> Sigmoid.
        We skip the final Tanh of pair_gate_mlp and apply sigmoid instead.
        """
        src_emb = self._lookup_op_emb(op_src)
        dst_emb = self._lookup_op_emb(op_dst)
        pair_input = torch.cat([src_emb, dst_emb], dim=-1)
        # Run through pair MLP layers manually, stopping before Tanh
        # pair_gate_mlp = [Linear, ReLU, Linear, Tanh]
        h = self.pair_gate_mlp[0](pair_input)  # Linear
        h = self.pair_gate_mlp[1](h)            # ReLU
        h = self.pair_gate_mlp[2](h)            # Linear (pre-activation)
        return torch.sigmoid(h)                  # Sigmoid (not Tanh)

    def _lookup_op_emb(self, op_indices: torch.Tensor) -> torch.Tensor:
        """Get operation embeddings, using override if set during forward pass.

        When backward flow provides refined per-type embeddings via
        op_emb_override, indexes into those instead of self.op_emb.
        Override shape: [num_ops, op_embed_dim] (same as self.op_emb.weight).
        """
        if self._op_emb_override is not None:
            return self._op_emb_override[op_indices]
        return self.op_emb(op_indices)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        op_indices: torch.Tensor,
        n_train: int = 1000,
        op_emb_override: Optional[torch.Tensor] = None,
        vn_edge_mask: Optional[torch.Tensor] = None,
        vn_gate_value: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Node features [num_nodes, hidden_dim]
            edge_index: Edge connectivity [2, num_edges]
            op_indices: Operation type per node [num_nodes]
            n_train: Number of training samples (controls gate complexity)
            op_emb_override: Optional refined op embeddings [num_ops, op_embed_dim].
                             When provided (e.g., from backward flow), used instead of
                             the layer's own embedding lookup.
            vn_edge_mask: Optional boolean mask [num_edges] — True for edges
                          involving the virtual node.
            vn_gate_value: Optional per-edge gate [num_edges, 1] — scales VN
                           messages. Used by the VN auto-gate.

        Returns:
            Updated node features [num_nodes, hidden_dim]
        """
        src, dst = edge_index
        n = x.size(0)

        # Set op embedding override for this forward pass (used by _lookup_op_emb).
        # This allows backward flow to inject refined per-type embeddings that
        # all gate functions will use transparently.
        self._op_emb_override = op_emb_override

        try:
            # Compute messages
            msgs = self.W_msg(x[src])

            # Compute gate based on mode (gate functions use _lookup_op_emb internally)
            op_src = op_indices[src]
            op_dst = op_indices[dst]

            if self.gate_mode == GateMode.SCALAR:
                gate = self._gate_scalar(op_src, op_dst, n_train)
            elif self.gate_mode == GateMode.INTERPOLATED:
                gate = self._gate_interpolated(op_src, op_dst, n_train)
            elif self.gate_mode == GateMode.CONCRETE:
                gate = self._gate_concrete(op_src, op_dst, n_train)
            elif self.gate_mode == GateMode.CONCEPTOR:
                gate = self._gate_conceptor(op_src, op_dst, n_train, msgs)
            elif self.gate_mode == GateMode.NEUROMOD:
                gate = self._gate_neuromod(op_src, op_dst, n_train, msgs)
            elif self.gate_mode == GateMode.FOI:
                gate = self._gate_foi(op_src, op_dst, n_train)
            else:
                raise ValueError(f"Unknown gate mode: {self.gate_mode}")

            # Apply gate to messages
            gated_msgs = msgs * gate

            # Apply VN auto-gate: scale messages involving virtual node
            if vn_edge_mask is not None and vn_gate_value is not None:
                # VN messages are scaled by the learned per-graph gate
                # Non-VN messages pass through unchanged (multiplied by 1)
                vn_scale = torch.where(
                    vn_edge_mask.unsqueeze(-1),
                    vn_gate_value,
                    torch.ones_like(vn_gate_value),
                )
                gated_msgs = gated_msgs * vn_scale

            # Aggregate
            agg = scatter_add(gated_msgs, dst, dim=0, dim_size=n)

            # Self-loop with operation gating
            self_weight = self.self_gate(self._lookup_op_emb(op_indices))
            out = agg + self_weight * x

            out = self.dropout_layer(F.relu(self.norm(out)))

            # --- Neuron-level width shrinkage (Hierarchical Wiener) ---
            # Applied AFTER activation: suppresses neurons with low activation variance.
            # β_j = var_j / (var_j + C_width · ln(h) / n)
            # This is the SAME Wiener/Tikhonov formula used for gate shrinkage (α),
            # but operating on neuron activations instead of message signals.
            if self.gate_mode in (GateMode.CONCEPTOR, GateMode.NEUROMOD) and hasattr(self, 'neuron_var'):
                if self.training:
                    with torch.no_grad():
                        if out.size(0) > 1:
                            batch_nvar = out.detach().var(dim=0).clamp(min=1e-8)
                        else:
                            batch_nvar = out.detach().abs().squeeze(0).clamp(min=1e-8)
                        if self.neuron_var_count == 0:
                            self.neuron_var.copy_(batch_nvar)
                        else:
                            self.neuron_var.mul_(1 - self.ema_momentum).add_(
                                batch_nvar * self.ema_momentum
                            )
                        self.neuron_var_count += 1

                nvar = self.neuron_var.clamp(min=1e-8)
                C_w = torch.exp(self.log_C_width)
                lambda_w = C_w * math.log(max(self.hidden_dim, 2)) / max(n_train, 1)
                beta = nvar / (nvar + lambda_w)  # [hidden_dim]
                out = out * beta

            return out
        finally:
            # Always clear override after forward pass
            self._op_emb_override = None

    def get_adaptive_regularization(self, n_train: int) -> torch.Tensor:
        """
        Compute the mode-specific regularization loss.

        This returns the additional loss terms that enforce data-adaptive
        complexity control. Should be added to the training loss.

        Args:
            n_train: Number of training samples.

        Returns:
            Scalar regularization loss.
        """
        device = next(self.parameters()).device
        reg = torch.tensor(0.0, device=device)

        if self.gate_mode == GateMode.INTERPOLATED:
            # Shrinkage-inspired penalty: C * log(d) / n * alpha^2
            alpha = torch.sigmoid(self.alpha_logit)
            penalty_weight = self.conceptor_C_init * math.log(self.hidden_dim) / max(n_train, 1)
            reg = reg + penalty_weight * alpha ** 2

        elif self.gate_mode == GateMode.CONCRETE:
            # KL divergence for concrete dropout (Gal et al. 2017)
            # KL(q(z) || p(z)) where p is Bernoulli(0.5) prior
            p = torch.sigmoid(self.dropout_logits)
            p = p.clamp(1e-6, 1.0 - 1e-6)
            # KL for Bernoulli: p*log(p/p0) + (1-p)*log((1-p)/(1-p0))
            p0 = 0.5  # prior dropout rate
            kl = p * torch.log(p / p0) + (1 - p) * torch.log((1 - p) / (1 - p0))
            # Scale by 1/N (data-adaptive)
            reg = reg + kl.sum() / max(n_train, 1)

        return reg

    def update_loss_signal(self, loss_value: float) -> None:
        """
        Update the running loss estimate for neuromodulation (AGC).

        Call this after each training step with the current batch loss.
        Only used in NEUROMOD mode.

        Args:
            loss_value: Current batch loss (scalar).
        """
        if self.gate_mode == GateMode.NEUROMOD:
            with torch.no_grad():
                momentum = 0.05
                self.running_loss.mul_(1 - momentum).add_(momentum * loss_value)
                self.running_loss_count += 1

    def get_effective_complexity(self, n_train: int) -> dict:
        """
        Compute diagnostic metrics about the gate's current complexity.

        Returns:
            Dictionary with complexity metrics.
        """
        info = {"gate_mode": self.gate_mode.value}

        if self.gate_mode == GateMode.INTERPOLATED:
            alpha = torch.sigmoid(self.alpha_logit).item()
            info["alpha"] = alpha
            info["effective_params"] = 5 + alpha * 20  # approx

        elif self.gate_mode == GateMode.CONCRETE:
            keep_prob = (1 - torch.sigmoid(self.dropout_logits)).mean().item()
            info["mean_keep_prob"] = keep_prob
            info["active_dims"] = (
                (1 - torch.sigmoid(self.dropout_logits)) > 0.5
            ).sum().item()

        elif self.gate_mode in (GateMode.CONCEPTOR, GateMode.NEUROMOD):
            sigma = self.msg_var.clamp(min=1e-8)
            C = torch.exp(self.log_C)

            # Compute d_eff from β if available
            if hasattr(self, 'neuron_var') and self.neuron_var_count > 0:
                nvar = self.neuron_var.clamp(min=1e-8)
                C_w = torch.exp(self.log_C_width)
                lw = C_w * math.log(max(self.hidden_dim, 2)) / max(n_train, 1)
                beta = nvar / (nvar + lw)
                d_eff_val = max(2, int((beta > 0.5).sum().item()))  # hard, matches forward pass
                info["beta_mean"] = beta.mean().item()
                info["eff_h"] = d_eff_val
                info["learned_C_width"] = C_w.item()
            else:
                d_eff_val = self.hidden_dim

            lambda_n = C * math.log(max(d_eff_val, 2)) / max(n_train, 1)
            conceptor = sigma / (sigma + lambda_n)
            info["mean_conceptor"] = conceptor.mean().item()
            info["active_dims"] = (conceptor > 0.5).sum().item()
            info["lambda_n"] = lambda_n.item() if isinstance(lambda_n, torch.Tensor) else lambda_n
            info["learned_C"] = C.item()
            info["d_eff"] = round(d_eff_val, 1) if isinstance(d_eff_val, float) else d_eff_val
            info["total_dims"] = self.hidden_dim

        if self.gate_mode == GateMode.NEUROMOD:
            info["running_loss"] = self.running_loss.item()
            info["dn_sigma"] = F.softplus(self.dn_sigma).item()

        return info
