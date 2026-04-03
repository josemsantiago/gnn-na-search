# Module 9: AFOI — The Adaptive Gate

## The Formula

The entire adaptive gate can be expressed in one line:

```
gate = g_base(op_dst) + conceptor(n) * g_residual(op_src, op_dst)
```

Where `conceptor(n)` is a per-dimension scaling coefficient:

```
conceptor_k = sigma_k^2 / (sigma_k^2 + lambda(n))
lambda(n) = C * log(d) / n
```

Let's understand each piece.

## Piece 1: The Base Gate

```python
g_base = sigmoid(linear(embedding(op_destination)))
```

This is essentially GATES' gate — a scalar function of the destination operation type. It's always active, providing a stable baseline. Think of it as the "default volume setting" for each operation type.

## Piece 2: The Pair Residual

```python
src_emb = embedding(op_source)
dst_emb = embedding(op_destination)
g_residual = tanh(MLP(concat(src_emb, dst_emb)))
```

This captures the pair-specific DEVIATION from the base. "Conv3x3->maxpool needs the gate 0.1 higher than the base maxpool gate." It uses `tanh` (range [-1, 1]) instead of `sigmoid` (range [0, 1]) because residuals should be centered at zero — sometimes the pair interaction increases the gate, sometimes it decreases it.

**Crucially:** the MLP's last layer is initialized to ZERO. At the start of training, `g_residual = 0` everywhere. The model begins life as a pure scalar gate, identical to GATES. Pair interactions only appear when training provides enough evidence for them. This is the Net2Net principle.

## Piece 3: The Conceptor Coefficient

This is the heart of the innovation. For each hidden dimension k:

```
conceptor_k = sigma_k^2 / (sigma_k^2 + lambda(n))
```

### What is sigma_k^2?
The running variance of messages on hidden dimension k. Computed as an exponential moving average during training. High variance means dimension k carries a strong, varying signal. Low variance means it's relatively constant (not informative for pair discrimination).

### What is lambda(n)?
The "noise floor," set by the training set size:
```
lambda(n) = C * log(d) / n
```
- `n` is the number of training architectures
- `d` is the hidden dimension (96 in our case)
- `C` is a learnable per-layer constant (initialized at 10, parameterized as C = exp(log_C) so it stays positive, optimized by gradient descent)

### How it works:

**When n is small (say n=200):**
- lambda(n) = 10 * log(96) / 200 = 0.228
- For a dimension with sigma_k^2 = 0.1: conceptor = 0.1 / 0.328 = 0.30
- For a dimension with sigma_k^2 = 1.0: conceptor = 1.0 / 1.228 = 0.81
- Most dimensions are partially suppressed. Only the strongest pair signals pass.

**When n is large (say n=5000):**
- lambda(n) = 10 * log(96) / 5000 = 0.009
- For a dimension with sigma_k^2 = 0.1: conceptor = 0.1 / 0.109 = 0.92
- For a dimension with sigma_k^2 = 1.0: conceptor = 1.0 / 1.009 = 0.99
- Almost all dimensions are active. The full pair residual passes.

## Why This Formula?

The formula `sigma/(sigma + lambda)` is classical — it is the **Wiener filter** (Wiener, 1949), equivalent to **Tikhonov/ridge regression shrinkage** (Tikhonov, 1943), and the diagonal special case of **Jaeger's reservoir conceptors** (Jaeger, 2014). These are different names for the same mathematical object, not independent discoveries.

**We do NOT claim this formula is new.** What IS new is applying it to GNN message gating:

### As a Wiener Filter
"Given a signal mixed with noise, the optimal filter passes each component in proportion to its signal-to-noise ratio."

Our sigma_k^2 IS the signal power per dimension. Our lambda(n) IS the estimation noise from finite data. The formula gives the optimal per-dimension filter.

### As Tikhonov/Ridge Shrinkage
"When estimating parameters from limited data, shrink each parameter toward zero in proportion to how uncertain you are about it."

With more data (larger n), lambda decreases, and the shrinkage relaxes — allowing more complex (pair-conditioned) gate behavior.

### As a Diagonal Conceptor
"Given a reservoir with state correlation R, the conceptor C = R(R + alpha^{-2}I)^{-1} selects the most active state dimensions."

Our running message variance IS the diagonal of R. Our lambda(n) IS alpha^{-2}. This conceptor naturally selects which hidden dimensions carry enough signal to justify pair-conditioned gating.

The novelty is in the APPLICATION: using this classical formula as a closed-form mechanism — with a single learned C per layer — to make GNN gate complexity data-dependent. No prior GNN work does this.

## The Complete Gate, Visually

```
                    +----------+
   op_destination -->| Base Gate |---> g_base [0, 1]
                    +----------+        |
                                        |  (always active)
                                        |
                    +------------+      |
   op_source ------>|            |      |
   op_destination ->| Pair MLP   |---> g_residual [-1, 1]
                    |(zero-init) |      |
                    +------------+      |  * conceptor(n)
                                        |  (0 when n small,
                    +------------+      |   1 when n large)
   message_stats -->| Conceptor  |------+
   dataset_size n ->| sigma/(    |
                    | sigma+     |
                    | lambda(n)) |
                    +------------+
                                        |
                                        v
                                    FINAL GATE = g_base + conceptor * g_residual
                                    Range: [0, 1] (clamped)
```

## Why Not Just Use Dropout?

A simpler approach: apply random dropout to the pair residual, with dropout rate proportional to 1/n. This would suppress pair interactions probabilistically when data is scarce.

We tested this (Concrete Dropout, Gal et al. 2017). It works (+0.003 KT over vanilla FOI) but:
1. It's stochastic — different forward passes give different results
2. The per-dimension adaptation is learned, not principled
3. It doesn't use the actual message statistics (sigma_k)

The conceptor approach is deterministic, uses running statistics, and has theoretical guarantees.

## Code Walkthrough

```python
class AFOILayer(nn.Module):
    def forward(self, x, edge_index, op_indices, n_train):
        src, dst = edge_index
        
        # Compute messages
        msgs = self.W_msg(x[src])
        
        # Base gate (destination-only, like GATES)
        g_base = self.scalar_gate(self.op_emb(op_indices[dst]))
        
        # Pair residual (source + destination, initialized to zero)
        src_emb = self.op_emb(op_indices[src])
        dst_emb = self.op_emb(op_indices[dst])
        g_residual = self.pair_gate_mlp(torch.cat([src_emb, dst_emb], dim=-1))
        
        # Conceptor coefficient (adapts to data size)
        sigma = self.running_msg_variance  # updated during training
        C = torch.exp(self.log_C)  # learned per layer, initialized at 10
        lambda_n = C * math.log(96) / max(n_train, 1)
        conceptor = sigma / (sigma + lambda_n)
        
        # Combine
        gate = clamp(g_base + conceptor * g_residual, 0, 1)
        
        # Apply gate to messages and aggregate
        gated_msgs = msgs * gate
        aggregated = scatter_add(gated_msgs, dst, dim=0)
        ...
```

## Summary

| Component | What it does | Why it matters |
|-----------|-------------|----------------|
| g_base | Scalar gate (destination-only) | Always-available simple prior |
| g_residual | Pair gate (source + destination) | Captures operation interactions |
| conceptor | Scales residual by data quality | Adapts complexity to data regime |
| Net2Net init | Residual starts at zero | Model begins as scalar gate |
| C (learned) | Per-layer shrinkage strength | Self-calibrates via gradient descent, init at 10 |
| lambda(n) | Noise floor from dataset size | Principled threshold from classical estimation theory |

**Next:** [Module 10 — Putting It All Together](10_putting_it_together.md)
