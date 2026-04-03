# Module 5: Gating, Attention, and Why Operations Matter

## The ~63% Insight

Before diving into gating mechanisms, let's understand WHY operations matter so much.

We performed a variance decomposition analysis on NAS-Bench-101. We grouped architectures that share the same topology (same wiring) but differ only in which operations are assigned to each node. The result:

**Operations account for ~63% of performance variance within the same topology.**

This means if you know the wiring pattern, the specific choice of operations (conv3x3 vs. conv1x1 vs. maxpool at each position) explains most of the remaining performance difference. This is the foundational insight behind operation-aware gating.

## What is Gating?

Gating is a simple but powerful idea: **multiply a signal by a learned value between 0 and 1** to control how much of it passes through.

```
output = gate * signal
```

If gate = 1.0, the full signal passes. If gate = 0.0, the signal is blocked. If gate = 0.5, half the signal passes.

The gate itself is computed from some context (like the operation type), making the filtering **data-dependent**. This is analogous to:
- A **dimmer switch** on a light: controls how much light passes
- A **volume knob** on a radio: controls how much sound passes
- An **amplifier's gain**: controls signal strength in electronics

## Gating vs. Attention

Gating and attention are closely related:

**Gating:** Scale a signal based on context.
```
output = sigmoid(f(context)) * signal
```
The gate value is independent for each signal.

**Attention:** Weight signals relative to each other.
```
weights = softmax(f(signal_1, signal_2, ...))
output = SUM(weight_i * signal_i)
```
The weights sum to 1, creating competition between signals.

Gating is simpler and more stable (each gate is independent). Attention is more flexible but harder to train with limited data (must estimate relative importance of all signals simultaneously).

## Three Levels of Operation-Aware Gating

### Level 1: No Gating (GIN, GCN)
All operations are treated identically. A message from conv3x3 is processed the same as a message from maxpool.

```
message = W * h_source
```

The GNN can only distinguish operations through their one-hot features, which get mixed into the representation during message passing. This is implicit and indirect.

### Level 2: Destination-Only Gating (GATES)
The gate depends on what operation the RECEIVING node is. "I'm a maxpool — I want to attenuate my incoming signals."

```
gate = sigmoid(linear(embedding(op_destination)))
h_v' = gate * aggregated_messages + self_representation
```

This is GATES' approach. It's sample-efficient because there are only 5 operation types, so the model needs to learn only 5 gate vectors. But it can't distinguish between "message from conv3x3 TO maxpool" and "message from conv1x1 TO maxpool" — both are scaled by the same maxpool gate.

### Level 3: Pair-Conditioned Gating (FOI / FORGE)
The gate depends on BOTH the source and destination operation. "conv3x3 talking to maxpool should be amplified; conv1x1 talking to maxpool should be suppressed."

```
src_emb = embedding(op_source)
dst_emb = embedding(op_destination)
gate = sigmoid(MLP(concat(src_emb, dst_emb)))
message = gate * W * h_source
```

This is our approach. It's more expressive because it captures pairwise interactions. But it needs more data to learn 25 possible pair interactions (5 x 5) vs. just 5 destination-only gates.

## Factorized Operation Interaction (FOI)

A naive pair-conditioned gate would learn 25 independent gate vectors (one per operation pair). This is wasteful — most pairs share underlying structure.

FOI **factorizes** the pair interaction through shared embeddings:

```
# 5 operation embeddings of dimension 32 (shared)
embeddings = Embedding(5, 32)

# For edge u -> v:
src_emb = embeddings[op_type[u]]  # 32-dim
dst_emb = embeddings[op_type[v]]  # 32-dim
gate = sigmoid(MLP(concat(src_emb, dst_emb)))  # MLP: 64 -> hidden -> hidden
```

This is like how matrix factorization works in recommendation systems: instead of learning a separate preference for every user-item pair, you learn low-dimensional embeddings for users and items and compute preferences from their interaction.

With 5 operations and 32-dimensional embeddings, FOI uses 5 x 32 = 160 embedding parameters to capture all 25 pair interactions, instead of 25 x hidden independent gate vectors.

## The Expressiveness vs. Efficiency Tradeoff

This is the central tension in the field:

```
No gating (GIN)     ←→     Destination gating (GATES)     ←→     Pair gating (FOI)
Less expressive                                                    More expressive
More sample-efficient                                             Less sample-efficient
```

With 200 training examples, GATES works better because it only needs to learn 5 gate patterns. With 4,000 examples, FOI works better because it can distinguish 25 pair patterns.

**FORGE resolves this tradeoff** by adapting the gate complexity to the data. More on this in Module 9.

## Worked Example: How Gating Changes the Computation

Consider a 4-node architecture:
```
input -> conv3x3 -> maxpool -> output
```

**Without gating (GIN):**
```
Layer 1:
  maxpool receives from conv3x3: message = W * h_conv3x3
  output receives from maxpool:  message = W * h_maxpool
```
Both messages are treated identically — just matrix multiply.

**With destination gating (GATES):**
```
Layer 1:
  gate_maxpool = sigmoid(linear(emb(maxpool))) = [0.8, 0.3, 0.9, ...]
  gate_output = sigmoid(linear(emb(output))) = [0.6, 0.7, 0.4, ...]
  
  maxpool receives: gate_maxpool * (W * h_conv3x3)
  output receives:  gate_output * (W * h_maxpool)
```
Now each operation type scales incoming signals differently.

**With pair gating (FOI/AFOI):**
```
Layer 1:
  gate_conv3x3_to_maxpool = sigmoid(MLP(emb(conv3x3) || emb(maxpool))) = [0.9, 0.2, 0.8, ...]
  gate_maxpool_to_output = sigmoid(MLP(emb(maxpool) || emb(output))) = [0.4, 0.8, 0.6, ...]
  
  maxpool receives: gate_conv3x3_to_maxpool * (W * h_conv3x3)
  output receives:  gate_maxpool_to_output * (W * h_maxpool)
```
Now each specific operation PAIR has its own gate pattern!

## Summary

| Gating Level | Conditions On | Parameters | Used By |
|-------------|--------------|------------|---------|
| None | Nothing | 0 | GIN, GCN |
| Destination-only | op(destination) | 5 gate vectors | GATES |
| Pair-conditioned | op(source), op(destination) | 5 shared embeddings + MLP | FOI, FORGE |

The next module covers GATES in detail, and Module 7 covers our FOI/FORGE approach.

**Next:** [Module 6 — GATES: The State of the Art](06_gates_architecture.md)
