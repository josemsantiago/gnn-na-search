# Module 6: GATES — The State of the Art

## What is GATES?

GATES (Graph-based Architecture Type Encoding Scheme) is the state-of-the-art predictor for NAS (Ning et al., ECCV 2020; IEEE TPAMI 2022). Understanding what it does and why it works is essential to understanding what we improve upon.

## The GATES Architecture, Step by Step

### Step 1: Node Initialization

Each node gets a learned embedding based on its operation type:
```
h_v = linear_projection(one_hot(operation_type(v)))
```

This converts the 5-dimensional one-hot vector into a richer hidden representation (128 dimensions in the official implementation).

### Step 2: Message Passing (4 layers)

GATES uses a GCN-like message passing with one key modification — **post-aggregation gating**:

```python
# For each layer:
support = W @ h                    # 1. Linear transform of all node features
agg = adjacency @ support          # 2. Aggregate: each node sums its neighbors
gate = sigmoid(linear(op_emb(v)))  # 3. Compute gate from destination op type
h' = gate * agg + support          # 4. Gate the aggregate + residual
```

Let's break down what each step does:

1. **Linear transform:** Project node features through a weight matrix. This is the standard learnable transformation.

2. **Aggregate:** Each node sums its neighbors' transformed features. This is standard GCN aggregation with no normalization.

3. **Gate:** A SINGLE linear layer maps the destination node's operation embedding to a gate vector. This is the GATES innovation — the gate controls how much of the neighborhood signal each node accepts, based on what operation the node performs.

4. **Residual:** The gated aggregate is added to the pre-aggregation features (`support`). This is an intra-layer residual — not a skip connection to the initial features.

### Step 3: Readout

After 4 layers of message passing, mean pooling compresses all node representations into a single graph vector:
```
graph_repr = mean(h_v for all nodes v)
```

### Step 4: Prediction

An MLP maps the graph representation to a scalar prediction:
```
predicted_accuracy = Linear(200, 1)(ReLU(Linear(128, 200)(graph_repr)))
```

## Key Design Choices in GATES

### Post-Aggregation Gating

GATES gates AFTER aggregating neighbors. The gate sees the total incoming signal, not individual messages. This means GATES cannot distinguish "a conv3x3 neighbor sent a strong signal" from "three conv1x1 neighbors sent weak signals that sum to the same amount." 

But this limitation is also a strength: with only 5 operation types, the model learns 5 gate vectors — very few parameters that converge quickly from limited data.

### Destination-Only Gate

The gate depends ONLY on the receiving node's operation type. A conv3x3 node always applies the same gate to its aggregated neighborhood, regardless of whether its neighbors are conv1x1 or maxpool. This is the simplest possible operation-aware gate.

### Intra-Layer Residual

```
h' = gate * agg + support
```

The residual adds the pre-transform features (`support = W * h`) back to the gated aggregation. This ensures the node retains its own information even if the gate suppresses the neighborhood signal.

### Shared Embeddings

The operation embedding table is shared across all 4 layers. This means the same operation embedding is used to compute gates at every depth, which reduces parameters and acts as regularization.

### No Normalization Layers

Unlike many modern GNNs, GATES does not use BatchNorm or LayerNorm between layers. The intra-layer residual and the gate's sigmoid activation provide sufficient training stability.

## GATES' Strengths

1. **Sample efficient:** Only 5 gate vectors to learn. Converges well with 200-1000 labeled architectures.
2. **Simple:** The gating is a single linear layer with sigmoid. No MLP, no pair conditioning.
3. **Integrated design:** Post-agg gating + intra-layer residual + shared embeddings form a clean, minimal system.
4. **Strong results:** Published KT 0.763-0.859 on NAS-Bench-101.

## GATES' Limitations

1. **Cannot model pair interactions:** The gate depends only on the destination. "conv3x3 -> maxpool" is gated identically to "conv1x1 -> maxpool."
2. **Fixed complexity:** The gate has the same expressiveness whether trained on 200 or 20,000 examples.
3. **Unidirectional:** Only processes the forward direction of the DAG. Does not capture gradient flow information.
4. **No global context:** No virtual node or global attention. Nodes only see their local neighborhood.

## Our GATES Reimplementation

We reimplemented GATES from the official `aw_nas` source code (github.com/walkerning/aw_nas) to ensure fair comparison. Our reimplementation supports two modes:

- **Dual embedding mode (NB-101):** Separate embedding tables for source and destination nodes, matching the original GATES design where the gate depends on the destination embedding while messages are transformed through the source embedding.
- **Generic mode (NB-201, NB-301, TransNAS):** A single shared embedding table, suitable for benchmarks where the operation vocabulary or graph structure differs from NB-101.

Both modes match the core GATES design:
- Post-aggregation destination-only gating (single linear, not MLP)
- Shared operation embeddings across all layers
- Intra-layer residual (gated_agg + support)
- Official hyperparameters: 4 layers, hidden=128, op_embed=48, MLP head [200, 1]

On our data splits with our evaluation protocol, GATES achieves KT ~0.663 at N=2118 (50 seeds). This is the ground truth number we compare against.

## Why Fair Comparison Matters

The GATES paper reports KT 0.843 at N~1906. Our reimplementation on our splits gets 0.663. The ~0.18 difference comes from:
- Different data splits (the paper's train/test partition is unknown)
- Different training procedures (optimizer, schedule, epochs)
- Possible hyperparameter tuning in the paper
- Different evaluation metrics (mean vs. median, confidence intervals)

We do NOT compare against paper numbers. We compare against our reimplementation on identical splits. This is the only honest comparison.

## Summary

| Aspect | GATES |
|--------|-------|
| Gate type | Post-aggregation, destination-only |
| Gate function | Single linear + sigmoid |
| Layers | 4, hidden_dim=128 |
| Residual | Intra-layer (gated_agg + support) |
| Readout | Mean pooling |
| Direction | Unidirectional |
| Parameters | ~118K |
| Strength | Sample efficient, simple |
| Limitation | Cannot model operation pairs |

**Next:** [Module 7 — FOI and FORGE: Our First Framework](07_foi_and_forge.md)
