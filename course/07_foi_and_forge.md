# Module 7: FOI and FORGE — Our First Framework

## The Key Insight: Pairs Matter

If operations account for ~63% of performance variance, then the **interaction between adjacent operations** should carry even more information. A conv3x3 feeding into a maxpool creates a different computational pattern than a conv3x3 feeding into a conv1x1.

Standard GNNs (Module 3) can't distinguish these cases. GATES (Module 6) can distinguish "messages arriving at maxpool" from "messages arriving at conv1x1" — but it can't distinguish "message FROM conv3x3 arriving at maxpool" from "message FROM conv1x1 arriving at maxpool."

Our Factorized Operation Interaction (FOI) layer can.

## The FOI Layer

For each edge (u -> v) in the architecture DAG:

```
1. Look up operation embeddings for source and destination:
     src_emb = embedding(op_type(u))    # e.g., embedding of "conv3x3"
     dst_emb = embedding(op_type(v))    # e.g., embedding of "maxpool"

2. Compute pair-specific gate:
     gate = sigmoid(MLP(concat(src_emb, dst_emb)))  # 96-dim gate vector

3. Apply gate to message:
     message = gate * (W @ h_u)

4. Aggregate gated messages:
     aggregated = SUM(message for all incoming edges to v)

5. Update with self-loop:
     self_weight = sigmoid(linear(embedding(op_type(v))))
     h_v' = LayerNorm(ReLU(aggregated + self_weight * h_v))
```

The critical difference from GATES: the gate at step 2 depends on BOTH `op_type(u)` and `op_type(v)`, not just `op_type(v)`.

## Bidirectional Encoding

In a real neural network, performance depends on:
- **Forward (data) flow:** how features propagate from input to output
- **Backward (gradient) flow:** how gradients propagate from loss to parameters

We capture both by running two independent stacks of FOI layers:
- **Forward stack:** processes edges in their natural direction (input -> output)
- **Reverse stack:** processes edges in reversed direction (output -> input)

Each stack has its own weights. The final graph representation concatenates both:
```
graph_repr = concat(mean_pool(forward_nodes), mean_pool(reverse_nodes))
```

This gives us a 192-dimensional graph representation (96 from each direction) that encodes both flow directions.

## The "Less is More" Discovery

We tested two feature sets:
- **Full features (11-dim):** one-hot op type + degree + position + path counts
- **Op-only features (5-dim):** just one-hot op type

Counterintuitively, op-only features won by +0.023 KT. Why?

The extra structural features (degree, position) encode information that the GNN can already compute from the graph topology through message passing. By providing these features directly, we gave the model a shortcut that prevented it from learning the deeper structural relationships.

With op-only features, the GNN is forced to discover structural properties through message passing — which is exactly what message passing is designed to do.

## FOI-Predictor Results

On NAS-Bench-101 with 50 seeds per configuration:

| Model | N=211 | N=423 | N=2118 | N=4236 |
|-------|-------|-------|--------|--------|
| **FOI-Predictor** | **0.599** | **0.640** | **0.697** | **0.707** |
| GIN | 0.548 | 0.598 | 0.674 | 0.683 |
| GAT | 0.517 | 0.605 | 0.665 | 0.690 |
| GCN | 0.508 | 0.572 | 0.642 | 0.684 |

FOI consistently outperformed all standard GNN baselines at every training size.

## What FOI-Predictor Got Right

1. **Pair-conditioned gating:** More expressive than destination-only, validated by experiments
2. **Bidirectional encoding:** Captures both data and gradient flow
3. **Factorized embeddings:** Efficient parameter sharing across pairs
4. **Op-only features:** Simpler is better

## What FOI-Predictor Left on the Table

1. **No adaptation to data regime:** The pair gate has the same complexity at N=200 and N=4000
2. **No global information relay:** Nodes only see their neighborhood after K layers
3. **The GATES gap:** Our initial comparison against GATES paper numbers (0.76+) showed a large gap — though we later discovered this comparison was unfair (Module 11)

These limitations motivated the development of FORGE (Modules 8-10).

## Summary

| Innovation | What it does | Impact |
|-----------|-------------|--------|
| Pair-conditioned gating | Gate messages by (source, destination) pair | +0.026 over GIN at N=2118 |
| Bidirectional encoding | Forward + reverse message passing | Captures gradient flow |
| Factorized embeddings | Shared embeddings across pairs | Parameter efficient |
| Op-only features | Minimal input, force GNN to learn | +0.023 over full features |

**Next:** [Module 8 — The Adaptation Problem](08_the_adaptation_problem.md)
