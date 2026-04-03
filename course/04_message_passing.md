# Module 4: Message Passing Deep Dive

## The Message Passing Framework

Every GNN layer follows the same abstract pattern (Gilmer et al., ICML 2017):

```
For each node v:
    1. MESSAGE:   m_uv = M(h_u, h_v, e_uv)    for each neighbor u
    2. AGGREGATE: a_v = AGG({m_uv : u in N(v)})
    3. UPDATE:    h_v' = U(h_v, a_v)
```

Where:
- **M** is the message function (what information to send)
- **AGG** is the aggregation function (how to combine messages)
- **U** is the update function (how to combine old state with new info)

The entire GNN is defined by these three choices.

## Message Functions

The message function determines what node u tells node v. Options:

**Identity (GIN-style):**
```
m_uv = h_u
```
Just send your current representation. Simple, but proven maximally powerful for graph isomorphism testing.

**Linear transform:**
```
m_uv = W * h_u
```
Project the representation through a weight matrix. Most common choice.

**Edge-conditioned:**
```
m_uv = W * h_u * edge_feature(u,v)
```
Modulate the message based on the edge type. This is where GATES and AFOI differ from standard GNNs.

## Aggregation Functions

How to combine messages from multiple neighbors:

**Sum:**
```
a_v = SUM(m_uv for u in neighbors(v))
```
Most common. Preserves information about how many neighbors sent similar messages. GIN proves this is the most expressive choice for graph isomorphism.

**Mean:**
```
a_v = MEAN(m_uv for u in neighbors(v))
```
Normalizes by degree. More robust for nodes with many neighbors but loses information about neighborhood size.

**Max:**
```
a_v = MAX(m_uv for u in neighbors(v))
```
Only keeps the strongest signal per dimension. Useful when one neighbor dominates.

**Attention-weighted sum (GAT):**
```
alpha_uv = softmax(attention(h_u, h_v))  # learn how much to weight each neighbor
a_v = SUM(alpha_uv * m_uv)
```
Data-dependent weighting. More flexible but harder to train with little data.

## Update Functions

How to combine the aggregated neighborhood info with the node's own representation:

**Replace:**
```
h_v' = activation(a_v)
```
Throw away old representation, use only neighbor info. Risky — can forget the node's own identity.

**Add (residual):**
```
h_v' = activation(a_v + h_v)
```
Keep old info and add new. Prevents information loss. Used in our FORGE.

**GRU-style:**
```
z = sigmoid(W_z * [h_v, a_v])     # how much to update
h_v' = (1 - z) * h_v + z * tanh(W * [h_v, a_v])
```
Learned gate decides how much to change. More expressive but more parameters.

**Gated (GATES-style):**
```
h_v' = sigmoid(gate(op_v)) * a_v + W * h_v
```
The gate controls how much of the neighborhood signal to accept, conditioned on the node's operation type. This is GATES' key innovation.

## Where Gating Happens Matters

Consider this: you have a node v of type "output" with 3 incoming messages from conv3x3, conv1x1, and maxpool. You want to weight these messages differently.

**Pre-aggregation gating (what FORGE does):**
```
m1 = gate(conv3x3, output) * W * h_conv3x3    # gate = 0.8
m2 = gate(conv1x1, output) * W * h_conv1x1    # gate = 0.3
m3 = gate(maxpool, output) * W * h_maxpool     # gate = 0.6
a_v = m1 + m2 + m3
```
Each message is individually weighted BEFORE summing. The gate can distinguish between different source operations.

**Post-aggregation gating (what GATES does):**
```
a_v = W * h_conv3x3 + W * h_conv1x1 + W * h_maxpool
h_v' = gate(output) * a_v + W * h_v
```
All messages are summed first, then the aggregate is gated as a whole. The gate can only scale the total incoming signal, not individual contributions.

Pre-aggregation is more expressive (can treat each source differently). Post-aggregation is more sample-efficient (fewer parameters to learn: one gate per destination type vs. one per source-destination pair).

## Over-Smoothing: When Message Passing Goes Wrong

A critical problem: after many rounds of message passing, all node representations converge to similar values. This is called **over-smoothing**.

Why it happens: each round mixes a node's representation with its neighbors'. After K rounds, the node's representation is an average of its K-hop neighborhood. In small graphs (5-7 nodes), a few rounds are enough to mix everyone with everyone.

Solutions:
- **Residual connections:** h' = layer(h) + h (we use this)
- **Normalization:** Keep feature scale stable across layers
- **Skip to initial:** h' = layer(h) + h_initial (GATES uses this)
- **Fewer layers:** If K is too large, reduce it
- **Virtual node:** Provides global info so fewer layers suffice (we use this)

## Batch Processing

In practice, we process many graphs simultaneously by combining them into a single large graph (with no edges between different graphs). PyTorch Geometric handles this via the `batch` vector:

```python
# 3 graphs with 4, 5, and 3 nodes
batch = [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2]
# Node 0-3 belong to graph 0
# Node 4-8 belong to graph 1
# Node 9-11 belong to graph 2
```

Message passing works identically — nodes only send messages along edges, which only exist within the same graph. Pooling aggregates per-graph using the batch vector.

## Summary

| Design choice | Options | Our choice | Why |
|--------------|---------|------------|-----|
| Message | Identity, linear, gated | Gated (pair-conditioned) | Captures operation interactions |
| Aggregation | Sum, mean, max, attention | Sum (scatter_add) | Maximally expressive (GIN theory) |
| Update | Replace, add, GRU, gated | Add (residual) | Simple, prevents information loss |
| Gating location | Pre-agg, post-agg | Pre-aggregation | More expressive per-source control |
| Over-smoothing | Residual, norm, fewer layers | Residual + VN | VN reduces needed depth |

**Next:** [Module 5 — Gating, Attention, and Why Operations Matter](05_gating_and_attention.md)
