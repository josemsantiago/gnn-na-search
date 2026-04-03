# Module 3: Graph Neural Networks from Scratch

## The Challenge

Standard neural networks (MLPs, CNNs) expect fixed-size inputs: a 224x224 image, a 512-dimension vector. But graphs come in different sizes — an architecture might have 5 nodes or 7 nodes, 6 edges or 12 edges. We can't just flatten a graph into a vector because:

1. Graphs have **variable size** (different numbers of nodes and edges).
2. Graphs have **no natural ordering** (which node is "first"?).
3. The **structure** (who connects to whom) carries information.

Graph Neural Networks (GNNs) solve all three problems.

## The Core Idea: Learn by Talking to Neighbors

Imagine each node is a person standing at an intersection, holding a card with their operation type. A GNN works by having each person **talk to their neighbors** and update their card based on what they hear.

After one round of talking:
- Each person knows what they are AND what their immediate neighbors are.

After two rounds:
- Each person knows about their neighbors' neighbors too.

After K rounds:
- Each person has information about nodes up to K hops away.

This is **message passing**, and it's the foundation of every GNN.

## A Single GNN Layer (Simplified)

Here's what happens in one layer, for one node v:

```
1. COLLECT: Gather the feature vectors of all neighbors of v
2. AGGREGATE: Combine them (e.g., sum, mean, or max)
3. UPDATE: Mix the aggregated neighbor info with v's own features
4. TRANSFORM: Apply a learnable transformation (linear layer + activation)
```

In math:
```
h_v' = ReLU(W * AGGREGATE(h_u for u in neighbors(v)) + b)
```

Where:
- h_v is the feature vector of node v (initially the one-hot operation type)
- W is a learnable weight matrix (this is what training optimizes)
- AGGREGATE is usually a sum or mean over neighbor features
- ReLU is an activation function (ReLU(x) = max(0, x))

## Stacking Layers = Larger Receptive Field

One layer lets each node see its immediate neighbors. Stacking layers expands the view:

```
Layer 1: Each node sees 1-hop neighbors
Layer 2: Each node sees 2-hop neighbors (neighbors of neighbors)
Layer 3: Each node sees 3-hop neighbors
...
Layer K: Each node sees K-hop neighbors
```

For NAS-Bench-101 with 5-7 nodes and max diameter of 6 edges, K=5 layers is enough for every node to "see" the entire graph.

## From Node Features to Graph Prediction

After K layers of message passing, each node has a rich representation that encodes both its own operation type AND its structural context. But we need a single number: the predicted accuracy of the entire architecture.

**Pooling** compresses all node representations into one graph representation:

```
graph_repr = MEAN(h_v for all nodes v)
```

Then an MLP (standard neural network) maps this to the prediction:

```
predicted_accuracy = MLP(graph_repr)
```

## Concrete Example

Let's trace through a tiny example. Architecture with 3 nodes:

```
input (node 0) -> conv3x3 (node 1) -> output (node 2)
```

**Initial features (one-hot):**
```
node 0 (input):   [1, 0, 0, 0, 0]
node 1 (conv3x3): [0, 0, 1, 0, 0]
node 2 (output):  [0, 0, 0, 0, 1]
```

**Layer 1:** Each node gathers neighbor info.
```
node 0: no incoming edges -> h_0' = transform(h_0) = transform([1,0,0,0,0])
node 1: incoming from node 0 -> h_1' = transform(h_1 + W*h_0)
node 2: incoming from node 1 -> h_2' = transform(h_2 + W*h_1)
```

After layer 1:
- Node 0 knows: "I am input"
- Node 1 knows: "I am conv3x3, and my input comes from an input node"
- Node 2 knows: "I am output, and I receive from a conv3x3"

**Layer 2:** Another round.
```
node 2 now receives from node 1, which already encodes info about node 0
```

After layer 2:
- Node 2 knows: "I am output, receiving from conv3x3, which receives from input"
- Node 2 has a representation of the ENTIRE architecture!

**Pooling:**
```
graph_repr = mean(h_0', h_1', h_2')
```

**Prediction:**
```
accuracy = MLP(graph_repr) = 0.923
```

## Three Famous GNN Architectures

### GCN (Graph Convolutional Network, Kipf & Welling 2017)
Normalizes messages by the square root of source and destination degrees:
```
h_v' = ReLU(W * SUM(h_u / sqrt(deg(u) * deg(v)) for u in neighbors(v)))
```
Simple, effective, widely used.

### GIN (Graph Isomorphism Network, Xu et al. 2019)
Proven to be as powerful as the Weisfeiler-Leman graph isomorphism test:
```
h_v' = MLP((1 + epsilon) * h_v + SUM(h_u for u in neighbors(v)))
```
The most theoretically powerful standard GNN.

### GAT (Graph Attention Network, Velickovic et al. 2018)
Uses attention to weight neighbor contributions differently:
```
alpha_uv = softmax(attention_score(h_u, h_v))
h_v' = ReLU(SUM(alpha_uv * W * h_u))
```
Learns which neighbors are more important.

## The Limitation: All Edges Are Equal

Notice something about all three architectures above: **they treat every edge the same way.** The message from a conv3x3 to a maxpool is processed identically to the message from a conv1x1 to a maxpool.

But in real neural architectures, the interaction between operations matters! A conv3x3 followed by maxpool has a different computational meaning than conv1x1 followed by maxpool. Standard GNNs can't capture this.

This is the limitation that **GATES** and our **FORGE** framework address.

## Code: A Minimal GNN in PyTorch

```python
import torch
import torch.nn as nn
from torch_scatter import scatter_add

class SimpleGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim)
    
    def forward(self, x, edge_index):
        src, dst = edge_index
        # Transform source node features
        messages = self.W(x[src])
        # Aggregate: sum messages going to each destination
        aggregated = scatter_add(messages, dst, dim=0, dim_size=x.size(0))
        # Activate
        return torch.relu(aggregated)

class SimpleGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            SimpleGNNLayer(input_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(num_layers)
        ])
        self.predictor = nn.Linear(hidden_dim, 1)
    
    def forward(self, x, edge_index, batch):
        h = x
        for layer in self.layers:
            h = layer(h, edge_index)
        # Mean pooling per graph
        from torch_geometric.nn import global_mean_pool
        graph_repr = global_mean_pool(h, batch)
        return self.predictor(graph_repr)
```

This is a working GNN! It's simple, but it captures the core idea. The models in our framework are more sophisticated versions of this same pattern.

## Summary

| Concept | Meaning |
|---------|---------|
| Message passing | Nodes exchange information with neighbors |
| K layers | Each node sees K-hop neighborhood |
| Pooling | Compress all nodes into one graph vector |
| GCN, GIN, GAT | Three standard GNN architectures |
| Limitation | Standard GNNs treat all edges equally |

**Next:** [Module 4 — Message Passing Deep Dive](04_message_passing.md)
