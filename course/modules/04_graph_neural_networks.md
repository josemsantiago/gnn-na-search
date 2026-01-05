# Module 4: Graph Neural Networks

## Learning Objectives

By the end of this module, you will be able to:
- Explain the message passing paradigm
- Implement GCN, GAT, and GIN from scratch
- Understand graph pooling for graph-level tasks
- Use PyTorch Geometric for GNN development
- Connect GNN concepts to the NAS application

---

## 4.1 Why Graph Neural Networks?

### The Challenge

Traditional neural networks assume:
- **Fixed-size input** (e.g., 28×28 images)
- **Regular structure** (e.g., grid of pixels)

Graphs break both assumptions:
- **Variable size** (different number of nodes)
- **Irregular structure** (arbitrary connections)

```
Traditional Input:           Graph Input:
┌───┬───┬───┐               ○───○
│ 1 │ 2 │ 3 │                 \ /
├───┼───┼───┤                  ○
│ 4 │ 5 │ 6 │                 / \
├───┼───┼───┤               ○   ○───○
│ 7 │ 8 │ 9 │
└───┴───┴───┘
Fixed 3×3 grid             Variable structure
```

### The Solution: Message Passing

GNNs learn by **exchanging information between neighbors**:

```
Each node:
1. Collects messages from neighbors
2. Aggregates them (sum, mean, max)
3. Updates its own representation

This is repeated for multiple "layers"
```

---

## 4.2 The Message Passing Framework

### Core Idea

At each layer, every node:

1. **AGGREGATE**: Gather neighbor features
2. **COMBINE**: Merge with own features
3. **UPDATE**: Transform to new representation

```
Node v's update at layer k:

m_v^(k) = AGGREGATE({h_u^(k-1) : u ∈ N(v)})
h_v^(k) = UPDATE(h_v^(k-1), m_v^(k))
```

### Visual Example

```
Before:                     After one layer:
    1.0                         ?
    (A)                        (A)
   / | \                      / | \
 0.5 0.3 0.2               sum(neighbors)
 (B) (C) (D)               updated features
```

For node A:
- Neighbors: B, C, D with features 0.5, 0.3, 0.2
- Aggregate (sum): 0.5 + 0.3 + 0.2 = 1.0
- Update: Some function of (A's feature, 1.0)

### Python Implementation

```python
import numpy as np

def message_passing_step(adjacency, node_features, weight_matrix):
    """
    One step of message passing.

    Args:
        adjacency: (n, n) adjacency matrix
        node_features: (n, d) node feature matrix
        weight_matrix: (d, d') transformation matrix

    Returns:
        (n, d') updated node features
    """
    # Aggregate: sum of neighbor features
    aggregated = adjacency @ node_features  # (n, d)

    # Combine with self (add identity to adjacency)
    combined = aggregated + node_features

    # Update: linear transformation
    updated = combined @ weight_matrix  # (n, d')

    return updated

# Example
A = np.array([[0, 1, 1],
              [1, 0, 1],
              [1, 1, 0]])  # Triangle graph

X = np.array([[1.0, 0.0],   # Node 0 features
              [0.0, 1.0],   # Node 1 features
              [0.5, 0.5]])  # Node 2 features

W = np.random.randn(2, 4)   # Transform to 4 dimensions

X_new = message_passing_step(A, X, W)
print(f"Original shape: {X.shape}, New shape: {X_new.shape}")
```

---

## 4.3 Graph Convolutional Networks (GCN)

### The GCN Layer

Kipf & Welling (2017) introduced GCN with normalized aggregation:

```
H^(k) = σ(D̃^(-1/2) Ã D̃^(-1/2) H^(k-1) W^(k))
```

Where:
- Ã = A + I (adjacency with self-loops)
- D̃ = diagonal degree matrix of Ã
- W^(k) = learnable weights
- σ = activation (e.g., ReLU)

### Why Normalize?

Without normalization, high-degree nodes dominate:

```
Without normalization:        With normalization:
Hub gets huge signal          All nodes balanced
    ↓                              ↓
  ○─○─○                        ○─○─○
  │ │ │                        │ │ │
  ○─●─○ ← Sum = 6             ○─●─○ ← Normalized
  │ │ │                        │ │ │
  ○─○─○                        ○─○─○
```

### Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    """Single GCN layer."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x, edge_index, num_nodes):
        """
        Args:
            x: (N, in_features) node features
            edge_index: (2, E) edge list
            num_nodes: number of nodes
        """
        # Build adjacency with self-loops
        row, col = edge_index
        adj = torch.zeros(num_nodes, num_nodes)
        adj[row, col] = 1
        adj = adj + torch.eye(num_nodes)  # Add self-loops

        # Compute degree normalization
        deg = adj.sum(dim=1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)

        # Apply transformation and normalization
        x = self.linear(x)
        x = torch.mm(norm, x)

        return x


class GCN(nn.Module):
    """Two-layer GCN for node classification."""

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.5):
        super().__init__()
        self.conv1 = GCNLayer(input_dim, hidden_dim)
        self.conv2 = GCNLayer(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x, edge_index, num_nodes):
        x = self.conv1(x, edge_index, num_nodes)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, num_nodes)
        return x
```

---

## 4.4 Graph Attention Networks (GAT)

### The Idea

Not all neighbors are equally important. GAT learns **attention weights**:

```
α_ij = attention(h_i, h_j)
h_i' = σ(Σ_j α_ij W h_j)
```

### Attention Mechanism

```
For edge (i, j):
1. Transform: z_i = W h_i, z_j = W h_j
2. Concatenate: [z_i || z_j]
3. Score: e_ij = LeakyReLU(a^T [z_i || z_j])
4. Normalize: α_ij = softmax_j(e_ij)
```

### Visual Representation

```
        α=0.6
    ○ ←───── ○
    ↑ α=0.3  ↗ α=0.1
    ○ ←───── ○

Node learns to focus on important neighbors
```

### Implementation

```python
class GATLayer(nn.Module):
    """Single GAT layer."""

    def __init__(self, in_features, out_features, num_heads=4, dropout=0.6):
        super().__init__()
        self.num_heads = num_heads
        self.out_features = out_features

        # Linear transformation
        self.W = nn.Linear(in_features, num_heads * out_features, bias=False)

        # Attention parameters
        self.a_src = nn.Parameter(torch.zeros(num_heads, out_features))
        self.a_dst = nn.Parameter(torch.zeros(num_heads, out_features))
        nn.init.xavier_uniform_(self.a_src.view(num_heads, -1))
        nn.init.xavier_uniform_(self.a_dst.view(num_heads, -1))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        N = x.size(0)
        H, C = self.num_heads, self.out_features

        # Transform features
        x = self.W(x).view(N, H, C)  # (N, H, C)

        # Compute attention scores
        src, dst = edge_index
        e_src = (x[src] * self.a_src).sum(dim=-1)  # (E, H)
        e_dst = (x[dst] * self.a_dst).sum(dim=-1)  # (E, H)
        e = self.leaky_relu(e_src + e_dst)

        # Softmax over neighbors
        alpha = self._softmax_neighbors(e, dst, N)
        alpha = self.dropout(alpha)

        # Weighted aggregation
        out = torch.zeros(N, H, C, device=x.device)
        for i, (s, d) in enumerate(zip(src, dst)):
            out[d] += alpha[i].unsqueeze(-1) * x[s]

        # Concatenate heads
        return out.view(N, H * C)

    def _softmax_neighbors(self, e, dst, N):
        """Compute softmax over each node's neighbors."""
        # Simple implementation (not efficient for large graphs)
        alpha = torch.zeros_like(e)
        for node in range(N):
            mask = dst == node
            if mask.any():
                alpha[mask] = F.softmax(e[mask], dim=0)
        return alpha
```

### Multi-Head Attention

Run K attention heads in parallel, then concatenate:

```
Multi-head output = [head_1 || head_2 || ... || head_K]
```

This captures different types of neighbor relationships.

---

## 4.5 Graph Isomorphism Network (GIN)

### The Expressiveness Problem

GCN and GAT can't distinguish some non-isomorphic graphs. GIN is designed to be **maximally expressive**.

### Theoretical Foundation

GIN is as powerful as the **Weisfeiler-Lehman (WL) test** for graph isomorphism:

```
h_v^(k) = MLP((1 + ε) · h_v^(k-1) + Σ_{u∈N(v)} h_u^(k-1))
```

Key insight: The sum aggregation + MLP is maximally expressive.

### Why Sum Over Mean?

```
Mean loses information:
{1, 1, 1, 1} → mean = 1
{1}          → mean = 1
Can't distinguish!

Sum preserves it:
{1, 1, 1, 1} → sum = 4
{1}          → sum = 1
Different!
```

### Implementation

```python
class GINLayer(nn.Module):
    """GIN layer with learnable epsilon."""

    def __init__(self, in_dim, out_dim, train_eps=True):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.ReLU()
        )
        self.eps = nn.Parameter(torch.zeros(1)) if train_eps else 0

    def forward(self, x, edge_index):
        # Aggregate neighbors (sum)
        src, dst = edge_index
        aggr = torch.zeros_like(x)
        for s, d in zip(src, dst):
            aggr[d] += x[s]

        # Combine with self
        out = (1 + self.eps) * x + aggr

        # Transform
        return self.mlp(out)


class GIN(nn.Module):
    """Full GIN model for graph classification."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=5):
        super().__init__()

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            self.layers.append(GINLayer(in_dim, hidden_dim))

        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index, batch):
        # Node embeddings through GIN layers
        for layer in self.layers:
            x = layer(x, edge_index)

        # Graph-level pooling (sum)
        graph_emb = global_sum_pool(x, batch)

        # Classify
        return self.classifier(graph_emb)


def global_sum_pool(x, batch):
    """Sum node features per graph."""
    num_graphs = batch.max().item() + 1
    out = torch.zeros(num_graphs, x.size(1), device=x.device)
    for i, b in enumerate(batch):
        out[b] += x[i]
    return out
```

---

## 4.6 Graph Pooling

### The Problem

Graphs have variable size, but we need fixed-size representations for:
- Graph classification
- Graph regression
- Architecture performance prediction (our NAS task!)

### Pooling Methods

#### 1. Global Mean Pooling

```python
def global_mean_pool(x, batch):
    """Average node features per graph."""
    num_graphs = batch.max().item() + 1
    out = torch.zeros(num_graphs, x.size(1))
    counts = torch.zeros(num_graphs)

    for i, b in enumerate(batch):
        out[b] += x[i]
        counts[b] += 1

    return out / counts.unsqueeze(1)
```

#### 2. Global Max Pooling

```python
def global_max_pool(x, batch):
    """Max node features per graph."""
    num_graphs = batch.max().item() + 1
    out = torch.full((num_graphs, x.size(1)), float('-inf'))

    for i, b in enumerate(batch):
        out[b] = torch.max(out[b], x[i])

    return out
```

#### 3. Attention Pooling

Learn which nodes are important:

```python
class AttentionPool(nn.Module):
    """Attention-based graph pooling."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x, batch):
        # Compute attention scores
        scores = self.attention(x).squeeze(-1)

        # Softmax per graph
        alpha = scatter_softmax(scores, batch)

        # Weighted sum
        weighted = x * alpha.unsqueeze(-1)
        return global_sum_pool(weighted, batch)
```

### Multi-Scale Pooling

Combine multiple pooling methods:

```python
class MultiScalePooling(nn.Module):
    """Combine mean, max, and attention pooling."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attention_pool = AttentionPool(hidden_dim)
        self.transform = nn.Linear(hidden_dim * 3, hidden_dim)

    def forward(self, x, batch):
        mean_pool = global_mean_pool(x, batch)
        max_pool = global_max_pool(x, batch)
        attn_pool = self.attention_pool(x, batch)

        combined = torch.cat([mean_pool, max_pool, attn_pool], dim=-1)
        return self.transform(combined)
```

---

## 4.7 Jumping Knowledge Connections

### The Over-Smoothing Problem

Deep GNNs make all nodes look similar:

```
Layer 1:  Different features
Layer 2:  Somewhat similar
Layer 3:  More similar
Layer 4:  Very similar
Layer 5:  Almost identical! (over-smoothing)
```

### Solution: Jumping Knowledge (JK)

Aggregate representations from ALL layers:

```
h_final = JK(h^(1), h^(2), ..., h^(K))
```

### JK Aggregation Methods

#### 1. Concatenation

```python
# h^(1) || h^(2) || h^(3)
h_jk = torch.cat([h1, h2, h3], dim=-1)
```

**Pros**: Preserves all information
**Cons**: Large dimension

#### 2. Max Pooling

```python
# Element-wise max across layers
h_jk = torch.stack([h1, h2, h3], dim=0).max(dim=0)[0]
```

**Pros**: Fixed dimension
**Cons**: Loses some information

#### 3. LSTM Aggregation

```python
class JKLSTMAggregation(nn.Module):
    def __init__(self, hidden_dim, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, layer_outputs):
        # Stack: (batch, num_layers, hidden_dim)
        stacked = torch.stack(layer_outputs, dim=1)
        # LSTM processes sequence of layer outputs
        _, (h_n, _) = self.lstm(stacked)
        return h_n.squeeze(0)
```

### Implementation in Our Project

From `gnn_nas/models/multiscale_gin.py`:

```python
class MultiScaleGIN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, jk_mode='cat'):
        # ... layer definitions ...
        self.jk_mode = jk_mode

        if jk_mode == 'cat':
            self.jk_dim = hidden_dim * num_layers
        elif jk_mode == 'lstm':
            self.jk_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
            self.jk_dim = hidden_dim
        else:  # max
            self.jk_dim = hidden_dim

    def forward(self, data):
        layer_outputs = []

        for conv in self.convs:
            x = conv(x, edge_index)
            layer_outputs.append(x)

        # Jumping Knowledge aggregation
        if self.jk_mode == 'cat':
            x = torch.cat(layer_outputs, dim=-1)
        elif self.jk_mode == 'max':
            x = torch.stack(layer_outputs, dim=0).max(dim=0)[0]
        elif self.jk_mode == 'lstm':
            x = self._lstm_aggregate(layer_outputs)

        return x
```

---

## 4.8 Using PyTorch Geometric

### Installation

```bash
pip install torch-geometric
```

### Basic Usage

```python
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool

# Create a graph
x = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.float)  # 3 nodes, 2 features
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])  # Edges

data = Data(x=x, edge_index=edge_index)
print(data)  # Data(x=[3, 2], edge_index=[2, 4])

# Apply GCN
conv = GCNConv(2, 16)
h = conv(data.x, data.edge_index)
print(h.shape)  # torch.Size([3, 16])
```

### Batching Multiple Graphs

```python
# Create multiple graphs
graph1 = Data(x=torch.randn(3, 2), edge_index=torch.tensor([[0,1,2], [1,2,0]]))
graph2 = Data(x=torch.randn(4, 2), edge_index=torch.tensor([[0,1,2,3], [1,2,3,0]]))

# Batch them together
batch = Batch.from_data_list([graph1, graph2])
print(batch)  # DataBatch(x=[7, 2], edge_index=[2, 7], batch=[7])
print(batch.batch)  # tensor([0, 0, 0, 1, 1, 1, 1]) - which graph each node belongs to
```

### Complete Example: Graph Classification

```python
import torch
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool
from torch_geometric.data import Data, DataLoader

class GraphClassifier(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()

        # GIN layers
        nn1 = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim)
        )
        nn2 = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim)
        )

        self.conv1 = GINConv(nn1)
        self.conv2 = GINConv(nn2)

        self.classifier = torch.nn.Linear(hidden_dim, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Message passing
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))

        # Graph pooling
        x = global_mean_pool(x, batch)

        # Classification
        return self.classifier(x)

# Create model
model = GraphClassifier(input_dim=7, hidden_dim=64, num_classes=2)

# Create dummy data
graphs = []
for _ in range(100):
    n = torch.randint(5, 15, (1,)).item()
    x = torch.randn(n, 7)
    edge_index = torch.randint(0, n, (2, n * 2))
    y = torch.randint(0, 2, (1,))
    graphs.append(Data(x=x, edge_index=edge_index, y=y))

# Training
loader = DataLoader(graphs, batch_size=32, shuffle=True)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(10):
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        out = model(batch)
        loss = F.cross_entropy(out, batch.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch}, Loss: {total_loss/len(loader):.4f}")
```

---

## 4.9 Connection to GNN-NAS Project

### Architecture as a Graph

In our project, neural architectures ARE graphs:

```
Input ──→ Conv3x3 ──→ Conv1x1 ──→ Output
            │           ↑
            └───────────┘
                skip connection
```

This becomes:
```python
nodes = ['input', 'conv3x3', 'conv1x1', 'output']
edges = [(0,1), (1,2), (2,3), (0,2)]  # Skip connection!
```

### GNN for Performance Prediction

```python
# From gnn_nas/models/multiscale_gin.py
class MultiScaleGIN(nn.Module):
    """
    GNN that takes architecture graphs as input
    and predicts their performance (accuracy).
    """

    def forward(self, data):
        # data.x: node features (operation types)
        # data.edge_index: connectivity
        # data.batch: which architecture each node belongs to

        # Multi-layer message passing
        for conv in self.convs:
            x = conv(x, edge_index)

        # Pool to get architecture embedding
        arch_embedding = self.pooling(x, batch)

        # Predict accuracy
        return self.predictor(arch_embedding)
```

### Why GIN for NAS?

| Property | Benefit for NAS |
|----------|-----------------|
| WL-expressiveness | Can distinguish different architectures |
| Sum aggregation | Captures architecture size/complexity |
| Multi-scale pooling | Captures local and global patterns |
| JK connections | Preserves operation-level details |

---

## 4.10 Summary

### GNN Comparison

| Model | Aggregation | Expressiveness | Speed |
|-------|-------------|----------------|-------|
| GCN | Normalized mean | Limited | Fast |
| GAT | Attention-weighted | Medium | Medium |
| GIN | Sum + MLP | WL-equivalent | Medium |

### Key Concepts

| Concept | Description |
|---------|-------------|
| Message passing | Nodes exchange info with neighbors |
| Aggregation | Combine neighbor features (sum/mean/max) |
| Pooling | Graph → fixed-size vector |
| JK connections | Combine all layer outputs |
| Over-smoothing | Deep GNNs make nodes similar |

### Key Formulas

| Formula | Model |
|---------|-------|
| h' = σ(D̃⁻¹ÃXW) | GCN |
| h'ᵢ = σ(ΣⱼαᵢⱼWhⱼ) | GAT |
| h' = MLP((1+ε)h + Σhₙ) | GIN |

---

## Exercises

### Exercise 4.1: Message Passing by Hand
For the graph A-B-C (path), compute one step of message passing with sum aggregation.

### Exercise 4.2: Build a GCN
Implement a 2-layer GCN using PyTorch Geometric for node classification.

### Exercise 4.3: Compare Aggregations
On a small graph, compare outputs of GCN (mean), GAT (attention), and GIN (sum).

### Exercise 4.4: Over-smoothing Experiment
Train GINs with 2, 4, 8, and 16 layers. Plot accuracy vs depth.

---

## Next Module

[Module 5: Neural Architecture Search →](05_neural_architecture_search.md)

Now we understand GNNs, let's see how they're used to search for optimal neural architectures!
