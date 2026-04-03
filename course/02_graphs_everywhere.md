# Module 2: Graphs and Why They Matter

## What is a Graph?

A graph is a collection of **nodes** (things) and **edges** (connections between things). That's it. Incredibly simple, yet powerful enough to represent almost any structured data.

**Everyday graphs:**
- Social network: nodes = people, edges = friendships
- Road map: nodes = intersections, edges = roads
- Molecule: nodes = atoms, edges = chemical bonds
- Website: nodes = pages, edges = hyperlinks

**Neural architecture as a graph:**
- Nodes = operations (conv3x3, maxpool, etc.)
- Edges = data flow (output of one op feeds into the next)

## Directed Acyclic Graphs (DAGs)

Neural architectures are specifically **directed acyclic graphs (DAGs)**:

- **Directed:** edges have a direction. Data flows from input to output, not backwards.
- **Acyclic:** no loops. You can't follow edges and arrive back where you started. (If you could, the network would process data forever.)

Example: a simple 4-node architecture
```
    input
    /   \
conv3x3  conv1x1
    \   /
    output
```

This is a DAG with 4 nodes and 4 edges:
- input -> conv3x3
- input -> conv1x1
- conv3x3 -> output
- conv1x1 -> output

## Representing Graphs in Code

There are two standard ways to represent a graph in code:

### Adjacency Matrix
A square matrix where entry (i,j) = 1 if there's an edge from node i to node j.

```python
#         input  conv3x3  conv1x1  output
# input     0      1        1       0
# conv3x3   0      0        0       1
# conv1x1   0      0        0       1
# output    0      0        0       0

adj = [[0,1,1,0],
       [0,0,0,1],
       [0,0,0,1],
       [0,0,0,0]]
```

For a DAG, the adjacency matrix is always **upper triangular** (if nodes are in topological order).

### Edge List
A list of (source, destination) pairs:

```python
edges = [(0,1), (0,2), (1,3), (2,3)]
# or equivalently, two arrays:
src = [0, 0, 1, 2]
dst = [1, 2, 3, 3]
```

PyTorch Geometric (the library we use) represents edges as a 2 x num_edges tensor called `edge_index`:

```python
edge_index = torch.tensor([[0, 0, 1, 2],   # source nodes
                            [1, 2, 3, 3]])  # destination nodes
```

## Node Features

Each node carries information about what operation it represents. In NAS-Bench-101, there are 5 operation types:

| Index | Operation | What it does |
|-------|-----------|-------------|
| 0 | input | Entry point of the cell |
| 1 | conv1x1 | 1x1 convolution (channel mixing) |
| 2 | conv3x3 | 3x3 convolution (spatial feature extraction) |
| 3 | maxpool3x3 | 3x3 max pooling (downsampling) |
| 4 | output | Exit point of the cell |

We represent each operation as a **one-hot vector**: a vector of all zeros except for a 1 at the index of the operation type.

```python
# conv3x3 is type 2:
conv3x3_feature = [0, 0, 1, 0, 0]

# output is type 4:
output_feature = [0, 0, 0, 0, 1]
```

So each node has a 5-dimensional feature vector. The full graph has a feature matrix of shape (num_nodes, 5).

## Why Graphs, Not Just Lists?

You might wonder: why not just list the operations? "conv3x3, maxpool, conv1x1" — isn't that enough?

No, because **connectivity matters**. These two architectures use the same operations but are wired differently:

```
Architecture A:           Architecture B:
input -> conv3x3          input -> conv3x3
conv3x3 -> maxpool        conv3x3 -> conv1x1
maxpool -> conv1x1        maxpool -> conv1x1
conv1x1 -> output         input -> maxpool
                          conv1x1 -> output
```

Architecture B has a skip connection (input directly to maxpool) that A doesn't have. This structural difference affects performance. A flat list of operations can't capture this — you need the graph.

## PyTorch Geometric Data Object

In our code, each architecture is represented as a `Data` object:

```python
from torch_geometric.data import Data

# A simple 4-node architecture
data = Data(
    x=torch.tensor([           # Node features (one-hot operation types)
        [1, 0, 0, 0, 0],      # node 0: input
        [0, 0, 1, 0, 0],      # node 1: conv3x3
        [0, 1, 0, 0, 0],      # node 2: conv1x1
        [0, 0, 0, 0, 1],      # node 3: output
    ], dtype=torch.float),
    edge_index=torch.tensor([  # Edges (src, dst)
        [0, 0, 1, 2],
        [1, 2, 3, 3],
    ], dtype=torch.long),
    y=torch.tensor([0.923]),   # True accuracy of this architecture
)
```

This is the input to our GNN. The GNN processes this graph and outputs a predicted accuracy.

## Key Takeaways

1. Neural architectures are naturally represented as **directed acyclic graphs** (DAGs).
2. Nodes represent **operations** (what computation is performed).
3. Edges represent **data flow** (which operation feeds into which).
4. **Connectivity matters** — the same operations wired differently perform differently.
5. We encode operations as **one-hot vectors** (5 dimensions for NAS-Bench-101).

**Next:** [Module 3 — Graph Neural Networks from Scratch](03_graph_neural_networks.md)
