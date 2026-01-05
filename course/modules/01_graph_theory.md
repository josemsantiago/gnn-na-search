# Module 1: Graph Theory Fundamentals

## Learning Objectives

By the end of this module, you will be able to:
- Define graphs and their components mathematically
- Represent graphs using adjacency matrices
- Understand directed acyclic graphs (DAGs)
- Compute basic graph properties
- See how neural architectures become graphs

---

## 1.1 What Is a Graph?

### Intuitive Definition

A **graph** is a way to represent relationships between objects. Think of:
- A social network: people (objects) connected by friendships (relationships)
- A road map: cities (objects) connected by roads (relationships)
- A neural network: operations (objects) connected by data flow (relationships)

### Formal Definition

A graph G is defined as:

```
G = (V, E)
```

Where:
- **V** = {v₁, v₂, ..., vₙ} is a set of **vertices** (also called nodes)
- **E** ⊆ V × V is a set of **edges** (connections between vertices)

### Example 1.1: A Simple Graph

```
Vertices: V = {A, B, C, D}
Edges: E = {(A,B), (A,C), (B,C), (C,D)}

Visual representation:

    A --- B
    |   /
    |  /
    C --- D
```

**Exercise 1.1**: How many vertices and edges does this graph have?

<details>
<summary>Answer</summary>
4 vertices, 4 edges
</details>

---

## 1.2 Types of Graphs

### Undirected Graphs

Edges have no direction—if A connects to B, then B connects to A.

```
A --- B    means both (A,B) and (B,A) exist
```

**Real-world example**: Facebook friendships (if you're my friend, I'm your friend)

### Directed Graphs (Digraphs)

Edges have direction—an edge from A to B doesn't imply an edge from B to A.

```
A --→ B    means only (A,B) exists, not (B,A)
```

**Real-world example**: Twitter follows (I can follow you without you following me)

### Visual Comparison

```
Undirected:          Directed:
    A --- B              A --→ B
    |   /                |   ↗
    |  /                 ↓  /
    C --- D              C --→ D
```

---

## 1.3 The Adjacency Matrix

### Why Matrices?

Computers work efficiently with numbers in arrays. We convert graphs to matrices to:
1. Store graphs in memory
2. Perform computations (we'll use matrix operations extensively)
3. Feed graphs into neural networks

### Definition

The **adjacency matrix** A of a graph G with n vertices is an n × n matrix where:

```
A[i][j] = 1 if there is an edge from vertex i to vertex j
A[i][j] = 0 otherwise
```

### Example 1.2: Building an Adjacency Matrix

For the directed graph:
```
    0 --→ 1
    |     |
    ↓     ↓
    2 --→ 3
```

Step-by-step construction:
1. List vertices: {0, 1, 2, 3}
2. For each pair (i,j), check if edge exists:
   - 0→1: Yes → A[0][1] = 1
   - 0→2: Yes → A[0][2] = 1
   - 1→3: Yes → A[1][3] = 1
   - 2→3: Yes → A[2][3] = 1
   - All others: No → 0

Result:
```
        To:
        0  1  2  3
From: 0 [0, 1, 1, 0]
      1 [0, 0, 0, 1]
      2 [0, 0, 0, 1]
      3 [0, 0, 0, 0]
```

### Properties of Adjacency Matrices

| Property | Undirected Graph | Directed Graph |
|----------|------------------|----------------|
| Symmetry | A = Aᵀ (symmetric) | A ≠ Aᵀ (usually) |
| Diagonal | Usually 0 (no self-loops) | Usually 0 |
| Row sum | Degree of vertex | Out-degree |
| Column sum | Degree of vertex | In-degree |

### Python Implementation

```python
import numpy as np

def create_adjacency_matrix(num_vertices, edges):
    """
    Create adjacency matrix from edge list.

    Args:
        num_vertices: Number of vertices (n)
        edges: List of (from, to) tuples

    Returns:
        n x n numpy array
    """
    A = np.zeros((num_vertices, num_vertices), dtype=int)
    for (i, j) in edges:
        A[i][j] = 1
    return A

# Example usage
edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
A = create_adjacency_matrix(4, edges)
print(A)
# Output:
# [[0 1 1 0]
#  [0 0 0 1]
#  [0 0 0 1]
#  [0 0 0 0]]
```

---

## 1.4 Directed Acyclic Graphs (DAGs)

### Why DAGs Matter

Neural network architectures are DAGs because:
1. Data flows in one direction (input → output)
2. No cycles (you can't feed output back as input in a feedforward network)

### Definition

A **Directed Acyclic Graph (DAG)** is a directed graph with no cycles.

**Cycle**: A path that starts and ends at the same vertex.

```
Has cycle (NOT a DAG):     No cycle (IS a DAG):
    A --→ B                     A --→ B
    ↑     |                     |     |
    |     ↓                     ↓     ↓
    D ←-- C                     C --→ D
```

### Topological Ordering

A key property of DAGs: vertices can be arranged in a line such that all edges point forward.

```
DAG:                    Topological Order:
    A --→ B --→ D           A → B → C → D
    |     ↑
    ↓     |
    C ----+

Linear arrangement: A, C, B, D (all edges point left-to-right)
```

### Checking for DAGs

A directed graph is a DAG if and only if it has a topological ordering.

**Algorithm** (Kahn's Algorithm):
1. Find vertices with no incoming edges
2. Remove them (and their outgoing edges)
3. Repeat until graph is empty (DAG) or stuck (has cycle)

```python
def is_dag(adjacency_matrix):
    """Check if a directed graph is a DAG using Kahn's algorithm."""
    n = adjacency_matrix.shape[0]
    in_degree = adjacency_matrix.sum(axis=0)  # Count incoming edges

    # Start with vertices that have no incoming edges
    queue = [i for i in range(n) if in_degree[i] == 0]
    visited = 0

    while queue:
        node = queue.pop(0)
        visited += 1

        # "Remove" outgoing edges by decrementing in-degrees
        for neighbor in range(n):
            if adjacency_matrix[node][neighbor] == 1:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

    return visited == n  # True if we visited all vertices
```

---

## 1.5 Graph Properties and Metrics

### Degree

The **degree** of a vertex is the number of edges connected to it.

For directed graphs:
- **In-degree**: Number of incoming edges
- **Out-degree**: Number of outgoing edges

```python
def compute_degrees(adjacency_matrix):
    """Compute in-degree and out-degree for each vertex."""
    out_degree = adjacency_matrix.sum(axis=1)  # Sum across rows
    in_degree = adjacency_matrix.sum(axis=0)   # Sum across columns
    return in_degree, out_degree
```

### Paths

A **path** from vertex u to vertex v is a sequence of edges connecting them.

**Path length**: Number of edges in the path.

```
Graph: A --→ B --→ C --→ D

Path from A to D: A → B → C → D
Path length: 3
```

### Connected Components

A **connected component** is a maximal set of vertices where every pair is connected by some path.

```
Graph with 2 components:

Component 1:    Component 2:
    A --- B         D
    |              / \
    C             E   F
```

### Depth in DAGs

For DAGs, we can compute the **depth** of each vertex: the length of the longest path from any source vertex.

```python
def compute_depths(adjacency_matrix):
    """Compute depth of each vertex in a DAG."""
    n = adjacency_matrix.shape[0]
    depths = np.zeros(n)
    in_degree = adjacency_matrix.sum(axis=0).astype(int)

    # Process in topological order
    queue = [i for i in range(n) if in_degree[i] == 0]

    while queue:
        node = queue.pop(0)
        for neighbor in range(n):
            if adjacency_matrix[node][neighbor] == 1:
                depths[neighbor] = max(depths[neighbor], depths[node] + 1)
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

    return depths
```

---

## 1.6 Neural Architectures as Graphs

### The Key Insight

A neural network architecture can be represented as a DAG where:
- **Vertices** = Operations (convolution, pooling, etc.)
- **Edges** = Data flow (output of one op feeds into another)

### Example: NAS-Bench-101 Architecture

In NAS-Bench-101 (the dataset we use), architectures have:
- 7 vertices maximum
- First vertex is always "input"
- Last vertex is always "output"
- Middle vertices are operations: conv1x1, conv3x3, maxpool3x3

```
Example architecture:

    INPUT(0)
      |  \
      |   \
    CONV3x3(1)  CONV1x1(2)
      |     \    /
      |      \  /
    MAXPOOL(3)
         |
      OUTPUT(4)

Adjacency matrix:
        0  1  2  3  4
    0 [ 0, 1, 1, 0, 0 ]  input → conv3x3, conv1x1
    1 [ 0, 0, 0, 1, 0 ]  conv3x3 → maxpool
    2 [ 0, 0, 0, 1, 0 ]  conv1x1 → maxpool
    3 [ 0, 0, 0, 0, 1 ]  maxpool → output
    4 [ 0, 0, 0, 0, 0 ]  output (no outgoing)

Operations: ['input', 'conv3x3-bn-relu', 'conv1x1-bn-relu', 'maxpool3x3', 'output']
```

### Why This Representation?

1. **Uniform format**: All architectures become matrices of similar structure
2. **Learnable**: GNNs can process these graph representations
3. **Complete**: Captures both structure (edges) and operations (node labels)

### From Code: graph_converter.py

In our project, the `ArchitectureGraph` class performs this conversion:

```python
# Simplified from gnn_nas/data/graph_converter.py
class ArchitectureGraph:
    OPERATIONS = ['input', 'conv1x1-bn-relu', 'conv3x3-bn-relu',
                  'maxpool3x3', 'output']

    def __init__(self, adjacency_matrix, operations):
        self.adjacency_matrix = adjacency_matrix
        self.operations = operations

        # Validate DAG properties
        assert operations[0] == 'input'
        assert operations[-1] == 'output'
```

---

## 1.7 Node Features

### Beyond Structure

The adjacency matrix captures structure, but we also need **features** for each node:

| Feature Type | What It Captures | Example |
|--------------|------------------|---------|
| Operation encoding | What operation this node performs | [0,1,0,0,0] for conv1x1 |
| Position | Where in the DAG this node sits | Depth = 2 |
| Connectivity | How connected this node is | In-degree = 2, out-degree = 1 |

### One-Hot Encoding

We represent categorical data (like operation type) using **one-hot encoding**:

```
Operations: ['input', 'conv1x1', 'conv3x3', 'maxpool', 'output']

'input'   → [1, 0, 0, 0, 0]
'conv1x1' → [0, 1, 0, 0, 0]
'conv3x3' → [0, 0, 1, 0, 0]
'maxpool' → [0, 0, 0, 1, 0]
'output'  → [0, 0, 0, 0, 1]
```

### Complete Node Feature Vector

In our project, each node has an 11-dimensional feature vector:

```
[op_1, op_2, op_3, op_4, op_5, depth, in_deg, out_deg, paths_in, paths_out, paths_through]
 ←── one-hot (5 dims) ──→   ←─── structural features (6 dims) ───→
```

---

## 1.8 Summary

### Key Concepts

| Concept | Definition | Use in Project |
|---------|------------|----------------|
| Graph G = (V, E) | Vertices + Edges | Architecture representation |
| Adjacency Matrix | n×n matrix encoding edges | Input to GNN |
| DAG | Directed graph with no cycles | Neural architectures |
| Topological Order | Linear ordering respecting edges | Computing depths |
| Node Features | Properties of each vertex | GNN input features |

### Connection to GNN-NAS

```
Architecture → Graph → Adjacency Matrix → GNN → Performance Prediction
                         + Node Features
```

---

## Exercises

### Exercise 1.2: Adjacency Matrix
Given this graph, write its adjacency matrix:
```
    0 --→ 1 --→ 3
    |     ↑
    ↓     |
    2 ----+
```

### Exercise 1.3: Is It a DAG?
Determine if this graph is a DAG. If not, identify the cycle:
```
    A --→ B --→ C
    ↑           |
    └───────────┘
```

### Exercise 1.4: Compute Depths
For this DAG, compute the depth of each vertex:
```
    0 --→ 1 --→ 3
    |           ↑
    ↓           |
    2 ──────────+
```

### Exercise 1.5: Node Features
For a 5-node architecture with operations [input, conv3x3, conv1x1, maxpool, output], write the one-hot encoding for each node.

---

## Next Module

[Module 2: Linear Algebra for Graphs →](02_linear_algebra.md)

In the next module, we'll learn how to extract powerful information from graphs using matrix operations—the foundation for spectral graph theory.
