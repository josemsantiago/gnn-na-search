# Module 6: Topological Data Analysis

## Learning Objectives

By the end of this module, you will be able to:
- Understand topology as the study of "shape"
- Compute Betti numbers and interpret their meaning
- Explain persistent homology intuitively
- Apply TDA to neural architecture analysis
- Connect topological features to architecture performance

---

## 6.1 What is Topology?

### The Rubber Sheet Metaphor

Topology studies properties that don't change under continuous deformation:

```
These are topologically EQUIVALENT (same "shape"):
  ○        ◇         □
Circle   Diamond   Square

These are topologically DIFFERENT:
  ○        ◎         8
Disk    Annulus   Figure-8
(0 holes) (1 hole)  (2 holes)
```

### Why Topology for Graphs?

Neural architectures are graphs. Their "shape" affects:
- **Information flow** (how gradients propagate)
- **Expressiveness** (what functions can be computed)
- **Trainability** (how easy to optimize)

```
Architecture A:          Architecture B:
○──→○──→○──→○           ○──→○──→○──→○
(no skip connections)    │     ↑
                         └─────┘
                        (skip connection = "loop")
```

---

## 6.2 Simplicial Complexes

### Building Blocks

Topology works with **simplices**:

```
0-simplex: Point      •
1-simplex: Edge       •───•
2-simplex: Triangle   •───•
                       \ /
                        •
3-simplex: Tetrahedron (3D solid)
```

### From Graph to Simplicial Complex

A graph naturally forms a 1-dimensional simplicial complex:
- **0-simplices**: Nodes
- **1-simplices**: Edges

For higher-order structure, we can add **cliques as simplices**:

```
Graph:              Simplicial Complex:
   A───B                A───B
   │ × │     →          │ ◀│   (filled triangle = 2-simplex)
   C───D                C───D
```

### Python: Building Complexes

```python
import numpy as np

def graph_to_simplicial_complex(adjacency_matrix):
    """
    Convert adjacency matrix to simplicial complex.
    Returns lists of simplices by dimension.
    """
    n = adjacency_matrix.shape[0]

    # 0-simplices (vertices)
    vertices = list(range(n))

    # 1-simplices (edges)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if adjacency_matrix[i, j] > 0 or adjacency_matrix[j, i] > 0:
                edges.append((i, j))

    # 2-simplices (triangles)
    triangles = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                # Check if i-j-k form a clique
                has_ij = adjacency_matrix[i, j] or adjacency_matrix[j, i]
                has_jk = adjacency_matrix[j, k] or adjacency_matrix[k, j]
                has_ik = adjacency_matrix[i, k] or adjacency_matrix[k, i]
                if has_ij and has_jk and has_ik:
                    triangles.append((i, j, k))

    return {0: vertices, 1: edges, 2: triangles}

# Example
A = np.array([
    [0, 1, 1, 0],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [0, 1, 1, 0]
])

complex_data = graph_to_simplicial_complex(A)
print(f"Vertices: {complex_data[0]}")
print(f"Edges: {complex_data[1]}")
print(f"Triangles: {complex_data[2]}")
```

---

## 6.3 Betti Numbers

### Intuition

**Betti numbers** count topological features:

| Betti Number | Counts | Example |
|--------------|--------|---------|
| β₀ | Connected components | Islands |
| β₁ | 1D holes (loops) | Tunnels |
| β₂ | 2D holes (voids) | Cavities |

```
β₀ = 1        β₀ = 2         β₀ = 1
β₁ = 0        β₁ = 0         β₁ = 1
  ●───●       ●───●  ●───●    ●───●
  │   │                       │   │
  ●───●                       ●───●
 (square)    (two separate)   (square with
                               hole in middle)
```

### Computing Betti Numbers

Using the **boundary matrix** approach:

```python
def compute_betti_numbers(simplicial_complex, max_dim=2):
    """
    Compute Betti numbers using boundary matrices.

    β_k = dim(ker(∂_k)) - dim(im(∂_{k+1}))
        = (k-cycles) - (k-boundaries)
    """
    betti = []

    for k in range(max_dim + 1):
        if k == 0:
            # β₀ = connected components
            # Simple: use graph connectivity
            n_components = count_connected_components(simplicial_complex)
            betti.append(n_components)
        else:
            # Higher Betti numbers require boundary matrix computation
            boundary_k = build_boundary_matrix(simplicial_complex, k)
            boundary_k1 = build_boundary_matrix(simplicial_complex, k + 1)

            # β_k = nullity(∂_k) - rank(∂_{k+1})
            nullity_k = boundary_k.shape[1] - np.linalg.matrix_rank(boundary_k)
            rank_k1 = np.linalg.matrix_rank(boundary_k1) if boundary_k1.size > 0 else 0

            betti.append(max(0, nullity_k - rank_k1))

    return np.array(betti)


def count_connected_components(simplicial_complex):
    """Count connected components via BFS/DFS."""
    vertices = simplicial_complex[0]
    edges = simplicial_complex[1]

    # Build adjacency
    adj = {v: set() for v in vertices}
    for (u, v) in edges:
        adj[u].add(v)
        adj[v].add(u)

    # BFS to count components
    visited = set()
    components = 0

    for start in vertices:
        if start not in visited:
            components += 1
            queue = [start]
            while queue:
                node = queue.pop(0)
                if node not in visited:
                    visited.add(node)
                    queue.extend(adj[node] - visited)

    return components
```

### Betti Numbers for Architectures

```python
from gnn_nas.data.advanced_features import TopologicalFeatureExtractor

extractor = TopologicalFeatureExtractor()

# Simple path (no loops)
path_adj = np.array([
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [0, 0, 0, 0]
])
betti_path = extractor.compute_betti_numbers(path_adj)
print(f"Path: β₀={betti_path[0]}, β₁={betti_path[1]}")
# Expected: β₀=1 (connected), β₁=0 (no loops)

# Architecture with skip connection (has a cycle)
skip_adj = np.array([
    [0, 1, 1, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [0, 0, 0, 0]
])
betti_skip = extractor.compute_betti_numbers(skip_adj)
print(f"Skip: β₀={betti_skip[0]}, β₁={betti_skip[1]}")
# Expected: β₀=1, β₁=1 (one loop from skip)
```

### Euler Characteristic

A single number summarizing topology:

```
χ = β₀ - β₁ + β₂ - β₃ + ...
  = Σ (-1)^k β_k
```

Also computable directly:
```
χ = V - E + F
```
(Vertices - Edges + Faces)

```python
def euler_characteristic(betti_numbers):
    """Compute Euler characteristic from Betti numbers."""
    return sum((-1)**k * b for k, b in enumerate(betti_numbers))

# Example
betti = np.array([1, 2, 0])  # 1 component, 2 loops, 0 voids
chi = euler_characteristic(betti)
print(f"Euler characteristic: {chi}")  # 1 - 2 + 0 = -1
```

---

## 6.4 Persistent Homology

### The Problem with Betti Numbers

Betti numbers are **scale-independent**. But real data has scale:

```
At small scale:        At large scale:
●   ●   ●             ●───●───●
●   ●   ●             │   │   │
(many components)     (one component)
```

### Persistence: Birth and Death

Track how topological features appear and disappear across scales:

```
Scale:  0    0.5    1.0    1.5    2.0
        ●    ●      ●───●  ●───●  ●───●
        ●    ●───●  │   │  │   │  │ × │
        ●    ●      ●───●  ●───●  ●───●

β₀:     3     2      1      1      1
β₁:     0     0      1      1      2
```

Features that **persist** across many scales are "real", others are noise.

### Persistence Diagram

Plot (birth, death) for each feature:

```
Death
  │
  │     ×     (dies late = important)
  │   ×
  │ ×         (dies early = noise)
  │×
  └────────── Birth
```

### Computing Persistent Homology

```python
# Using gudhi library (optional dependency)
try:
    import gudhi
    HAS_GUDHI = True
except ImportError:
    HAS_GUDHI = False


def compute_persistence(adjacency_matrix):
    """
    Compute persistent homology of graph.
    Uses distance-based filtration.
    """
    if not HAS_GUDHI:
        # Fallback: return simple statistics
        return simple_persistence_stats(adjacency_matrix)

    n = adjacency_matrix.shape[0]

    # Convert to distance matrix (1/weight or path length)
    # For unweighted graphs, use shortest path distance
    distance_matrix = compute_graph_distances(adjacency_matrix)

    # Build Rips complex
    rips = gudhi.RipsComplex(distance_matrix=distance_matrix)
    simplex_tree = rips.create_simplex_tree(max_dimension=2)

    # Compute persistence
    simplex_tree.compute_persistence()
    persistence = simplex_tree.persistence()

    return persistence


def persistence_statistics(persistence_pairs):
    """Extract statistics from persistence diagram."""
    lifetimes = []
    for dim, (birth, death) in persistence_pairs:
        if death != float('inf'):
            lifetimes.append(death - birth)

    if not lifetimes:
        return np.zeros(6)

    lifetimes = np.array(lifetimes)
    return np.array([
        len(lifetimes),       # Number of features
        lifetimes.mean(),     # Mean lifetime
        lifetimes.std(),      # Std of lifetimes
        lifetimes.max(),      # Max lifetime (most persistent)
        lifetimes.sum(),      # Total persistence
        np.median(lifetimes)  # Median lifetime
    ])
```

### Simplified Approach (Our Project)

For architecture graphs, we use a simplified filtration:

```python
def compute_persistence_statistics(self, adjacency_matrix):
    """
    Compute persistence-like statistics for architecture DAG.
    Uses edge-based filtration on the undirected version.
    """
    n = adjacency_matrix.shape[0]
    if n == 0:
        return np.zeros(6)

    # Make symmetric
    symmetric = adjacency_matrix + adjacency_matrix.T
    symmetric = (symmetric > 0).astype(float)

    # Compute edge weights as "distances"
    # (inverse of importance in the architecture)
    edge_weights = []
    edges = []

    for i in range(n):
        for j in range(i + 1, n):
            if symmetric[i, j] > 0:
                # Weight by position (later edges = less important)
                weight = (i + j) / (2 * n)
                edge_weights.append(weight)
                edges.append((i, j, weight))

    if not edges:
        return np.zeros(6)

    # Sort edges by weight (filtration order)
    edges.sort(key=lambda x: x[2])

    # Track component merging (β₀ persistence)
    uf = UnionFind(n)
    birth_times = {i: 0.0 for i in range(n)}  # All vertices born at 0
    death_times = []

    for u, v, weight in edges:
        if uf.find(u) != uf.find(v):
            # Merging two components - one "dies"
            death_times.append(weight)
            uf.union(u, v)

    # Compute statistics
    if death_times:
        lifetimes = np.array(death_times)
        return np.array([
            len(lifetimes),
            lifetimes.mean(),
            lifetimes.std() if len(lifetimes) > 1 else 0,
            lifetimes.max(),
            lifetimes.sum(),
            np.median(lifetimes)
        ])
    else:
        return np.zeros(6)
```

---

## 6.5 TDA for Architecture Analysis

### What Topology Reveals

| Feature | Interpretation for Architectures |
|---------|----------------------------------|
| β₀ = 1 | Architecture is connected (valid) |
| β₁ > 0 | Has skip connections (residual paths) |
| High persistence | Strong architectural patterns |
| Euler χ | Overall structural complexity |

### Example Analysis

```python
def analyze_architecture_topology(matrix, ops):
    """Complete topological analysis of an architecture."""
    extractor = TopologicalFeatureExtractor()

    print("=== Topological Analysis ===")
    print(f"Architecture: {ops}")
    print(f"Adjacency:\n{matrix}")

    # Betti numbers
    betti = extractor.compute_betti_numbers(matrix)
    print(f"\nBetti numbers:")
    print(f"  β₀ = {betti[0]} (connected components)")
    print(f"  β₁ = {betti[1]} (loops/skip connections)")
    print(f"  β₂ = {betti[2]} (voids)")

    # Euler characteristic
    euler = extractor.compute_euler_characteristic(matrix)
    print(f"\nEuler characteristic: χ = {euler}")

    # Persistence
    persistence_stats = extractor.compute_persistence_statistics(matrix)
    print(f"\nPersistence statistics:")
    print(f"  Num features: {persistence_stats[0]:.0f}")
    print(f"  Mean lifetime: {persistence_stats[1]:.3f}")
    print(f"  Max lifetime: {persistence_stats[3]:.3f}")

    return extractor.extract_all_features(matrix)


# Example: ResNet-like vs Plain architecture
plain = np.array([
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0]
])
plain_ops = ['input', 'conv', 'conv', 'conv', 'output']

resnet = np.array([
    [0, 1, 0, 1, 0],  # input connects to conv1 and conv3 (skip)
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0]
])
resnet_ops = ['input', 'conv', 'conv', 'conv', 'output']

print("Plain architecture:")
plain_features = analyze_architecture_topology(plain, plain_ops)

print("\n" + "="*50 + "\n")

print("ResNet-like architecture:")
resnet_features = analyze_architecture_topology(resnet, resnet_ops)
```

### Correlation with Performance

Research shows:

```
Architectures with β₁ > 0 (skip connections):
  - Better gradient flow
  - Easier to train deep networks
  - Higher average accuracy

Architectures with high persistence:
  - More robust features
  - Better generalization
```

---

## 6.6 Implementation in Our Project

### TopologicalFeatureExtractor

From `gnn_nas/data/advanced_features.py`:

```python
class TopologicalFeatureExtractor:
    """Extract topological features from architecture graphs."""

    def compute_betti_numbers(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute Betti numbers β₀, β₁, β₂.

        Returns:
            Array of shape (3,) containing [β₀, β₁, β₂]
        """
        # Make undirected for topological analysis
        symmetric = adjacency_matrix + adjacency_matrix.T
        symmetric = (symmetric > 0).astype(float)

        n = symmetric.shape[0]
        complex_data = self._build_simplicial_complex(symmetric)

        # β₀: Connected components
        beta_0 = self._count_components(symmetric)

        # β₁: Cycles (using Euler characteristic)
        # χ = V - E + F, so β₁ = E - V + β₀ (for connected graph)
        num_edges = len(complex_data['edges'])
        num_triangles = len(complex_data['triangles'])

        # For simplicial complex: χ = β₀ - β₁ + β₂
        # Also: χ = V - E + T for 2-complex
        chi = n - num_edges + num_triangles
        beta_1 = beta_0 - chi  # Rearranging

        # β₂: Approximate as 0 for DAGs (no 3D voids)
        beta_2 = 0

        return np.array([beta_0, max(0, beta_1), beta_2])

    def extract_all_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Extract complete topological feature vector.

        Returns:
            12-dimensional feature vector:
            - Betti numbers (3)
            - Euler characteristic (1)
            - Persistence statistics (6)
            - Graph density (1)
            - Average clustering (1)
        """
        betti = self.compute_betti_numbers(adjacency_matrix)
        euler = self.compute_euler_characteristic(adjacency_matrix)
        persistence = self.compute_persistence_statistics(adjacency_matrix)

        # Additional graph features
        n = adjacency_matrix.shape[0]
        num_edges = adjacency_matrix.sum()
        max_edges = n * (n - 1)
        density = num_edges / max_edges if max_edges > 0 else 0

        clustering = self._compute_clustering(adjacency_matrix)

        return np.concatenate([
            betti,
            [euler],
            persistence,
            [density],
            [clustering]
        ])
```

### Feature Dimensions

| Feature Category | Dimension | Features |
|-----------------|-----------|----------|
| Betti numbers | 3 | β₀, β₁, β₂ |
| Euler characteristic | 1 | χ |
| Persistence stats | 6 | count, mean, std, max, sum, median |
| Graph properties | 2 | density, clustering |
| **Total** | **12** | |

---

## 6.7 Summary

### Key Concepts

| Concept | Description |
|---------|-------------|
| Topology | Study of shape under deformation |
| Simplicial complex | Building blocks (points, edges, triangles) |
| Betti numbers | Count holes at each dimension |
| Persistence | Track features across scales |
| Euler characteristic | Single topological invariant |

### Key Formulas

| Formula | Meaning |
|---------|---------|
| β₀ = # components | Connectedness |
| β₁ = # loops | Skip connections |
| χ = V - E + F | Euler characteristic |
| χ = Σ(-1)^k β_k | Alternative formula |

### Why TDA for NAS?

```
Topology captures:
├── Skip connections (β₁ > 0)
├── Connectivity (β₀ = 1 for valid)
├── Structural complexity (χ)
└── Pattern persistence

These correlate with:
├── Gradient flow
├── Trainability
├── Expressiveness
└── Final accuracy
```

---

## Exercises

### Exercise 6.1: Compute Betti Numbers
For the graph below, compute β₀ and β₁:
```
A ── B
│ ╲  │
│  ╲ │
C ── D
```

### Exercise 6.2: Euler Characteristic
A graph has 5 vertices, 7 edges, and 3 triangular faces. What is χ?

### Exercise 6.3: Compare Architectures
Compute topological features for 5 different NAS-Bench-101 architectures. Do they correlate with accuracy?

### Exercise 6.4: Persistence Analysis
Implement a simple persistence diagram for a path graph vs a cycle graph.

---

## Next Module

[Module 7: Spectral Graph Theory →](07_spectral_graph_theory.md)

Next, we explore eigenvalues and their deep connection to graph structure!
