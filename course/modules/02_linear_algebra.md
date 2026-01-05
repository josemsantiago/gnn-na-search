# Module 2: Linear Algebra for Graphs

## Learning Objectives

By the end of this module, you will be able to:
- Perform matrix operations relevant to graphs
- Understand eigenvalues and eigenvectors intuitively
- Compute and interpret the graph Laplacian
- See how matrix properties reveal graph structure

---

## 2.1 Matrix Operations Review

### Matrices as Transformations

A matrix is a rectangular array of numbers that can:
1. **Store data** (like our adjacency matrix)
2. **Transform vectors** (multiply to produce new vectors)
3. **Encode relationships** (entry Aᵢⱼ relates item i to item j)

### Key Operations

#### Matrix-Vector Multiplication

When we multiply a matrix A by a vector x, we get a new vector:

```
    [a₁₁ a₁₂]   [x₁]   [a₁₁x₁ + a₁₂x₂]
    [a₂₁ a₂₂] × [x₂] = [a₂₁x₁ + a₂₂x₂]
```

**Graph interpretation**: If A is an adjacency matrix and x has a value for each node, then Ax "spreads" values along edges.

```python
import numpy as np

A = np.array([[0, 1, 1],
              [1, 0, 1],
              [1, 1, 0]])  # Triangle graph

x = np.array([1, 0, 0])    # Value "1" at node 0

result = A @ x              # Matrix-vector multiplication
print(result)               # [0, 1, 1] - value spread to neighbors
```

#### Matrix-Matrix Multiplication

```
(A × B)ᵢⱼ = Σₖ Aᵢₖ × Bₖⱼ
```

**Graph interpretation**: A² counts paths of length 2.

```python
A = np.array([[0, 1, 0],
              [0, 0, 1],
              [0, 0, 0]])  # Path: 0→1→2

A2 = A @ A
print(A2)
# [[0, 0, 1],   A2[0,2]=1 means there's a length-2 path from 0 to 2
#  [0, 0, 0],
#  [0, 0, 0]]
```

#### Transpose

The transpose Aᵀ flips rows and columns:

```
    [1 2 3]ᵀ    [1 4]
    [4 5 6]  =  [2 5]
                [3 6]
```

**Graph interpretation**: Aᵀ reverses edge directions.

---

## 2.2 Eigenvalues and Eigenvectors

### The Big Idea

Some vectors, when transformed by a matrix, only get scaled—not rotated:

```
A × v = λ × v
```

Where:
- **v** is an **eigenvector** (special direction)
- **λ** (lambda) is an **eigenvalue** (scaling factor)

### Visual Intuition

```
Most vectors change direction:        Eigenvectors only scale:
       ↗                                    ↑
      /  → A ×  = →                        |  → A × = ↑↑
     /                                     |           (longer, same direction)
```

### Computing Eigenvalues

For a 2×2 matrix, solve: det(A - λI) = 0

```
A = [4  2]
    [1  3]

det([4-λ   2 ]) = (4-λ)(3-λ) - 2×1 = 0
   ([1   3-λ])

λ² - 7λ + 10 = 0
λ = 5 or λ = 2
```

### Python Computation

```python
import numpy as np

A = np.array([[4, 2],
              [1, 3]])

eigenvalues, eigenvectors = np.linalg.eig(A)
print("Eigenvalues:", eigenvalues)      # [5. 2.]
print("Eigenvectors:\n", eigenvectors)  # Columns are eigenvectors
```

### Why Eigenvalues Matter for Graphs

Eigenvalues reveal hidden structure:

| Graph Property | Eigenvalue Connection |
|----------------|----------------------|
| Connectivity | Number of zero eigenvalues = number of components |
| Expansion | Second-smallest eigenvalue (Fiedler value) |
| Bottlenecks | Spectral gap reveals information flow |
| Symmetry | Eigenvalue multiplicity indicates symmetry |

---

## 2.3 The Degree Matrix

### Definition

The **degree matrix** D is a diagonal matrix where each entry Dᵢᵢ equals the degree of vertex i:

```
For adjacency matrix A:
Dᵢᵢ = Σⱼ Aᵢⱼ  (sum of row i)
```

### Example

```
Graph:            Adjacency A:         Degree D:
  0 --- 1         [0, 1, 1]           [2, 0, 0]
  |   / |         [1, 0, 1]           [0, 2, 0]
  |  /  |         [1, 1, 0]           [0, 0, 2]
  2 ----+
```

### Python Implementation

```python
def degree_matrix(A):
    """Compute degree matrix from adjacency matrix."""
    degrees = A.sum(axis=1)  # Sum each row
    return np.diag(degrees)  # Create diagonal matrix

A = np.array([[0, 1, 1],
              [1, 0, 1],
              [1, 1, 0]])

D = degree_matrix(A)
print(D)
# [[2 0 0]
#  [0 2 0]
#  [0 0 2]]
```

---

## 2.4 The Graph Laplacian

### Definition

The **graph Laplacian** is defined as:

```
L = D - A
```

Where D is the degree matrix and A is the adjacency matrix.

### Example

```
D - A:
[2, 0, 0]   [0, 1, 1]   [ 2, -1, -1]
[0, 2, 0] - [1, 0, 1] = [-1,  2, -1]
[0, 0, 2]   [1, 1, 0]   [-1, -1,  2]
```

### Properties of the Laplacian

1. **Row sums are zero**: Each row sums to 0
2. **Symmetric** (for undirected graphs): L = Lᵀ
3. **Positive semi-definite**: All eigenvalues ≥ 0
4. **Smallest eigenvalue is 0**: With eigenvector [1, 1, ..., 1]

### Why the Laplacian?

The Laplacian acts as a "difference operator" on graphs:

```
(Lx)ᵢ = dᵢ × xᵢ - Σⱼ∈N(i) xⱼ
      = Σⱼ∈N(i) (xᵢ - xⱼ)
```

This measures how different a node's value is from its neighbors!

### Python Implementation

```python
def graph_laplacian(A):
    """Compute graph Laplacian from adjacency matrix."""
    D = np.diag(A.sum(axis=1))
    L = D - A
    return L

A = np.array([[0, 1, 1],
              [1, 0, 1],
              [1, 1, 0]])

L = graph_laplacian(A)
print(L)
# [[ 2 -1 -1]
#  [-1  2 -1]
#  [-1 -1  2]]

# Verify row sums are zero
print(L.sum(axis=1))  # [0, 0, 0]
```

---

## 2.5 Laplacian Eigenvalues

### Computing Eigenvalues

```python
A = np.array([[0, 1, 1, 0],
              [1, 0, 1, 1],
              [1, 1, 0, 1],
              [0, 1, 1, 0]])  # 4-node graph

L = graph_laplacian(A)
eigenvalues = np.linalg.eigvalsh(L)  # eigvalsh for symmetric matrices
print(sorted(eigenvalues))  # [0.0, 2.0, 2.0, 4.0]
```

### Interpreting Eigenvalues

The eigenvalues of L, sorted ascending: 0 = λ₁ ≤ λ₂ ≤ ... ≤ λₙ

| Eigenvalue | Name | Meaning |
|------------|------|---------|
| λ₁ = 0 | Trivial eigenvalue | Always 0 for connected graphs |
| λ₂ | **Fiedler value** | Algebraic connectivity |
| λₙ | Largest eigenvalue | Maximum "energy" in graph |
| λₙ - λ₂ | **Spectral gap** | How well information spreads |

### The Fiedler Value (λ₂)

The second-smallest eigenvalue λ₂ is crucial:

- **λ₂ = 0**: Graph is disconnected
- **λ₂ > 0**: Graph is connected
- **Larger λ₂**: Better connected, information flows easily

```python
def fiedler_value(A):
    """Compute the Fiedler value (algebraic connectivity)."""
    L = graph_laplacian(A)
    eigenvalues = np.linalg.eigvalsh(L)
    eigenvalues = sorted(eigenvalues)
    return eigenvalues[1]  # Second smallest

# Path graph (less connected)
A_path = np.array([[0,1,0,0], [1,0,1,0], [0,1,0,1], [0,0,1,0]])
print(f"Path Fiedler: {fiedler_value(A_path):.3f}")  # ~0.586

# Complete graph (highly connected)
A_complete = np.array([[0,1,1,1], [1,0,1,1], [1,1,0,1], [1,1,1,0]])
print(f"Complete Fiedler: {fiedler_value(A_complete):.3f}")  # 4.0
```

---

## 2.6 Normalized Laplacian

### Definition

The **normalized Laplacian** adjusts for varying degrees:

```
L_norm = D^(-1/2) × L × D^(-1/2)
       = I - D^(-1/2) × A × D^(-1/2)
```

### Why Normalize?

- Regular Laplacian eigenvalues depend on vertex degrees
- Normalized version has eigenvalues in [0, 2]
- Better for comparing graphs of different sizes

```python
def normalized_laplacian(A):
    """Compute normalized graph Laplacian."""
    D = np.diag(A.sum(axis=1))

    # D^(-1/2) - handle zeros
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D) + 1e-10))

    L = graph_laplacian(A)
    L_norm = D_inv_sqrt @ L @ D_inv_sqrt

    return L_norm
```

---

## 2.7 Matrix Powers and Random Walks

### Powers of Adjacency Matrix

A^k counts paths of length k:
- A¹ᵢⱼ = number of length-1 paths from i to j (i.e., edges)
- A²ᵢⱼ = number of length-2 paths from i to j
- Aᵏᵢⱼ = number of length-k paths from i to j

```python
A = np.array([[0, 1, 0, 0],
              [1, 0, 1, 0],
              [0, 1, 0, 1],
              [0, 0, 1, 0]])  # Path graph

print("A^1 (edges):\n", A)
print("A^2 (2-step paths):\n", np.linalg.matrix_power(A, 2))
print("A^3 (3-step paths):\n", np.linalg.matrix_power(A, 3))
```

### Random Walk Interpretation

If we normalize rows to sum to 1, we get a transition matrix:

```
P = D^(-1) × A
```

P[i,j] = probability of walking from i to j in one step.

This connects to:
- PageRank algorithm
- Graph neural network aggregation
- Heat diffusion on graphs

---

## 2.8 Heat Kernel on Graphs

### Physical Intuition

Imagine placing heat at one node. How does it spread?

The **heat equation** on graphs:
```
∂u/∂t = -Lu
```

Solution: u(t) = e^(-tL) × u(0)

### Heat Kernel Matrix

```
H_t = e^(-tL) = exp(-t × L)
```

- **Small t**: Heat stays local
- **Large t**: Heat spreads everywhere
- **H_t[i,j]**: Amount of heat at j if started at i

```python
from scipy.linalg import expm

def heat_kernel(A, t):
    """Compute heat kernel at time t."""
    L = graph_laplacian(A)
    H = expm(-t * L)
    return H

A = np.array([[0, 1, 1],
              [1, 0, 1],
              [1, 1, 0]])

# Heat diffusion at different times
for t in [0.1, 1.0, 10.0]:
    H = heat_kernel(A, t)
    print(f"t={t}: trace={np.trace(H):.3f}")
```

### Heat Kernel Trace

The trace of the heat kernel is a graph invariant:

```
trace(H_t) = Σᵢ e^(-t×λᵢ)
```

This captures multi-scale structure and is used in our feature extraction!

---

## 2.9 Connection to GNN-NAS Project

### Where These Concepts Appear

In `gnn_nas/data/advanced_features.py`:

```python
class SpectralFeatureExtractor:
    def compute_laplacian_spectrum(self, adjacency_matrix):
        # Computes eigenvalues of graph Laplacian
        D = np.diag(degrees)
        L = D - symmetric_adj
        eigenvalues = np.linalg.eigvalsh(L)
        return eigenvalues

    def compute_fiedler_value(self, adjacency_matrix):
        # Returns λ₂ (second smallest eigenvalue)
        eigenvalues = self.compute_laplacian_spectrum(adjacency_matrix)
        return eigenvalues[1]

    def compute_heat_kernel_trace(self, adjacency_matrix, times=[0.1, 1.0, 10.0]):
        # Computes trace(e^{-tL}) at multiple time scales
        from scipy.linalg import expm
        L = graph_laplacian(adjacency_matrix)
        traces = [np.trace(expm(-t * L)) for t in times]
        return traces
```

### Why These Features?

| Feature | What It Captures | Why It Matters |
|---------|------------------|----------------|
| Fiedler value | Connectivity strength | Gradient flow efficiency |
| Spectral gap | Information spreading | Training dynamics |
| Heat kernel | Multi-scale structure | Architecture complexity |

---

## 2.10 Summary

### Key Formulas

| Concept | Formula | Meaning |
|---------|---------|---------|
| Degree matrix | Dᵢᵢ = Σⱼ Aᵢⱼ | Diagonal of degrees |
| Laplacian | L = D - A | Difference operator |
| Eigenvalue equation | Av = λv | Special directions |
| Fiedler value | λ₂(L) | Algebraic connectivity |
| Heat kernel | Hₜ = e^(-tL) | Heat diffusion |

### Key Insights

1. **Matrices encode graphs**: Adjacency, degree, Laplacian
2. **Eigenvalues reveal structure**: Connectivity, expansion, bottlenecks
3. **Laplacian is central**: Foundation of spectral graph theory
4. **Heat kernel captures scale**: Local to global structure

---

## Exercises

### Exercise 2.1: Laplacian Computation
Compute the Laplacian for this graph:
```
    0 --- 1
    |     |
    3 --- 2
```

### Exercise 2.2: Eigenvalue Analysis
For the Laplacian from Exercise 2.1:
1. Verify all eigenvalues are ≥ 0
2. Find the Fiedler value
3. Is the graph connected?

### Exercise 2.3: Path Counting
For adjacency matrix:
```
A = [[0, 1, 0],
     [0, 0, 1],
     [0, 0, 0]]
```
Compute A² and A³. What do they tell you about paths?

### Exercise 2.4: Heat Kernel
Compute the heat kernel trace at t=1 for a triangle graph.

---

## Next Module

[Module 3: Neural Networks Basics →](03_neural_networks.md)

Next, we'll learn how neural networks learn from data—the foundation for Graph Neural Networks.
