# Module 7: Spectral Graph Theory

## Learning Objectives

By the end of this module, you will be able to:
- Understand the graph Laplacian and its properties
- Interpret eigenvalues as structural information
- Compute and use the Fiedler value
- Apply heat kernel methods to graphs
- Connect spectral features to architecture performance

---

## 7.1 From Laplacian to Spectrum

### Recall: The Graph Laplacian

From Module 2, we defined:

```
L = D - A
```

Where D is the degree matrix and A is the adjacency matrix.

### The Spectrum

The **spectrum** of a graph is the set of eigenvalues of its Laplacian:

```
Lv = λv

For n-node graph: λ₁ ≤ λ₂ ≤ ... ≤ λₙ
```

### Properties

1. **λ₁ = 0 always** (eigenvector: all-ones vector)
2. **λ₂ = 0 iff disconnected**
3. **All λᵢ ≥ 0** (positive semi-definite)
4. **Multiplicity of 0 = number of components**

```python
import numpy as np

def compute_laplacian_spectrum(adjacency_matrix):
    """Compute Laplacian eigenvalues."""
    # Make symmetric for undirected analysis
    symmetric = adjacency_matrix + adjacency_matrix.T
    symmetric = (symmetric > 0).astype(float)

    # Degree matrix
    degrees = symmetric.sum(axis=1)
    D = np.diag(degrees)

    # Laplacian
    L = D - symmetric

    # Eigenvalues (sorted)
    eigenvalues = np.linalg.eigvalsh(L)  # eigvalsh for symmetric matrices

    return np.sort(eigenvalues)

# Example: Triangle graph
A = np.array([
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0]
])

spectrum = compute_laplacian_spectrum(A)
print(f"Spectrum: {spectrum}")  # [0, 3, 3]
```

---

## 7.2 The Fiedler Value

### Definition

The **Fiedler value** (algebraic connectivity) is the second-smallest eigenvalue:

```
λ₂ = Fiedler value
```

Named after Miroslav Fiedler who studied its properties.

### What It Measures

λ₂ quantifies **how well-connected** the graph is:

```
λ₂ = 0:    Disconnected (at least 2 components)
λ₂ small:  Poorly connected (bottleneck exists)
λ₂ large:  Highly connected (information flows easily)
```

### Visual Intuition

```
Low Fiedler (≈ 0.2):           High Fiedler (= n):
   ●───●                         ●───●
   │   │                         │ × │
   ●───●─────●───●               ●───●
         ↑                      (complete graph)
    bottleneck
```

### Computation

```python
def compute_fiedler_value(adjacency_matrix):
    """Compute the Fiedler value (algebraic connectivity)."""
    spectrum = compute_laplacian_spectrum(adjacency_matrix)

    # Second smallest eigenvalue
    # (first is always 0 for connected graphs)
    if len(spectrum) < 2:
        return 0.0

    # Handle numerical precision
    sorted_spectrum = np.sort(spectrum)
    fiedler = sorted_spectrum[1]

    return max(0.0, fiedler)  # Ensure non-negative

# Examples
path_graph = np.array([
    [0, 1, 0, 0],
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [0, 0, 1, 0]
])

complete_graph = np.array([
    [0, 1, 1, 1],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [1, 1, 1, 0]
])

print(f"Path graph Fiedler: {compute_fiedler_value(path_graph):.4f}")      # ~0.586
print(f"Complete graph Fiedler: {compute_fiedler_value(complete_graph):.4f}")  # 4.0
```

### Fiedler Value for Architectures

For neural architectures:

| Fiedler Value | Architecture Property | Training Implication |
|---------------|----------------------|---------------------|
| Low (< 1) | Bottleneck exists | Gradient issues |
| Medium (1-3) | Balanced connectivity | Normal training |
| High (> 3) | Dense connections | Fast convergence |

---

## 7.3 Spectral Gap

### Definition

The **spectral gap** is the difference between the two smallest positive eigenvalues:

```
Spectral gap = λ₂ - λ₁ = λ₂  (since λ₁ = 0)
```

Or sometimes defined as:

```
Spectral gap = λₙ - λ₂
```

### Why It Matters

The spectral gap controls:

1. **Mixing time** of random walks
2. **Convergence** of message passing
3. **Expansion** properties

```python
def compute_spectral_gap(adjacency_matrix):
    """Compute spectral gap (λₙ - λ₂)."""
    spectrum = compute_laplacian_spectrum(adjacency_matrix)

    if len(spectrum) < 2:
        return 0.0

    lambda_2 = spectrum[1] if spectrum[1] > 1e-10 else spectrum[min(2, len(spectrum)-1)]
    lambda_n = spectrum[-1]

    return lambda_n - lambda_2
```

### Connection to GNN Over-Smoothing

```
Large spectral gap:
  → Features mix quickly
  → Fewer layers needed
  → Less over-smoothing risk

Small spectral gap:
  → Features mix slowly
  → Need more layers
  → Risk of over-smoothing if too deep
```

---

## 7.4 Heat Kernel on Graphs

### Physical Intuition

Imagine placing "heat" at one node. The heat equation describes how it spreads:

```
∂u/∂t = -Lu

Solution: u(t) = e^{-tL} u(0)
```

### Heat Kernel Matrix

```
Hₜ = e^{-tL} = exp(-t × L)
```

Properties:
- **Hₜ[i,j]**: Heat at node j if started at node i
- **Small t**: Heat stays local
- **Large t**: Heat spreads everywhere (approaches uniform)

```python
from scipy.linalg import expm

def compute_heat_kernel(adjacency_matrix, t):
    """Compute heat kernel matrix at time t."""
    # Laplacian
    symmetric = adjacency_matrix + adjacency_matrix.T
    symmetric = (symmetric > 0).astype(float)
    degrees = symmetric.sum(axis=1)
    L = np.diag(degrees) - symmetric

    # Heat kernel: exp(-tL)
    H = expm(-t * L)

    return H

# Example
A = np.array([
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0]
])  # Path: 0-1-2

for t in [0.1, 1.0, 10.0]:
    H = compute_heat_kernel(A, t)
    print(f"\nt = {t}:")
    print(f"Heat at node 0 if started at 0: {H[0,0]:.4f}")
    print(f"Heat at node 2 if started at 0: {H[0,2]:.4f}")
```

### Heat Kernel Trace

The **trace** of the heat kernel is a graph invariant:

```
trace(Hₜ) = Σᵢ Hₜ[i,i] = Σᵢ e^{-tλᵢ}
```

This captures multi-scale structure:

```python
def compute_heat_kernel_trace(adjacency_matrix, times=[0.1, 1.0, 10.0]):
    """Compute heat kernel trace at multiple time scales."""
    # Laplacian spectrum
    spectrum = compute_laplacian_spectrum(adjacency_matrix)

    traces = []
    for t in times:
        # trace(e^{-tL}) = sum of e^{-t*lambda_i}
        trace = np.sum(np.exp(-t * spectrum))
        traces.append(trace)

    return np.array(traces)

# Example
traces = compute_heat_kernel_trace(A)
print(f"Heat kernel traces: {traces}")
```

### Interpretation

| Time Scale | What It Captures |
|------------|------------------|
| Small t (0.1) | Local neighborhood structure |
| Medium t (1.0) | Community structure |
| Large t (10.0) | Global connectivity |

---

## 7.5 Cheeger Constant

### Definition

The **Cheeger constant** (isoperimetric number) measures how hard it is to "cut" the graph:

```
h(G) = min_S |∂S| / min(vol(S), vol(S̄))
```

Where:
- S is a subset of vertices
- ∂S is the boundary (edges crossing the cut)
- vol(S) = sum of degrees in S

### Cheeger's Inequality

Connects Cheeger constant to Fiedler value:

```
λ₂/2 ≤ h(G) ≤ √(2λ₂)
```

This gives us an efficient approximation:

```python
def compute_cheeger_approximation(adjacency_matrix):
    """
    Approximate Cheeger constant using Fiedler value.

    Cheeger's inequality: λ₂/2 ≤ h ≤ √(2λ₂)
    We return the geometric mean as approximation.
    """
    fiedler = compute_fiedler_value(adjacency_matrix)

    # Bounds
    lower = fiedler / 2
    upper = np.sqrt(2 * fiedler)

    # Geometric mean approximation
    cheeger_approx = np.sqrt(lower * upper)

    return cheeger_approx
```

### For Architectures

High Cheeger constant means:
- No bottlenecks
- Information flows freely
- Robust to node failure

---

## 7.6 Normalized Laplacian

### Definition

The **normalized Laplacian** adjusts for degree variations:

```
L_norm = D^{-1/2} L D^{-1/2} = I - D^{-1/2} A D^{-1/2}
```

### Properties

- Eigenvalues in [0, 2]
- Better for comparing graphs of different sizes
- Used in GCN (Graph Convolutional Networks)

```python
def compute_normalized_laplacian(adjacency_matrix):
    """Compute normalized Laplacian."""
    symmetric = adjacency_matrix + adjacency_matrix.T
    symmetric = (symmetric > 0).astype(float)

    degrees = symmetric.sum(axis=1)

    # Handle zero degrees
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees + 1e-10))

    # L_norm = I - D^{-1/2} A D^{-1/2}
    I = np.eye(len(degrees))
    L_norm = I - D_inv_sqrt @ symmetric @ D_inv_sqrt

    return L_norm


def compute_normalized_spectrum(adjacency_matrix):
    """Compute normalized Laplacian eigenvalues."""
    L_norm = compute_normalized_laplacian(adjacency_matrix)
    return np.sort(np.linalg.eigvalsh(L_norm))
```

---

## 7.7 Spectral Features for NAS

### Feature Summary

From `gnn_nas/data/advanced_features.py`:

```python
class SpectralFeatureExtractor:
    """Extract spectral features from architecture graphs."""

    def extract_all_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Extract 14-dimensional spectral feature vector.

        Features:
        1-5: Laplacian spectrum statistics (first 5 eigenvalues)
        6: Fiedler value (λ₂)
        7: Spectral gap (λₙ - λ₂)
        8-10: Heat kernel traces at t=0.1, 1.0, 10.0
        11: Cheeger constant approximation
        12: Spectral radius (largest eigenvalue)
        13: Normalized Fiedler
        14: Effective resistance
        """
        spectrum = self.compute_laplacian_spectrum(adjacency_matrix)
        norm_spectrum = self.compute_normalized_spectrum(adjacency_matrix)

        # Spectrum statistics (pad if fewer than 5 nodes)
        spectrum_features = np.zeros(5)
        for i in range(min(5, len(spectrum))):
            spectrum_features[i] = spectrum[i]

        # Key spectral invariants
        fiedler = self.compute_fiedler_value(adjacency_matrix)
        spectral_gap = self.compute_spectral_gap(adjacency_matrix)
        heat_traces = self.compute_heat_kernel_trace(adjacency_matrix)
        cheeger = self.compute_cheeger_constant_approx(adjacency_matrix)
        spectral_radius = spectrum[-1] if len(spectrum) > 0 else 0
        norm_fiedler = norm_spectrum[1] if len(norm_spectrum) > 1 else 0
        eff_resistance = self.compute_effective_resistance(adjacency_matrix)

        return np.concatenate([
            spectrum_features,      # 5 features
            [fiedler],              # 1
            [spectral_gap],         # 1
            heat_traces,            # 3
            [cheeger],              # 1
            [spectral_radius],      # 1
            [norm_fiedler],         # 1
            [eff_resistance]        # 1
        ])  # Total: 14 features
```

### Feature Importance for Performance

| Feature | Correlation with Accuracy | Interpretation |
|---------|--------------------------|----------------|
| Fiedler value | Positive | Better gradient flow |
| Spectral gap | Positive | Faster convergence |
| Heat trace (t=1) | Varies | Architecture complexity |
| Cheeger constant | Positive | No bottlenecks |

---

## 7.8 Practical Example

### Analyzing Real Architectures

```python
from gnn_nas.data.advanced_features import SpectralFeatureExtractor

extractor = SpectralFeatureExtractor()

# Architecture 1: Simple chain
chain = np.array([
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0]
])

# Architecture 2: With multiple paths
multi_path = np.array([
    [0, 1, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0]
])

# Architecture 3: Dense connections
dense = np.array([
    [0, 1, 1, 1, 1],
    [0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0]
])

print("=== Spectral Analysis ===\n")

for name, adj in [("Chain", chain), ("Multi-path", multi_path), ("Dense", dense)]:
    fiedler = extractor.compute_fiedler_value(adj)
    gap = extractor.compute_spectral_gap(adj)
    traces = extractor.compute_heat_kernel_trace(adj)
    cheeger = extractor.compute_cheeger_constant_approx(adj)

    print(f"{name}:")
    print(f"  Fiedler value: {fiedler:.4f}")
    print(f"  Spectral gap:  {gap:.4f}")
    print(f"  Heat traces:   {traces}")
    print(f"  Cheeger const: {cheeger:.4f}")
    print()
```

### Expected Output Analysis

```
Chain:
  - Low Fiedler: Sequential bottlenecks
  - Information must pass through each node

Multi-path:
  - Higher Fiedler: Two parallel paths
  - More robust gradient flow

Dense:
  - Highest Fiedler: Many paths available
  - Fast information propagation
```

---

## 7.9 Connection to GNNs

### Spectral GCN

The original GCN is derived from spectral graph theory:

```
H' = σ(D̃^{-1/2} Ã D̃^{-1/2} H W)
```

This is approximating graph convolution in the spectral domain!

### Over-Smoothing Analysis

Using spectral analysis, we can predict over-smoothing:

```python
def predict_smoothing_depth(adjacency_matrix, threshold=0.1):
    """
    Estimate at which depth over-smoothing occurs.

    Based on: after k layers, node features converge to
    principal eigenvector at rate ~(λ₂/λₙ)^k
    """
    spectrum = compute_laplacian_spectrum(adjacency_matrix)

    if len(spectrum) < 2:
        return float('inf')

    lambda_2 = max(spectrum[1], 1e-10)
    lambda_n = spectrum[-1]

    # Convergence rate
    ratio = lambda_2 / lambda_n

    # Solve: ratio^k = threshold
    if ratio >= 1:
        return float('inf')

    k = np.log(threshold) / np.log(ratio)
    return max(1, int(k))

# Example
depth = predict_smoothing_depth(dense)
print(f"Predicted safe depth: {depth} layers")
```

---

## 7.10 Summary

### Key Concepts

| Concept | Formula | Meaning |
|---------|---------|---------|
| Laplacian | L = D - A | Encodes graph structure |
| Fiedler value | λ₂ | Algebraic connectivity |
| Spectral gap | λₙ - λ₂ | Information spread rate |
| Heat kernel | Hₜ = e^{-tL} | Multi-scale diffusion |
| Cheeger constant | h(G) | Bottleneck measure |

### Why Spectral Features?

```
Spectral analysis reveals:
├── Connectivity strength (Fiedler)
├── Bottlenecks (Cheeger)
├── Multi-scale structure (heat kernel)
└── Convergence behavior (spectral gap)

These predict:
├── Training dynamics
├── Gradient flow efficiency
├── Optimal network depth
└── Final accuracy
```

### Key Inequalities

| Inequality | Use |
|------------|-----|
| λ₂/2 ≤ h ≤ √(2λ₂) | Cheeger-Fiedler bound |
| λ₂ ≤ n/(n-1) × min degree | Fiedler upper bound |
| 0 ≤ λᵢ ≤ 2 | Normalized spectrum |

---

## Exercises

### Exercise 7.1: Spectrum Computation
Compute the Laplacian spectrum for a 4-cycle graph. Verify λ₁ = 0.

### Exercise 7.2: Fiedler Comparison
Compare Fiedler values for path, cycle, and complete graphs with n=5 nodes.

### Exercise 7.3: Heat Diffusion
Visualize heat spreading on a star graph at t=0.1, 0.5, 1.0, 2.0.

### Exercise 7.4: Architecture Analysis
For 3 NAS-Bench-101 architectures, compute spectral features and correlate with accuracy.

---

## Next Module

[Module 8: Information Theory →](08_information_theory.md)

Next, we explore entropy and information-theoretic measures for graphs!
