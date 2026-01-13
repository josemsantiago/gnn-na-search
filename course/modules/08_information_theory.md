# Module 8: Information Theory for Graphs

## Learning Objectives

By the end of this module, you will be able to:
- Understand entropy and its meaning
- Compute graph entropy measures
- Apply Information Bottleneck theory
- Use information-theoretic features for architecture analysis
- Connect entropy to neural network expressiveness

---

## 8.1 Foundations of Information Theory

### What is Information?

Information theory quantifies **uncertainty** and **surprise**:

```
High certainty → Low information
  "The sun will rise tomorrow" (boring, predictable)

Low certainty → High information
  "The lottery numbers are 7, 23, 42" (surprising, informative)
```

### Shannon's Entropy

The **entropy** of a probability distribution measures its uncertainty:

```
H(X) = -Σ p(x) log p(x)
```

Properties:
- H(X) ≥ 0 (always non-negative)
- H(X) = 0 when outcome is certain
- H(X) is maximal when all outcomes equally likely

```python
import numpy as np

def entropy(probabilities):
    """Compute Shannon entropy."""
    # Filter out zeros to avoid log(0)
    p = probabilities[probabilities > 0]
    return -np.sum(p * np.log2(p))

# Examples
uniform = np.array([0.25, 0.25, 0.25, 0.25])  # Max uncertainty
peaked = np.array([0.97, 0.01, 0.01, 0.01])   # Low uncertainty

print(f"Uniform entropy: {entropy(uniform):.4f} bits")  # 2.0 bits
print(f"Peaked entropy: {entropy(peaked):.4f} bits")    # ~0.24 bits
```

### Mutual Information

**Mutual information** measures shared information between variables:

```
I(X; Y) = H(X) + H(Y) - H(X, Y)
        = H(X) - H(X|Y)
```

Interpretation: How much knowing Y tells us about X.

---

## 8.2 Graph Entropy

### Von Neumann Entropy

For graphs, we use the **normalized Laplacian** as a density matrix:

```
S(G) = -Tr(ρ log ρ)
```

Where ρ = L_norm / n (normalized Laplacian divided by number of nodes).

```python
def von_neumann_entropy(adjacency_matrix):
    """
    Compute von Neumann entropy of graph.

    Based on normalized Laplacian eigenvalues.
    """
    # Compute normalized Laplacian
    symmetric = adjacency_matrix + adjacency_matrix.T
    symmetric = (symmetric > 0).astype(float)

    degrees = symmetric.sum(axis=1)
    n = len(degrees)

    # Handle isolated nodes
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees + 1e-10))
    L_norm = np.eye(n) - D_inv_sqrt @ symmetric @ D_inv_sqrt

    # Eigenvalues of normalized Laplacian
    eigenvalues = np.linalg.eigvalsh(L_norm)

    # Normalize to form density matrix
    # Scale eigenvalues to sum to 1
    rho_eigenvalues = eigenvalues / eigenvalues.sum()
    rho_eigenvalues = np.clip(rho_eigenvalues, 1e-10, 1)

    # von Neumann entropy
    entropy = -np.sum(rho_eigenvalues * np.log2(rho_eigenvalues + 1e-10))

    return entropy

# Example
triangle = np.array([
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0]
])

path = np.array([
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0]
])

print(f"Triangle entropy: {von_neumann_entropy(triangle):.4f}")
print(f"Path entropy: {von_neumann_entropy(path):.4f}")
```

### Structural Entropy

**Structural entropy** measures the complexity of graph structure:

```python
def structural_entropy(adjacency_matrix):
    """
    Compute structural entropy based on degree distribution.

    H_struct = -Σ (d_i / 2m) log(d_i / 2m)

    Where d_i is degree of node i, m is number of edges.
    """
    symmetric = adjacency_matrix + adjacency_matrix.T
    symmetric = (symmetric > 0).astype(float)

    degrees = symmetric.sum(axis=1)
    total_degree = degrees.sum()

    if total_degree == 0:
        return 0.0

    # Probability of selecting an edge endpoint at node i
    probabilities = degrees / total_degree
    probabilities = probabilities[probabilities > 0]

    return -np.sum(probabilities * np.log2(probabilities + 1e-10))

# Compare different structures
star = np.array([
    [0, 1, 1, 1, 1],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0]
])

ring = np.array([
    [0, 1, 0, 0, 1],
    [1, 0, 1, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0]
])

print(f"Star entropy: {structural_entropy(star):.4f}")   # Lower (hub dominates)
print(f"Ring entropy: {structural_entropy(ring):.4f}")   # Higher (uniform degrees)
```

---

## 8.3 Information Bottleneck

### The Principle

The **Information Bottleneck (IB)** principle says:

```
Good representation Z should:
1. Compress input X (minimize I(X; Z))
2. Preserve information about target Y (maximize I(Z; Y))
```

Trade-off: **Compression vs Prediction**

```
I(X; Z) low, I(Z; Y) high
    = Good compression that keeps relevant info

I(X; Z) high, I(Z; Y) high
    = Memorization (keeps everything)

I(X; Z) low, I(Z; Y) low
    = Over-compression (loses important info)
```

### IB for Neural Networks

For a neural network with layers:

```
X → H₁ → H₂ → ... → Y

Each hidden layer H_i should:
- Compress X (forget irrelevant details)
- Keep info about Y (preserve task-relevant features)
```

### Variational Information Bottleneck (VIB)

VIB adds noise to representations during training:

```python
class VIBLayer(nn.Module):
    """Variational Information Bottleneck layer."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.mean = nn.Linear(input_dim, output_dim)
        self.logvar = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        mu = self.mean(x)
        logvar = self.logvar(x)

        if self.training:
            # Reparameterization trick
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        # KL divergence regularization
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        return z, kl_loss
```

---

## 8.4 Graph Redundancy

### What is Redundancy?

**Redundancy** measures how much "extra" structure exists:

```
High redundancy: Many alternative paths (robust)
Low redundancy: Single paths (fragile)
```

### Computing Redundancy

```python
def compute_redundancy_index(adjacency_matrix):
    """
    Compute graph redundancy index.

    Based on the number of alternative paths relative to minimum.
    """
    symmetric = adjacency_matrix + adjacency_matrix.T
    symmetric = (symmetric > 0).astype(float)

    n = symmetric.shape[0]
    if n == 0:
        return 0.0

    # Actual number of edges
    num_edges = symmetric.sum() / 2

    # Minimum edges for connectivity (n-1 for tree)
    min_edges = n - 1

    if min_edges == 0:
        return 0.0

    # Redundancy = excess edges / minimum edges
    redundancy = (num_edges - min_edges) / min_edges

    return max(0.0, min(redundancy, 10.0))  # Cap at 10

# Examples
tree = np.array([
    [0, 1, 0, 0],
    [1, 0, 1, 1],
    [0, 1, 0, 0],
    [0, 1, 0, 0]
])  # Exactly n-1 edges

complete = np.array([
    [0, 1, 1, 1],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [1, 1, 1, 0]
])  # n(n-1)/2 edges

print(f"Tree redundancy: {compute_redundancy_index(tree):.4f}")     # 0.0
print(f"Complete redundancy: {compute_redundancy_index(complete):.4f}")  # 1.0
```

### Redundancy for Architectures

For neural architectures:

| Redundancy | Architecture Type | Implication |
|------------|-------------------|-------------|
| 0 | Sequential (chain) | Single gradient path |
| 0.5-1.0 | Skip connections | Multiple gradient paths |
| > 1.0 | Dense connectivity | Highly redundant |

---

## 8.5 Information Flow in Networks

### Forward Information Flow

Information flows from input to output:

```
Input → Layer 1 → Layer 2 → ... → Output

At each layer:
- Some information compressed (irrelevant details)
- Some information preserved (task-relevant)
```

### Gradient Information Flow

Gradients flow backward:

```
Output → Layer N → Layer N-1 → ... → Input

Key question:
- Do gradients reach early layers?
- Is gradient information preserved?
```

### Measuring Information Flow

```python
def estimate_information_flow(adjacency_matrix):
    """
    Estimate information flow capacity of architecture.

    Based on number of paths and their lengths.
    """
    n = adjacency_matrix.shape[0]
    if n < 2:
        return 0.0

    # Find input (no incoming edges) and output (no outgoing edges)
    in_degree = adjacency_matrix.sum(axis=0)
    out_degree = adjacency_matrix.sum(axis=1)

    inputs = np.where(in_degree == 0)[0]
    outputs = np.where(out_degree == 0)[0]

    if len(inputs) == 0 or len(outputs) == 0:
        return 0.0

    # Count paths via matrix power
    # A^k[i,j] = number of length-k paths from i to j
    total_paths = 0
    A_power = np.eye(n)

    for k in range(1, n):
        A_power = A_power @ adjacency_matrix
        for inp in inputs:
            for out in outputs:
                total_paths += A_power[inp, out]

    # Normalize by graph size
    return total_paths / (n * n)
```

---

## 8.6 Information-Theoretic Features

### Feature Extractor Implementation

From `gnn_nas/data/advanced_features.py`:

```python
class InformationTheoreticFeatureExtractor:
    """Extract information-theoretic features from architecture graphs."""

    def compute_graph_entropy(self, adjacency_matrix: np.ndarray) -> float:
        """Compute von Neumann graph entropy."""
        # Implementation as shown above
        pass

    def compute_structural_entropy(self, adjacency_matrix: np.ndarray) -> float:
        """Compute degree-based structural entropy."""
        # Implementation as shown above
        pass

    def compute_redundancy_index(self, adjacency_matrix: np.ndarray) -> float:
        """Compute graph redundancy measure."""
        # Implementation as shown above
        pass

    def compute_path_entropy(self, adjacency_matrix: np.ndarray) -> float:
        """
        Compute entropy of path length distribution.

        Higher = more diverse path lengths
        """
        paths = self._enumerate_all_paths(adjacency_matrix)
        if not paths:
            return 0.0

        lengths = [len(p) for p in paths]
        unique, counts = np.unique(lengths, return_counts=True)
        probabilities = counts / counts.sum()

        return -np.sum(probabilities * np.log2(probabilities + 1e-10))

    def compute_mutual_information_estimate(self,
                                            adjacency_matrix: np.ndarray) -> float:
        """
        Estimate mutual information between graph structure and connectivity.
        """
        # Based on comparison of local and global structure
        pass

    def extract_all_features(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Extract 5-dimensional information-theoretic feature vector.

        Features:
        1. Graph entropy (von Neumann)
        2. Structural entropy (degree-based)
        3. Redundancy index
        4. Path entropy
        5. Information flow estimate
        """
        return np.array([
            self.compute_graph_entropy(adjacency_matrix),
            self.compute_structural_entropy(adjacency_matrix),
            self.compute_redundancy_index(adjacency_matrix),
            self.compute_path_entropy(adjacency_matrix),
            self.compute_information_flow(adjacency_matrix)
        ])
```

### Feature Summary

| Feature | Dimension | Interpretation |
|---------|-----------|----------------|
| Graph entropy | 1 | Overall structural complexity |
| Structural entropy | 1 | Degree distribution uniformity |
| Redundancy index | 1 | Number of alternative paths |
| Path entropy | 1 | Diversity of path lengths |
| Information flow | 1 | Capacity for gradient propagation |
| **Total** | **5** | |

---

## 8.7 VIB Regularization in GNNs

### Motivation

Standard GNNs may:
- Memorize training data
- Learn spurious correlations
- Fail to generalize

VIB encourages **compression** of representations.

### Implementation

From `gnn_nas/models/multiscale_gin.py`:

```python
class VIBRegularizedGIN(MultiScaleGIN):
    """GIN with Variational Information Bottleneck regularization."""

    def __init__(self, *args, vib_weight: float = 0.001, **kwargs):
        super().__init__(*args, **kwargs)
        self.vib_weight = vib_weight

        hidden_dim = self.hidden_dim
        self.vib_mean = nn.Linear(hidden_dim, hidden_dim)
        self.vib_logvar = nn.Linear(hidden_dim, hidden_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample from N(mu, exp(logvar)) using reparameterization."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def compute_kl_divergence(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Compute KL divergence from N(0, I)."""
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    def forward_with_vib(self, data):
        """Forward pass with VIB regularization."""
        # Get embeddings from parent
        x = self._encode(data)

        # VIB bottleneck
        mu = self.vib_mean(x)
        logvar = self.vib_logvar(x)
        z = self.reparameterize(mu, logvar)

        # KL loss
        kl_loss = self.compute_kl_divergence(mu, logvar) * self.vib_weight

        # Prediction
        prediction = self.predictor(z)

        return prediction, kl_loss
```

### Training with VIB

```python
def train_with_vib(model, dataloader, optimizer, epochs=100):
    """Training loop with VIB regularization."""

    for epoch in range(epochs):
        total_loss = 0
        total_kl = 0

        for batch in dataloader:
            optimizer.zero_grad()

            # Forward with VIB
            predictions, kl_loss = model.forward_with_vib(batch)

            # Task loss
            task_loss = F.mse_loss(predictions.squeeze(), batch.y)

            # Total loss
            loss = task_loss + kl_loss

            loss.backward()
            optimizer.step()

            total_loss += task_loss.item()
            total_kl += kl_loss.item()

        print(f"Epoch {epoch}: Task={total_loss/len(dataloader):.4f}, "
              f"KL={total_kl/len(dataloader):.4f}")
```

---

## 8.8 Connection to Architecture Performance

### Why Information Theory?

Information theory connects to architecture performance through:

1. **Expressiveness**: Higher entropy = more diverse representations possible
2. **Trainability**: Redundancy = more gradient paths
3. **Generalization**: IB = compression without losing task information

### Empirical Correlations

```
High graph entropy:
  → Complex structure
  → Higher capacity
  → May need more data

High redundancy:
  → Multiple paths
  → Better gradient flow
  → More robust training

Balanced IB:
  → Compressed representations
  → Better generalization
```

### Example Analysis

```python
def analyze_architecture_information(matrix, ops, accuracy):
    """Full information-theoretic analysis."""

    extractor = InformationTheoreticFeatureExtractor()

    print(f"Architecture: {ops}")
    print(f"Accuracy: {accuracy:.4f}")
    print()

    # Features
    graph_ent = extractor.compute_graph_entropy(matrix)
    struct_ent = extractor.compute_structural_entropy(matrix)
    redundancy = extractor.compute_redundancy_index(matrix)

    print(f"Graph entropy: {graph_ent:.4f}")
    print(f"Structural entropy: {struct_ent:.4f}")
    print(f"Redundancy index: {redundancy:.4f}")

    # Interpretation
    if redundancy > 0.5:
        print("→ Multiple paths available (good for gradient flow)")
    else:
        print("→ Limited redundancy (may have training issues)")

    if struct_ent > 1.5:
        print("→ Diverse node roles (balanced architecture)")
    else:
        print("→ Some nodes dominate (potential bottleneck)")
```

---

## 8.9 Summary

### Key Concepts

| Concept | Formula/Description |
|---------|---------------------|
| Entropy | H(X) = -Σ p(x) log p(x) |
| Graph entropy | Based on Laplacian eigenvalues |
| Structural entropy | Based on degree distribution |
| Redundancy | Excess edges over minimum |
| Information Bottleneck | Compress while preserving task info |

### Information-Theoretic Features

| Feature | What It Measures | Architecture Relevance |
|---------|------------------|----------------------|
| Graph entropy | Structural complexity | Capacity |
| Structural entropy | Degree uniformity | Balance |
| Redundancy | Alternative paths | Robustness |
| Path entropy | Path diversity | Information flow options |

### Key Principles

```
1. Entropy: Measure uncertainty/complexity
2. Redundancy: Measure robustness to failures
3. IB: Trade-off compression vs information
4. These predict training and generalization behavior
```

---

## Exercises

### Exercise 8.1: Entropy Computation
Compute the entropy of the distribution [0.5, 0.3, 0.2] manually.

### Exercise 8.2: Graph Entropy
Compare von Neumann entropy of a star graph vs ring graph with 5 nodes.

### Exercise 8.3: Redundancy Analysis
For 3 different NAS-Bench architectures, compute redundancy and compare with accuracy.

### Exercise 8.4: VIB Experiment
Train models with and without VIB regularization. Compare generalization.

---

## Next Module

[Module 9: Advanced Topics & Integration →](09_advanced_topics.md)

In our final module, we cover Neural Tangent Kernels, ranking losses, and the complete system integration!
