# Module 9: Advanced Topics & Integration

## Learning Objectives

By the end of this module, you will be able to:
- Understand Neural Tangent Kernels (NTK) and trainability
- Implement and use ranking loss functions
- Apply curriculum learning strategies
- Integrate all concepts into the complete GNN-NAS system
- Understand the Unified Architecture Representation Theory (UART)

---

## 9.1 Neural Tangent Kernel (NTK)

### Motivation

Can we predict if a network will train well **before** training it?

The **Neural Tangent Kernel** provides theoretical tools for this.

### What is the NTK?

When a neural network is very wide, its training dynamics can be described by a kernel:

```
K_NTK(x, x') = ⟨∇_θ f(x; θ), ∇_θ f(x'; θ)⟩
```

Where:
- f(x; θ) is the network output
- ∇_θ is gradient with respect to parameters
- ⟨·,·⟩ is inner product

### Key Insight

The NTK's **condition number** predicts training difficulty:

```
κ(K) = λ_max / λ_min

Small κ: Easy to train (gradients flow uniformly)
Large κ: Hard to train (some directions much harder)
```

### Approximating NTK for Architectures

We can estimate trainability from architecture structure:

```python
import numpy as np

class NTKFeatureExtractor:
    """Extract NTK-based features from architecture graphs."""

    def compute_approximate_condition_number(self,
                                            adjacency_matrix: np.ndarray) -> float:
        """
        Approximate NTK condition number from graph structure.

        Based on path diversity and depth variation.
        """
        n = adjacency_matrix.shape[0]
        if n == 0:
            return 1.0

        # Compute all-pairs longest paths (measure of depth)
        depths = self._compute_depth_matrix(adjacency_matrix)

        if depths.max() == 0:
            return 1.0

        # Condition number approximation
        # Based on variance in path lengths
        path_lengths = depths[depths > 0]
        if len(path_lengths) == 0:
            return 1.0

        mean_depth = path_lengths.mean()
        std_depth = path_lengths.std()

        # Higher variance = worse conditioning
        condition_approx = 1 + (std_depth / (mean_depth + 1e-6))

        return max(1.0, condition_approx)

    def compute_trainability_score(self,
                                  adjacency_matrix: np.ndarray) -> float:
        """
        Compute trainability score in [0, 1].

        Higher = easier to train.
        """
        kappa = self.compute_approximate_condition_number(adjacency_matrix)

        # Transform condition number to [0, 1]
        # kappa=1 → score=1, kappa=∞ → score=0
        score = 1.0 / kappa

        return np.clip(score, 0.0, 1.0)

    def compute_effective_depth(self,
                               adjacency_matrix: np.ndarray) -> float:
        """
        Compute effective depth using Kahn's algorithm.

        Returns the longest path from input to output.
        """
        n = adjacency_matrix.shape[0]
        if n == 0:
            return 0.0

        # Kahn's algorithm for topological order with depth tracking
        in_degree = adjacency_matrix.sum(axis=0).astype(int)
        distances = np.zeros(n)

        # Start from nodes with no incoming edges
        queue = [i for i in range(n) if in_degree[i] == 0]

        while queue:
            node = queue.pop(0)
            for successor in range(n):
                if adjacency_matrix[node, successor] > 0:
                    distances[successor] = max(
                        distances[successor],
                        distances[node] + 1
                    )
                    in_degree[successor] -= 1
                    if in_degree[successor] == 0:
                        queue.append(successor)

        return float(distances.max()) if n > 0 else 0.0

    def compute_gradient_flow_efficiency(self,
                                        adjacency_matrix: np.ndarray) -> float:
        """
        Estimate gradient flow efficiency.

        Based on number of paths and their lengths.
        """
        n = adjacency_matrix.shape[0]
        if n < 2:
            return 0.0

        # Count paths from input to output
        num_paths = self._count_io_paths(adjacency_matrix)
        depth = self.compute_effective_depth(adjacency_matrix)

        if depth == 0:
            return 0.0

        # More paths per unit depth = better flow
        efficiency = num_paths / (depth ** 2 + 1)

        return np.clip(efficiency, 0.0, 10.0)
```

### NTK Features for NAS

| Feature | Interpretation |
|---------|---------------|
| Condition number | Training difficulty |
| Trainability score | Ease of optimization |
| Effective depth | Network depth |
| Gradient flow | Information propagation |

---

## 9.2 Ranking Loss Functions

### Why Ranking Matters

For NAS, we care more about **ranking** than exact prediction:

```
Good: Predicts A > B > C when true ranking is A > B > C
Bad:  Predicts B > A > C when true ranking is A > B > C

Even if:
  Predicted: [0.94, 0.93, 0.92]
  Actual:    [0.95, 0.94, 0.93]
```

### ListMLE Loss

**ListMLE** optimizes the probability of correct ranking:

```
P(π* | scores) = Π_{i=1}^{n} exp(s_{π*(i)}) / Σ_{j≥i} exp(s_{π*(j)})
```

```python
import torch
import torch.nn as nn

class ListMLELoss(nn.Module):
    """
    ListMLE: Listwise ranking loss.

    Optimizes the probability of the correct permutation.
    """

    def forward(self, predictions: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: Predicted scores (N,)
            targets: Ground truth values (N,)

        Returns:
            Loss scalar
        """
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        n = len(predictions)

        if n == 0:
            return torch.tensor(0.0, device=predictions.device,
                               requires_grad=True)

        # Sort by target (ground truth ranking)
        sorted_indices = torch.argsort(targets, descending=True)
        sorted_preds = predictions[sorted_indices]

        # Vectorized log-cumsum-exp computation
        # log(sum(exp(s_j) for j >= i))
        flipped = torch.flip(sorted_preds, [0])
        log_cumsumexp = torch.flip(torch.logcumsumexp(flipped, dim=0), [0])

        # Loss = mean of (log_cumsumexp - sorted_pred)
        loss = (log_cumsumexp - sorted_preds).mean()

        return loss
```

### Pairwise Ranking Loss

Compare all pairs of items:

```python
class PairwiseRankingLoss(nn.Module):
    """
    Pairwise ranking loss with margin.

    For each pair where y_i > y_j, we want pred_i > pred_j + margin.
    """

    def __init__(self, margin: float = 0.1, reduction: str = 'mean'):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, predictions: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        n = len(predictions)

        if n < 2:
            # Maintain gradient connection
            return predictions.sum() * 0.0

        # Vectorized pairwise differences
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)

        # Target comparison: 1 if target[i] > target[j]
        target_mask = (targets.unsqueeze(1) > targets.unsqueeze(0)).float()

        # Hinge loss: max(0, margin - pred_diff) where target_i > target_j
        pair_losses = torch.relu(self.margin - pred_diff) * target_mask

        # Count valid pairs
        num_pairs = target_mask.sum()

        if num_pairs == 0:
            return predictions.sum() * 0.0

        if self.reduction == 'mean':
            return pair_losses.sum() / num_pairs
        else:  # sum
            return pair_losses.sum()
```

### Approximate NDCG Loss

**NDCG** (Normalized Discounted Cumulative Gain) is a standard ranking metric:

```
DCG@k = Σ_{i=1}^{k} (2^{rel_i} - 1) / log₂(i + 1)
NDCG@k = DCG@k / IDCG@k  (normalized by ideal ranking)
```

```python
class ApproxNDCGLoss(nn.Module):
    """
    Differentiable approximation of NDCG.

    Uses softmax to approximate hard ranking.
    """

    def __init__(self, k: int = None, temperature: float = 1.0):
        super().__init__()
        self.k = k
        self.temperature = temperature

    def forward(self, predictions: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        n = len(predictions)

        if n == 0:
            return torch.tensor(0.0, device=predictions.device)

        k = self.k if self.k else n

        # Soft ranking via softmax
        soft_ranks = torch.softmax(predictions / self.temperature, dim=0)

        # Gain from relevance
        gains = torch.pow(2, targets) - 1

        # Discount factors (position-based)
        positions = torch.arange(1, n + 1, device=predictions.device,
                                dtype=torch.float)
        discounts = torch.log2(positions + 1)

        # Approximate DCG
        dcg = (soft_ranks * gains / discounts[:k].unsqueeze(0)).sum()

        # Ideal DCG (with perfect ranking)
        sorted_gains = torch.sort(gains, descending=True)[0]
        idcg = (sorted_gains[:k] / discounts[:k]).sum()

        # NDCG
        ndcg = dcg / (idcg + 1e-8)

        # Loss = 1 - NDCG
        return 1 - ndcg
```

### Unified NAS Loss

Combine multiple objectives:

```python
class UnifiedNASLoss(nn.Module):
    """
    Unified loss combining MSE, ListMLE, Pairwise, and NDCG.

    Balances accuracy prediction with ranking quality.
    """

    def __init__(self,
                 mse_weight: float = 0.3,
                 ranking_weight: float = 0.3,
                 pairwise_weight: float = 0.2,
                 ndcg_weight: float = 0.2):
        super().__init__()
        self.weights = {
            'mse': mse_weight,
            'listmle': ranking_weight,
            'pairwise': pairwise_weight,
            'ndcg': ndcg_weight
        }

        self.mse = nn.MSELoss()
        self.listmle = ListMLELoss()
        self.pairwise = PairwiseRankingLoss()
        self.ndcg = ApproxNDCGLoss()

    def forward(self, predictions: torch.Tensor,
                targets: torch.Tensor,
                regularization_loss: torch.Tensor = None):
        """
        Returns:
            Tuple of (total_loss, component_dict)
        """
        components = {
            'mse': self.mse(predictions, targets),
            'listmle': self.listmle(predictions, targets),
            'pairwise': self.pairwise(predictions, targets),
            'ndcg': self.ndcg(predictions, targets)
        }

        # Weighted sum
        total = sum(self.weights[k] * v for k, v in components.items())

        if regularization_loss is not None:
            total = total + regularization_loss
            components['regularization'] = regularization_loss.item()

        components['total'] = total.item()

        return total, components
```

---

## 9.3 Curriculum Learning

### The Idea

Train on **easy examples first**, then gradually harder ones:

```
Epoch 1-20:   Focus on MSE (learn accuracy prediction)
Epoch 21-50:  Add ranking loss (learn ordering)
Epoch 51-100: Emphasize NDCG (optimize top-k)
```

### Implementation

```python
class CurriculumLoss(nn.Module):
    """
    Curriculum learning wrapper for loss functions.

    Gradually shifts emphasis from MSE to ranking.
    """

    def __init__(self,
                 base_loss: UnifiedNASLoss,
                 total_epochs: int = 100):
        super().__init__()
        self.base_loss = base_loss
        self.total_epochs = total_epochs
        self.current_epoch = 0

    def set_epoch(self, epoch: int):
        """Update current epoch for curriculum scheduling."""
        self.current_epoch = epoch

    def forward(self, predictions: torch.Tensor,
                targets: torch.Tensor,
                regularization_loss: torch.Tensor = None):
        """Forward with curriculum-adjusted weights."""

        # Progress through curriculum [0, 1]
        progress = min(1.0, self.current_epoch / self.total_epochs)

        # Early: emphasize MSE, Late: emphasize ranking
        mse_weight = 0.5 * (1 - progress) + 0.1 * progress
        ranking_weight = 0.2 * (1 - progress) + 0.4 * progress
        pairwise_weight = 0.15 * (1 - progress) + 0.25 * progress
        ndcg_weight = 0.15 * (1 - progress) + 0.25 * progress

        # Temporarily update weights
        original_weights = self.base_loss.weights.copy()
        self.base_loss.weights = {
            'mse': mse_weight,
            'listmle': ranking_weight,
            'pairwise': pairwise_weight,
            'ndcg': ndcg_weight
        }

        # Compute loss
        loss, components = self.base_loss(predictions, targets,
                                         regularization_loss)

        # Restore weights
        self.base_loss.weights = original_weights

        # Add curriculum progress to components
        components['curriculum_progress'] = progress

        return loss, components
```

### Training with Curriculum

```python
def train_with_curriculum(model, train_loader, val_loader, epochs=100):
    """Full training loop with curriculum learning."""

    base_loss = UnifiedNASLoss()
    curriculum = CurriculumLoss(base_loss, total_epochs=epochs)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    for epoch in range(epochs):
        # Update curriculum
        curriculum.set_epoch(epoch)

        # Training
        model.train()
        train_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()

            if hasattr(model, 'forward_with_vib'):
                predictions, kl_loss = model.forward_with_vib(batch)
                loss, components = curriculum(predictions.squeeze(),
                                             batch.y, kl_loss)
            else:
                predictions = model(batch)
                loss, components = curriculum(predictions.squeeze(), batch.y)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                preds = model(batch)
                val_preds.extend(preds.squeeze().tolist())
                val_targets.extend(batch.y.tolist())

        spearman = compute_spearman(val_preds, val_targets)

        print(f"Epoch {epoch}: Loss={train_loss/len(train_loader):.4f}, "
              f"Spearman={spearman:.4f}, Progress={components['curriculum_progress']:.2f}")
```

---

## 9.4 Unified Architecture Representation Theory (UART)

### The Framework

UART combines multiple mathematical perspectives:

```
Architecture Graph
       │
       ├──→ Topological Analysis (Betti, persistence)
       │         → Captures: holes, loops, connectivity
       │
       ├──→ Spectral Analysis (Laplacian, heat kernel)
       │         → Captures: connectivity, diffusion
       │
       ├──→ Information Theory (entropy, redundancy)
       │         → Captures: complexity, robustness
       │
       └──→ NTK Analysis (condition number, trainability)
                 → Captures: optimization landscape
       │
       ↓
   Unified Feature Vector (36 dimensions)
       │
       ↓
   GNN Processing (message passing)
       │
       ↓
   Performance Prediction
```

### Feature Dimensions Summary

| Category | Dimension | Features |
|----------|-----------|----------|
| Topological | 12 | Betti numbers, Euler, persistence, density |
| Spectral | 14 | Spectrum, Fiedler, heat kernel, Cheeger |
| Information | 5 | Entropy, structural entropy, redundancy |
| NTK | 5 | Condition number, trainability, depth |
| **Total** | **36** | |

### UnifiedFeatureExtractor

```python
class UnifiedFeatureExtractor:
    """
    Unified feature extraction combining all perspectives.

    Implements UART (Unified Architecture Representation Theory).
    """

    def __init__(self,
                 use_topological: bool = True,
                 use_spectral: bool = True,
                 use_information: bool = True,
                 use_ntk: bool = True):
        self.extractors = {}

        if use_topological:
            self.extractors['topological'] = TopologicalFeatureExtractor()
        if use_spectral:
            self.extractors['spectral'] = SpectralFeatureExtractor()
        if use_information:
            self.extractors['information'] = InformationTheoreticFeatureExtractor()
        if use_ntk:
            self.extractors['ntk'] = NTKFeatureExtractor()

    def extract_concatenated_features(self,
                                      adjacency_matrix: np.ndarray) -> np.ndarray:
        """Extract and concatenate all features."""
        features = []

        for name, extractor in self.extractors.items():
            f = extractor.extract_all_features(adjacency_matrix)
            features.append(f)

        return np.concatenate(features)

    def get_feature_dimension(self) -> int:
        """Get total feature dimension."""
        dims = {
            'topological': 12,
            'spectral': 14,
            'information': 5,
            'ntk': 5
        }
        return sum(dims[k] for k in self.extractors.keys())

    def get_feature_names(self) -> list:
        """Get names of all features."""
        names = []
        for name, extractor in self.extractors.items():
            names.extend(extractor.get_feature_names())
        return names
```

---

## 9.5 Complete System Integration

### Full Pipeline

```python
# Complete GNN-NAS Pipeline

from gnn_nas.data.graph_converter import NASBenchGraphConverter
from gnn_nas.data.advanced_features import UnifiedFeatureExtractor
from gnn_nas.models.multiscale_gin import VIBRegularizedGIN
from gnn_nas.training.losses import UnifiedNASLoss, CurriculumLoss
from torch_geometric.data import DataLoader

# 1. Data Loading
converter = NASBenchGraphConverter()
feature_extractor = UnifiedFeatureExtractor()

train_graphs = converter.load_split('train')
val_graphs = converter.load_split('val')
test_graphs = converter.load_split('test')

# 2. Feature Augmentation
for graph in train_graphs + val_graphs + test_graphs:
    adj = converter.graph_to_adjacency(graph)
    advanced_features = feature_extractor.extract_concatenated_features(adj)
    graph.advanced_features = torch.tensor(advanced_features, dtype=torch.float)

# 3. Model Creation
model = VIBRegularizedGIN(
    input_dim=11 + 36,  # Base features + advanced features
    hidden_dim=128,
    num_layers=4,
    dropout=0.1,
    jk_mode='cat',
    vib_weight=0.001
)

# 4. Loss and Optimizer
base_loss = UnifiedNASLoss(
    mse_weight=0.3,
    ranking_weight=0.3,
    pairwise_weight=0.2,
    ndcg_weight=0.2
)
curriculum = CurriculumLoss(base_loss, total_epochs=100)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 5. Training Loop
train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=32)

for epoch in range(100):
    curriculum.set_epoch(epoch)

    # Train
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()
        predictions, kl_loss = model.forward_with_vib(batch)
        loss, _ = curriculum(predictions.squeeze(), batch.y, kl_loss)
        loss.backward()
        optimizer.step()

    # Validate
    model.eval()
    with torch.no_grad():
        val_spearman = evaluate_ranking(model, val_loader)

    print(f"Epoch {epoch}: Val Spearman = {val_spearman:.4f}")

# 6. Final Evaluation
test_loader = DataLoader(test_graphs, batch_size=32)
test_spearman = evaluate_ranking(model, test_loader)
print(f"Test Spearman: {test_spearman:.4f}")

# 7. Architecture Search
best_arch = predictor_guided_search(model, num_candidates=10000, top_k=100)
print(f"Best architecture accuracy: {best_arch['accuracy']:.4f}")
```

### Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| GNN Architecture | MultiScaleGIN | WL-expressiveness, JK for depth |
| Regularization | VIB | Better generalization |
| Loss Function | Unified (MSE + Ranking) | Both accuracy and ordering |
| Training | Curriculum | Stable convergence |
| Features | UART (36-dim) | Multi-perspective understanding |

---

## 9.6 Summary

### What We've Covered

This course has taken you from basic math to a complete understanding of:

1. **Graph Theory**: How architectures are represented
2. **Linear Algebra**: Matrix operations on graphs
3. **Neural Networks**: How they learn
4. **GNNs**: Neural networks on graphs
5. **NAS**: Automated architecture design
6. **TDA**: Topological features
7. **Spectral Theory**: Eigenvalue-based features
8. **Information Theory**: Entropy and compression
9. **Advanced Topics**: NTK, ranking losses, curriculum learning

### The GNN-NAS System

```
┌─────────────────────────────────────────────────────────────────┐
│                      GNN-NAS System                              │
├─────────────────────────────────────────────────────────────────┤
│  Input: Architecture (adjacency matrix + operations)            │
│         ↓                                                        │
│  Feature Extraction (UART Framework):                           │
│    ├─ Topological (12 features)                                 │
│    ├─ Spectral (14 features)                                    │
│    ├─ Information-theoretic (5 features)                        │
│    └─ NTK-based (5 features)                                    │
│         ↓                                                        │
│  Graph Neural Network (MultiScaleGIN):                          │
│    ├─ Multiple GIN layers with message passing                  │
│    ├─ Jumping Knowledge connections                             │
│    ├─ Multi-scale pooling                                       │
│    └─ VIB regularization                                        │
│         ↓                                                        │
│  Loss Functions:                                                │
│    ├─ MSE (accuracy prediction)                                 │
│    ├─ ListMLE (ranking)                                         │
│    ├─ Pairwise (margin-based)                                   │
│    └─ NDCG (top-k optimization)                                 │
│         ↓                                                        │
│  Training:                                                       │
│    ├─ Curriculum learning                                       │
│    ├─ Adam optimizer                                            │
│    └─ Spectral regularization                                   │
│         ↓                                                        │
│  Output: Architecture ranking / Performance prediction          │
└─────────────────────────────────────────────────────────────────┘
```

### Key Takeaways

1. **Architecture = Graph**: Neural architectures are naturally graphs
2. **Multiple Perspectives**: Topology, spectrum, information, NTK each reveal different aspects
3. **Ranking > Accuracy**: For NAS, ordering matters more than exact values
4. **Curriculum Helps**: Gradual complexity improves training
5. **Regularization Matters**: VIB and spectral regularization improve generalization

---

## Final Exercises

### Project 1: Feature Ablation Study
Remove each feature category (topological, spectral, etc.) and measure impact on performance.

### Project 2: Loss Function Comparison
Train models with only MSE, only ranking losses, and combined. Compare results.

### Project 3: Architecture Search
Use your trained predictor to search NAS-Bench-101. How does your top architecture compare to random search?

### Project 4: Transfer Learning
Train on one dataset, evaluate on another. How well do learned features transfer?

---

## References

1. Kipf & Welling (2017). "Semi-Supervised Classification with Graph Convolutional Networks"
2. Xu et al. (2019). "How Powerful are Graph Neural Networks?"
3. Ying et al. (2019). "NAS-Bench-101: Towards Reproducible Neural Architecture Search"
4. Jacot et al. (2018). "Neural Tangent Kernel"
5. Tishby & Zaslavsky (2015). "Deep Learning and the Information Bottleneck Principle"
6. Carlsson (2009). "Topology and Data"
7. Chung (1997). "Spectral Graph Theory"
8. Cao et al. (2007). "Learning to Rank: From Pairwise Approach to Listwise Approach"

---

## Congratulations!

You have completed the comprehensive GNN-NAS course. You now understand:

- The mathematical foundations (graph theory, linear algebra, topology, spectral theory, information theory)
- The machine learning components (neural networks, GNNs, loss functions, training)
- The application domain (neural architecture search, performance prediction)
- The complete system integration (UART framework)

You are now ready to extend, improve, and apply these techniques to your own research!

---

[← Back to Course Overview](../README.md)
