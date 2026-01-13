# Module 5: Neural Architecture Search

## Learning Objectives

By the end of this module, you will be able to:
- Explain what Neural Architecture Search is and why it matters
- Understand the NAS-Bench-101 search space
- Describe different NAS approaches (random, evolutionary, RL, predictor-based)
- Implement a simple architecture search algorithm
- Connect NAS concepts to our GNN performance predictor

---

## 5.1 The Architecture Design Problem

### Manual Architecture Design

Traditionally, neural network architectures are designed by experts:

```
Researcher:
1. Design architecture based on intuition
2. Train for days/weeks
3. Evaluate performance
4. Repeat with modifications

This took YEARS to go from:
LeNet (1998) → AlexNet (2012) → ResNet (2015) → EfficientNet (2019)
```

### The Challenge

- **Huge search space**: Billions of possible architectures
- **Expensive evaluation**: Training each architecture takes hours/days
- **Complex interactions**: Small changes can have big effects

```
Search Space Size Example:
- 7 possible operations per node
- 5 intermediate nodes
- ~21 possible edges

Total: 7^5 × 2^21 ≈ 35 billion architectures!
```

### The Goal of NAS

Automate architecture discovery:

```
Input: Search space definition
       Dataset
       Computational budget

Output: Optimal architecture for the task
```

---

## 5.2 NAS-Bench-101

### What is NAS-Bench-101?

A **benchmark dataset** of 423,624 unique neural architectures, each:
- Trained on CIFAR-10
- Evaluated 3 times (for statistics)
- Results precomputed and stored

### Why a Benchmark?

Before NAS-Bench-101:
```
Researcher A: "My method finds architecture with 94% accuracy"
Researcher B: "Mine finds 95%"
Problem: Different search spaces, budgets, evaluation methods!
```

With NAS-Bench-101:
```
Everyone uses same search space
Fair comparison possible
No expensive training needed - just lookup!
```

### The Search Space

#### Cell Structure

Each architecture is a **cell** that gets repeated:

```
        ┌─────────────────────────────────┐
INPUT ──┤                                 ├──→ OUTPUT
        │   ○──→○──→○                     │
        │    \   \   \                    │
        │     ○──→○──→○                   │
        │                                 │
        └─────────────────────────────────┘
              (up to 5 intermediate nodes)
```

#### Operations

Each intermediate node can be one of:

| Operation | Description |
|-----------|-------------|
| `conv3x3-bn-relu` | 3×3 convolution + batch norm + ReLU |
| `conv1x1-bn-relu` | 1×1 convolution + batch norm + ReLU |
| `maxpool3x3` | 3×3 max pooling |

#### Constraints

- Maximum 7 nodes (including input/output)
- Maximum 9 edges
- Must be a valid DAG (directed acyclic graph)
- All intermediate nodes must be reachable from input
- All intermediate nodes must reach output

### Python: Loading NAS-Bench-101

```python
from nasbench import api

# Load the benchmark (takes ~10GB RAM)
nasbench = api.NASBench('/path/to/nasbench_only108.tfrecord')

# Query an architecture
model_spec = api.ModelSpec(
    matrix=np.array([
        [0, 1, 1, 0, 0, 0, 0],  # input
        [0, 0, 0, 1, 0, 0, 0],  # conv3x3
        [0, 0, 0, 0, 1, 0, 0],  # conv1x1
        [0, 0, 0, 0, 0, 1, 0],  # maxpool
        [0, 0, 0, 0, 0, 0, 1],  # conv3x3
        [0, 0, 0, 0, 0, 0, 1],  # conv1x1
        [0, 0, 0, 0, 0, 0, 0],  # output
    ]),
    ops=['input', 'conv3x3-bn-relu', 'conv1x1-bn-relu',
         'maxpool3x3', 'conv3x3-bn-relu', 'conv1x1-bn-relu', 'output']
)

# Get results
data = nasbench.query(model_spec)
print(f"Validation accuracy: {data['validation_accuracy']:.4f}")
print(f"Test accuracy: {data['test_accuracy']:.4f}")
print(f"Training time: {data['training_time']:.2f} seconds")
```

---

## 5.3 NAS Approaches

### 1. Random Search

The simplest baseline:

```python
def random_search(nasbench, num_samples=1000):
    """Sample random architectures and return the best."""
    best_acc = 0
    best_spec = None

    for _ in range(num_samples):
        # Generate random valid architecture
        spec = generate_random_spec()

        if nasbench.is_valid(spec):
            data = nasbench.query(spec)
            if data['validation_accuracy'] > best_acc:
                best_acc = data['validation_accuracy']
                best_spec = spec

    return best_spec, best_acc
```

**Surprisingly effective!** Often beats complex methods on small budgets.

### 2. Evolutionary Search

Evolve a population of architectures:

```python
def evolutionary_search(nasbench, population_size=50, generations=100):
    """Evolutionary NAS with mutation."""

    # Initialize population
    population = [generate_random_spec() for _ in range(population_size)]
    fitness = [evaluate(spec) for spec in population]

    for gen in range(generations):
        # Selection: top 50%
        sorted_idx = np.argsort(fitness)[::-1]
        survivors = [population[i] for i in sorted_idx[:population_size//2]]

        # Mutation: create offspring
        offspring = []
        for parent in survivors:
            child = mutate(parent)  # Random modification
            if nasbench.is_valid(child):
                offspring.append(child)

        # New population
        population = survivors + offspring[:population_size - len(survivors)]
        fitness = [evaluate(spec) for spec in population]

        print(f"Gen {gen}: Best = {max(fitness):.4f}")

    return population[np.argmax(fitness)]


def mutate(spec):
    """Apply random mutation to architecture."""
    new_matrix = spec.matrix.copy()
    new_ops = spec.ops.copy()

    mutation_type = np.random.choice(['edge', 'op'])

    if mutation_type == 'edge':
        # Flip a random edge
        i, j = np.random.randint(0, 7, 2)
        if i < j:  # Maintain DAG property
            new_matrix[i, j] = 1 - new_matrix[i, j]
    else:
        # Change a random operation
        idx = np.random.randint(1, 6)  # Exclude input/output
        new_ops[idx] = np.random.choice([
            'conv3x3-bn-relu', 'conv1x1-bn-relu', 'maxpool3x3'
        ])

    return api.ModelSpec(matrix=new_matrix, ops=new_ops)
```

### 3. Reinforcement Learning

Train a controller to generate good architectures:

```
Controller (RNN) → generates architecture → trains → reward = accuracy
                                                          ↓
                ← update controller with reward ←←←←←←←←←←
```

**Example**: ENAS, DARTS (differentiable)

### 4. Predictor-Based Search (Our Approach!)

Train a model to **predict** performance without training:

```
Architecture → GNN Predictor → Predicted Accuracy
                    ↑
    Trained on (architecture, accuracy) pairs

Search:
1. Generate candidate architectures
2. Predict their accuracy (fast!)
3. Train only the top-k predictions (expensive, but few)
```

---

## 5.4 Performance Prediction

### The Key Insight

Most architectures are bad. We waste compute training them!

```
Accuracy Distribution:
Bad    ████████████████████████████  80%
Medium ████████                      15%
Good   ██                             5%
```

**Idea**: Use a cheap predictor to filter out bad architectures.

### Architecture → Features → Prediction

```
     Architecture              Features           Prediction
┌─────────────────┐      ┌──────────────┐      ┌──────────┐
│ ○──→○──→○──→○   │  →   │ num_params   │  →   │          │
│  \   \   \      │      │ depth        │      │  94.2%   │
│   ○──→○──→○     │      │ spectral     │      │          │
└─────────────────┘      │ topology     │      └──────────┘
                         └──────────────┘
```

### Feature Types

#### 1. Structural Features
```python
def structural_features(matrix, ops):
    """Basic architecture properties."""
    return {
        'num_nodes': matrix.shape[0],
        'num_edges': matrix.sum(),
        'depth': compute_depth(matrix),
        'num_conv3x3': ops.count('conv3x3-bn-relu'),
        'num_conv1x1': ops.count('conv1x1-bn-relu'),
        'num_maxpool': ops.count('maxpool3x3'),
    }
```

#### 2. Graph-Based Features
```python
def graph_features(matrix):
    """Graph-theoretic properties."""
    return {
        'degree_mean': matrix.sum(axis=1).mean(),
        'clustering': compute_clustering(matrix),
        'path_count': count_io_paths(matrix),
    }
```

#### 3. Advanced Features (Our Project!)
```python
from gnn_nas.data.advanced_features import UnifiedFeatureExtractor

extractor = UnifiedFeatureExtractor()
features = extractor.extract_concatenated_features(matrix)
# Returns 36-dimensional feature vector:
# - Topological (Betti numbers, persistence)
# - Spectral (Fiedler value, heat kernel)
# - Information-theoretic (entropy)
# - NTK-based (trainability)
```

---

## 5.5 GNN for Performance Prediction

### Why GNN?

Architectures ARE graphs! GNNs naturally process them:

```
Architecture Graph:
   input ──→ conv3x3 ──→ conv1x1 ──→ output
              │            ↑
              └────────────┘

GNN:
   h_input ──→ h_conv3x3 ──→ h_conv1x1 ──→ h_output
              (message passing learns architecture patterns)
```

### Node Features

For each node (operation):

```python
def encode_node_features(ops):
    """Encode operations as feature vectors."""
    op_types = ['input', 'conv3x3-bn-relu', 'conv1x1-bn-relu',
                'maxpool3x3', 'output']

    features = []
    for op in ops:
        # One-hot encoding
        one_hot = [1 if op == t else 0 for t in op_types]

        # Additional features
        is_conv = 1 if 'conv' in op else 0
        kernel_size = 3 if '3x3' in op else (1 if '1x1' in op else 0)

        features.append(one_hot + [is_conv, kernel_size])

    return np.array(features)
```

### The Prediction Pipeline

```python
from gnn_nas.data.graph_converter import NASBenchGraphConverter
from gnn_nas.models.multiscale_gin import MultiScaleGIN

# 1. Convert architecture to PyTorch Geometric format
converter = NASBenchGraphConverter()
graph_data = converter.convert(matrix, ops)
# Returns: Data(x=[7, 11], edge_index=[2, E])

# 2. Create predictor model
model = MultiScaleGIN(
    input_dim=11,      # Node feature dimension
    hidden_dim=64,
    num_layers=4,
    jk_mode='cat'      # Jumping Knowledge
)

# 3. Predict accuracy
predicted_accuracy = model(graph_data)
```

---

## 5.6 Training the Predictor

### Dataset Preparation

```python
def prepare_dataset(nasbench, num_samples=10000):
    """Create training dataset."""
    graphs = []
    accuracies = []

    # Sample architectures
    for spec in sample_valid_specs(nasbench, num_samples):
        # Get ground truth
        data = nasbench.query(spec)
        accuracy = data['validation_accuracy']

        # Convert to graph
        graph = converter.convert(spec.matrix, spec.ops)
        graph.y = torch.tensor([accuracy])

        graphs.append(graph)
        accuracies.append(accuracy)

    return graphs
```

### Loss Functions

#### MSE for Accuracy

```python
mse_loss = nn.MSELoss()
loss = mse_loss(predicted, target)  # Minimize (pred - true)²
```

#### Ranking Loss (Our Innovation!)

For NAS, we care about **ranking**, not exact accuracy:

```python
from gnn_nas.training.losses import UnifiedNASLoss

loss_fn = UnifiedNASLoss(
    mse_weight=0.3,      # Some accuracy matters
    ranking_weight=0.4,  # Ranking matters more!
    ndcg_weight=0.3      # Top-k ranking especially
)

loss, components = loss_fn(predictions, targets)
```

### Training Loop

```python
def train_predictor(model, train_graphs, val_graphs, epochs=100):
    """Train the performance predictor."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = UnifiedNASLoss()

    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=32)

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()
            predictions = model(batch)
            loss, _ = loss_fn(predictions.squeeze(), batch.y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        for batch in val_loader:
            with torch.no_grad():
                preds = model(batch)
                val_preds.extend(preds.squeeze().tolist())
                val_targets.extend(batch.y.tolist())

        # Compute ranking correlation
        spearman = spearmanr(val_preds, val_targets)[0]
        print(f"Epoch {epoch}: Loss={train_loss/len(train_loader):.4f}, "
              f"Spearman={spearman:.4f}")
```

---

## 5.7 Using the Predictor for Search

### Predictor-Guided Search

```python
def predictor_guided_search(model, nasbench, num_candidates=10000, top_k=100):
    """Use predictor to find good architectures."""

    # Step 1: Generate many candidates
    candidates = [generate_random_spec() for _ in range(num_candidates)]
    candidates = [c for c in candidates if nasbench.is_valid(c)]

    # Step 2: Predict accuracy for all (fast!)
    model.eval()
    predictions = []
    for spec in candidates:
        graph = converter.convert(spec.matrix, spec.ops)
        with torch.no_grad():
            pred = model(graph).item()
        predictions.append(pred)

    # Step 3: Select top-k predictions
    top_indices = np.argsort(predictions)[-top_k:]
    top_candidates = [candidates[i] for i in top_indices]

    # Step 4: Evaluate top-k (lookup in benchmark)
    results = []
    for spec in top_candidates:
        data = nasbench.query(spec)
        results.append({
            'spec': spec,
            'predicted': predictions[top_indices[len(results)]],
            'actual': data['validation_accuracy']
        })

    # Return best
    best = max(results, key=lambda x: x['actual'])
    return best
```

### Evaluation Metrics

#### Spearman Correlation

Measures ranking agreement:

```python
from scipy.stats import spearmanr

correlation, p_value = spearmanr(predictions, ground_truth)
# correlation ∈ [-1, 1], 1 = perfect ranking agreement
```

#### Kendall's Tau

Another ranking metric:

```python
from scipy.stats import kendalltau

tau, p_value = kendalltau(predictions, ground_truth)
```

#### Top-k Accuracy

How many of predicted top-k are actually top-k:

```python
def top_k_accuracy(predictions, ground_truth, k=10):
    """Overlap between predicted and actual top-k."""
    pred_topk = set(np.argsort(predictions)[-k:])
    true_topk = set(np.argsort(ground_truth)[-k:])

    return len(pred_topk & true_topk) / k
```

---

## 5.8 Connection to Our Project

### The Full Pipeline

```
┌────────────────────────────────────────────────────────────┐
│                   GNN-NAS Pipeline                         │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  1. Load NAS-Bench-101                                     │
│     ↓                                                      │
│  2. Convert architectures to graphs                        │
│     ↓                                                      │
│  3. Extract advanced features (topological, spectral, etc.)│
│     ↓                                                      │
│  4. Train MultiScaleGIN predictor                          │
│     ↓                                                      │
│  5. Use for efficient architecture search                  │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

### Key Project Components

| File | Purpose |
|------|---------|
| `gnn_nas/data/graph_converter.py` | Architecture → Graph |
| `gnn_nas/data/advanced_features.py` | Feature extraction |
| `gnn_nas/models/multiscale_gin.py` | GNN predictor |
| `gnn_nas/training/losses.py` | Ranking-aware losses |
| `gnn_nas/training/trainer.py` | Training pipeline |

### Sample Usage

```python
from gnn_nas.data.graph_converter import NASBenchGraphConverter
from gnn_nas.data.advanced_features import UnifiedFeatureExtractor
from gnn_nas.models.multiscale_gin import MultiScaleGIN
from gnn_nas.training.trainer import Trainer

# Initialize components
converter = NASBenchGraphConverter()
feature_extractor = UnifiedFeatureExtractor()

# Load data
train_data = converter.load_dataset('train')
val_data = converter.load_dataset('val')

# Create model
model = MultiScaleGIN(
    input_dim=11,
    hidden_dim=128,
    num_layers=4,
    jk_mode='cat'
)

# Train
trainer = Trainer(model, loss='unified', optimizer='adam')
trainer.fit(train_data, val_data, epochs=100)

# Search
best_architecture = predictor_guided_search(model, nasbench)
print(f"Best architecture accuracy: {best_architecture['actual']:.4f}")
```

---

## 5.9 Summary

### Key Concepts

| Concept | Description |
|---------|-------------|
| NAS | Automated architecture design |
| NAS-Bench-101 | Benchmark with 423K architectures |
| Search space | Valid architecture configurations |
| Performance prediction | Estimate accuracy without training |
| Predictor-guided search | Use predictions to filter candidates |

### NAS Approaches Comparison

| Method | Pros | Cons |
|--------|------|------|
| Random | Simple, often works | No learning |
| Evolutionary | Explores well | Slow convergence |
| RL | Can learn complex patterns | High variance |
| Predictor-based | Fast, scales well | Need good predictor |

### Key Metrics

| Metric | Measures | Range |
|--------|----------|-------|
| Spearman | Rank correlation | [-1, 1] |
| Kendall's τ | Pairwise agreement | [-1, 1] |
| Top-k accuracy | Best k overlap | [0, 1] |
| NDCG | Ranked retrieval | [0, 1] |

---

## Exercises

### Exercise 5.1: Random vs Evolutionary
Implement both search methods and compare on 1000 queries.

### Exercise 5.2: Feature Importance
Train predictors with different feature subsets. Which matter most?

### Exercise 5.3: Predictor Analysis
Plot predicted vs actual accuracy. Where does the predictor fail?

### Exercise 5.4: Search Budget Study
How does top-k accuracy change with more candidate evaluations?

---

## Next Module

[Module 6: Topological Data Analysis →](06_topological_data_analysis.md)

Next, we explore advanced mathematical features that make our predictor powerful!
