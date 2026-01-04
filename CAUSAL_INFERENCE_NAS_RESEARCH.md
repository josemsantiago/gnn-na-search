# Causal Inference Approaches for Neural Architecture Search: A Research Survey

**Research Date**: 2026-01-04
**Context**: GNN-based NAS Performance Prediction
**Status**: Literature Review of Largely Unexplored Research Area

---

## Executive Summary

This document surveys causal inference approaches that could provide novel insights into **WHY certain neural architectures perform well**, moving beyond correlational prediction to causal understanding. Traditional NAS focuses on predicting performance; causal NAS would explain the mechanisms driving performance differences.

**Key Finding**: This is a nascent research area with significant untapped potential. Most existing work applies causal methods to related problems (graph NAS, representation learning, model selection) but **direct application of causal frameworks to explain architecture-performance mechanisms remains largely unexplored**.

---

## Table of Contents

1. [Causal Discovery in Architecture-Performance Relationships](#1-causal-discovery)
2. [Do-Calculus for Architecture Interventions](#2-do-calculus)
3. [Counterfactual Reasoning about Architecture Choices](#3-counterfactual-reasoning)
4. [Structural Causal Models for NAS](#4-structural-causal-models)
5. [Causal Representation Learning for Architectures](#5-causal-representation-learning)
6. [Instrumental Variables for Confounded NAS Benchmarks](#6-instrumental-variables)
7. [Synthesis: Novel Frameworks for Causal NAS](#7-synthesis)
8. [Research Opportunities](#8-research-opportunities)

---

## 1. Causal Discovery in Architecture-Performance Relationships

### 1.1 Core Problem

**Research Question**: What are the **causal** (not correlational) relationships between architectural components and performance?

Traditional GNN-based NAS learns:
```
P(performance | architecture) ← Correlational
```

Causal NAS would discover:
```
P(performance | do(architecture_component)) ← Causal
```

### 1.2 Existing Approaches

#### CARNAS: Causal-Aware Graph Neural Architecture Search (KDD 2025)

**Key Innovation**: Addresses distribution shifts by identifying **stable causal structures** between graph properties and architectures.

**Three Modules**:
1. **Disentangled Causal Subgraph Identification**: Separates causal from spurious graph-architecture correlations
2. **Graph Embedding Intervention**: Uses do-calculus to test causal relationships
3. **Invariant Architecture Customization**: Searches for architectures that perform well across distributions

**Critical Insight**:
> "Existing Graph NAS methods primarily rely on correlations between graphs and architectures during the search process. These correlations, while effective in the training distribution, may be spurious and tend to vary with distribution shifts."

**Application to Current Project**:
- Your GNN predictor learns correlations on NAS-Bench-101
- CARNAS framework could identify which architectural features have **stable causal relationships** with performance
- Would enable better generalization to new search spaces

**Reference**: [Causal-aware Graph Neural Architecture Search under Distribution Shifts](https://arxiv.org/html/2405.16489)

---

#### NOTEARS: Continuous Optimization for Causal DAG Discovery

**Key Innovation**: Reformulates discrete DAG learning as continuous optimization problem.

**Algorithm**:
```
min_{W} ||X - XW||² + λ||W||₁
subject to: tr(e^(W⊙W)) - d = 0  ← Acyclicity constraint
```

Where:
- `W` = weighted adjacency matrix of causal DAG
- Trace exponential constraint ensures acyclicity
- `λ` controls sparsity

**Application to Architecture-Performance Causal Discovery**:

1. **Variables**:
   - Architectural features (depth, width, skip connections, operation types)
   - Performance metrics (accuracy, latency, FLOPs)
   - Dataset characteristics (size, complexity)

2. **Discovery Process**:
   ```
   Input: NAS-Bench-101 architectures + performance data
   Output: Causal DAG showing which architectural choices causally affect performance
   ```

3. **Example Causal Structure**:
   ```
   Skip Connections → Gradient Flow → Training Stability → Final Accuracy
   Network Depth → Capacity → Overfitting Risk → Validation Accuracy
   ```

**Reference**: [DAGs with NO TEARS](https://github.com/xunzheng/notears)

---

#### CASTLE: Regularization via Auxiliary Causal Graph Discovery (NeurIPS 2020)

**Key Innovation**: Jointly learn neural network weights AND causal DAG structure.

**Framework**:
```
min_{θ, A} L_task(f_θ(X), y) + α·L_reconstruction(X, A) + β·h(A)
where h(A) = tr(e^A) - d ← Acyclicity constraint
```

**Multi-Objective**:
1. Minimize prediction error (main task)
2. Discover causal relationships (auxiliary task)
3. Enforce DAG structure (constraint)

**Application to NAS**:

**Scenario**: Train a GNN predictor while simultaneously discovering which architectural features are causally related.

```python
# Pseudocode for CASTLE-NAS
class CASTLENASPredictor(nn.Module):
    def __init__(self, num_arch_features):
        self.gnn = GINPredictor(...)
        self.causal_adjacency = nn.Parameter(torch.randn(num_arch_features, num_arch_features))

    def forward(self, graph, arch_features):
        # Apply causal mask to features
        A = torch.sigmoid(self.causal_adjacency)
        causal_features = arch_features @ A  # Feature transformation guided by causal graph

        # Standard GNN prediction
        pred = self.gnn(graph, causal_features)
        return pred, A

    def loss(self, pred, target, A):
        # Task loss
        task_loss = mse_loss(pred, target)

        # Acyclicity constraint
        acyclicity_loss = torch.trace(torch.matrix_exp(A * A)) - A.shape[0]

        # Sparsity (prefer simple causal graphs)
        sparsity_loss = torch.sum(torch.abs(A))

        return task_loss + lambda_1 * acyclicity_loss + lambda_2 * sparsity_loss
```

**Benefits**:
- Learns which architectural features **causally** affect performance
- Provides interpretable causal graph
- Improves out-of-distribution generalization

**Reference**: [CASTLE: Regularization via Auxiliary Causal Graph Discovery](https://arxiv.org/abs/2009.13180)

---

### 1.3 Novel Application: Path Features as Causal Mediators

**Your Current Innovation**: Path-based features (paths from input to output)

**Causal Interpretation**:
```
Architecture Topology → Information Flow Paths → Gradient Dynamics → Performance
                                    ↑
                              CAUSAL MEDIATOR
```

**Research Opportunity**: Use **mediation analysis** to quantify:
- Direct effect: Architecture → Performance
- Indirect effect: Architecture → Path Features → Performance
- Mediation proportion: How much of performance is explained by path-based information flow?

**Framework**: Bayesian Network Mediation Analysis

**Reference**: [Bayesian network mediation analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC10131252/)

---

## 2. Do-Calculus for Architecture Interventions

### 2.1 Pearl's Do-Calculus: Foundation

**Three Rules of Do-Calculus**:

1. **Insertion/Deletion of Observations**:
   ```
   P(y | do(x), z, w) = P(y | do(x), w)  if (Y ⊥ Z | X, W)_Gₓ
   ```

2. **Action/Observation Exchange**:
   ```
   P(y | do(x), do(z), w) = P(y | do(x), z, w)  if (Y ⊥ Z | X, W)_Gₓ,z̄
   ```

3. **Insertion/Deletion of Actions**:
   ```
   P(y | do(x), do(z), w) = P(y | do(x), w)  if (Y ⊥ Z | X, W)_Gₓ,z(W)
   ```

**Reference**: [The Seven Tools of Causal Inference](https://ftp.cs.ucla.edu/pub/stat_ser/r481.pdf)

---

### 2.2 Interventions in Architecture Space

**Traditional NAS**: Observe correlations
```
P(accuracy | architecture features) ← Observational
```

**Causal NAS**: Perform interventions
```
P(accuracy | do(add skip connection)) ← Interventional
P(accuracy | do(increase depth by 1)) ← Interventional
P(accuracy | do(replace conv with attention)) ← Interventional
```

---

### 2.3 Framework: CausalTrail for NAS

**Tool**: CausalTrail - Software for conducting do-calculus reasoning

**Application to NAS**:

1. **Define Causal Bayesian Network**:
   ```
   Nodes:
   - Dataset_Size
   - Architecture_Depth
   - Skip_Connections (binary)
   - Gradient_Variance
   - Training_Stability
   - Final_Accuracy

   Edges (causal relationships):
   Dataset_Size → Architecture_Depth
   Architecture_Depth → Gradient_Variance
   Skip_Connections → Gradient_Variance
   Gradient_Variance → Training_Stability
   Training_Stability → Final_Accuracy
   Dataset_Size → Final_Accuracy
   ```

2. **Intervention Queries**:
   ```
   Q1: What is the effect of adding skip connections?
       P(accuracy | do(skip_connections = 1))

   Q2: What is the optimal depth given skip connections?
       argmax_d P(accuracy | do(depth = d), skip_connections = 1)

   Q3: Would this architecture have performed better with different depth?
       P(accuracy | do(depth = d')) - P(accuracy | depth = d)
   ```

3. **Counterfactual Analysis** (Section 3):
   ```
   "Given that architecture A achieved 94% accuracy with depth=5,
    what would its accuracy have been with depth=10?"
   ```

**Reference**: [CausalTrail: Testing hypothesis using causal Bayesian networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC4743151/)

---

### 2.4 Graph Embedding Intervention (from CARNAS)

**Method**: Intervene on graph embeddings to test causality

**Algorithm**:
```python
# Pseudocode for architecture intervention
def causal_intervention_search(predictor, base_arch):
    """
    Intervene on architectural components to discover causal effects
    """
    # 1. Baseline prediction
    base_performance = predictor(base_arch)

    # 2. Interventions
    interventions = {
        'add_skip_connection': lambda a: modify_graph(a, add_skip=True),
        'increase_depth': lambda a: modify_graph(a, depth_delta=+1),
        'swap_operation': lambda a: swap_op(a, from_op='conv', to_op='separable_conv'),
    }

    causal_effects = {}
    for intervention_name, intervention_fn in interventions.items():
        # Perform intervention: do(X = x)
        intervened_arch = intervention_fn(base_arch)
        intervened_performance = predictor(intervened_arch)

        # Causal effect
        causal_effects[intervention_name] = intervened_performance - base_performance

    return causal_effects
```

**Key Insight**: This differs from correlation because we're **forcing** architectural changes and measuring effects, rather than observing natural co-occurrences.

---

### 2.5 Backdoor and Frontdoor Adjustment for Confounding

**Problem**: Architecture performance is confounded by dataset characteristics

```
Dataset Complexity (U - unobserved)
     ↓                    ↓
Architecture Choice → Performance
```

#### Backdoor Adjustment

**When applicable**: Can measure all confounders

```
P(performance | do(architecture)) =
    Σ_dataset P(performance | architecture, dataset) · P(dataset)
```

**Application**: Adjust for dataset size, task difficulty when estimating architecture effects

**Reference**: [Backdoor, Front-door, and Unobserved Confounding](https://medium.com/causal-inference-methods-models-and-applications/backdoor-front-door-and-unobserved-confounding-ce0ad64ed001)

---

#### Frontdoor Adjustment

**When applicable**: Cannot measure confounders, but can measure mediators

```
Architecture → [Training Dynamics] → Performance
                        ↑
                   MEDIATOR (observable)
```

**Formula**:
```
P(performance | do(architecture)) =
    Σ_dynamics P(dynamics | architecture) ·
    Σ_arch' P(performance | dynamics, arch') · P(arch')
```

**Application**:
- Mediator = gradient statistics, loss curves, activation patterns
- Even if hidden confounders exist (e.g., undocumented dataset biases), can estimate causal effects through observable training dynamics

**Reference**: [Frontdoor adjustment for causal inference](https://arelbundock.com/posts/frontdoor/index.html)

---

## 3. Counterfactual Reasoning about Architecture Choices

### 3.1 Pearl's Causal Hierarchy

**Level 1 - Association** (seeing):
```
P(accuracy | architecture)
"What is the accuracy of architectures with skip connections?"
```

**Level 2 - Intervention** (doing):
```
P(accuracy | do(add_skip_connection))
"What would happen if I add skip connections to this architecture?"
```

**Level 3 - Counterfactuals** (imagining):
```
P(accuracy_depth=10 | accuracy_depth=5 = 0.94)
"Given this architecture achieved 94% with depth 5,
 what would it have achieved with depth 10?"
```

**Reference**: [Neural Causal Models for Counterfactual](https://causalai.net/r87.pdf)

---

### 3.2 Neural Causal Models (NCM) for Architectures

**Framework**: G-Constrained Neural Causal Models

**Structural Causal Model (SCM)**:
```
Depth = f_depth(Dataset, ε_depth)
Width = f_width(Dataset, ε_width)
Skip_Connections = f_skip(Depth, ε_skip)
Accuracy = f_acc(Depth, Width, Skip_Connections, ε_acc)
```

**Neural Implementation**:
```python
class ArchitectureSCM(nn.Module):
    """Structural Causal Model for architectures"""

    def __init__(self, causal_graph):
        self.causal_graph = causal_graph  # DAG structure
        self.mechanisms = nn.ModuleDict({
            'depth': MLP([dataset_dim, 64, 1]),
            'width': MLP([dataset_dim, 64, 1]),
            'skip': MLP([depth_dim, 64, 1]),
            'accuracy': MLP([depth_dim + width_dim + skip_dim, 128, 64, 1])
        })

    def forward(self, dataset_features, noise=None):
        """Forward pass follows causal order"""
        depth = self.mechanisms['depth'](dataset_features) + noise['depth']
        width = self.mechanisms['width'](dataset_features) + noise['width']
        skip = self.mechanisms['skip'](depth) + noise['skip']
        accuracy = self.mechanisms['accuracy'](
            torch.cat([depth, width, skip], dim=-1)
        ) + noise['accuracy']

        return {'depth': depth, 'width': width, 'skip': skip, 'accuracy': accuracy}

    def counterfactual(self, observed_arch, intervention):
        """
        Counterfactual query: What if we had chosen different depth?

        Args:
            observed_arch: {'depth': 5, 'width': 128, 'skip': True, 'accuracy': 0.94}
            intervention: {'depth': 10}
        """
        # Step 1: Abduction - infer noise variables
        noise = self._infer_noise(observed_arch)

        # Step 2: Action - apply intervention
        intervened_vars = {**observed_arch, **intervention}

        # Step 3: Prediction - compute counterfactual outcome
        counterfactual_accuracy = self.mechanisms['accuracy'](
            torch.cat([
                torch.tensor([intervened_vars['depth']]),
                noise['width'],  # Keep original noise
                noise['skip']
            ], dim=-1)
        ) + noise['accuracy']

        return counterfactual_accuracy
```

**Key Capability**: Answer "what if" questions about architecture choices

---

### 3.3 Twin Network Method for Counterfactuals

**Method**: Create parallel "twin" networks for factual and counterfactual worlds

**Architecture**:
```
                   Noise Variables (ε)
                          |
        +-----------------+-----------------+
        |                                   |
   Factual World                    Counterfactual World
   (observed)                       (intervention)
        |                                   |
   depth = 5                           depth = 10
   skip = True                         skip = True
   accuracy = 0.94                     accuracy = ?
```

**Application to NAS**:
1. Train on NAS-Bench-101 (factual observations)
2. For each architecture, infer latent noise that explains observed performance
3. Apply interventions while preserving noise structure
4. Predict counterfactual performance

**Reference**: [CausalTrail twin network approach](https://pmc.ncbi.nlm.nih.gov/articles/PMC4743151/)

---

### 3.4 Counterfactual Architecture Search

**Novel Framework**: Instead of random/evolutionary search, use counterfactual reasoning

**Algorithm**:
```python
def counterfactual_architecture_search(scm, starting_arch, num_iterations):
    """
    Search using counterfactual reasoning
    """
    current_arch = starting_arch
    best_arch = current_arch
    best_performance = scm.predict(current_arch)

    for iteration in range(num_iterations):
        # Generate counterfactual candidates
        candidates = []
        for intervention in generate_interventions():
            # "What if we changed this component?"
            counterfactual_perf = scm.counterfactual(
                observed_arch=current_arch,
                intervention=intervention
            )
            candidates.append((intervention, counterfactual_perf))

        # Select best counterfactual
        best_intervention, predicted_perf = max(candidates, key=lambda x: x[1])

        # Apply intervention to create new architecture
        current_arch = apply_intervention(current_arch, best_intervention)

        # Verify with actual evaluation (or predictor)
        actual_perf = evaluate_architecture(current_arch)

        if actual_perf > best_performance:
            best_arch = current_arch
            best_performance = actual_perf

    return best_arch, best_performance
```

**Advantages over Random/Evolutionary Search**:
- Leverages causal understanding of architecture-performance relationships
- Answers "what if" questions before making changes
- Discovers which architectural modifications will **cause** improvements

---

## 4. Structural Causal Models for NAS

### 4.1 Definition and Components

**Structural Causal Model (SCM)** consists of three parts:

1. **Causal Graph (G)**: DAG representing causal relationships
2. **Structural Equations (F)**: Functions defining how each variable is generated
3. **Noise Distribution (P_ε)**: Probability distribution over exogenous variables

**Formal Definition**:
```
M = ⟨U, V, F, P(U)⟩

where:
U = {U₁, ..., Uₙ} = exogenous (noise) variables
V = {V₁, ..., Vₘ} = endogenous (observed) variables
F = {f₁, ..., fₘ} = structural functions
P(U) = joint distribution of noise variables

Each endogenous variable:
Vᵢ = fᵢ(PA(Vᵢ), Uᵢ)
where PA(Vᵢ) = parents of Vᵢ in causal graph
```

**Reference**: [Deep learning of causal structures](https://www.nature.com/articles/s42256-023-00744-z)

---

### 4.2 SCM for Neural Architecture Search

**Proposed Causal Graph**:

```
Dataset Characteristics (D)
    |
    ├→ Task Complexity (T)
    |
    v
Architecture Search Space (S)
    |
    ├→ Depth (d)
    ├→ Width (w)
    ├→ Skip Connections (s)
    ├→ Operation Types (o)
    |
    v
Architecture Instance (A)
    |
    v
Training Dynamics (Θ)
    |
    ├→ Gradient Statistics (g)
    ├→ Loss Landscape Curvature (c)
    ├→ Convergence Speed (v)
    |
    v
Performance (Y)
    ├→ Accuracy (acc)
    ├→ Latency (lat)
    └→ FLOPs (flops)
```

**Structural Equations**:

```
# Exogenous variables (noise)
U = {U_d, U_w, U_s, U_o, U_θ, U_y}

# Endogenous variables (observed)
Depth = f_d(Dataset, Search_Space, U_d)
Width = f_w(Dataset, Search_Space, Depth, U_w)
Skip = f_s(Dataset, Depth, U_s)
Operations = f_o(Dataset, Depth, Width, U_o)

# Architecture is composition of components
Architecture = (Depth, Width, Skip, Operations)

# Training dynamics
Gradient_Stats = f_g(Architecture, Dataset, U_g)
Loss_Curvature = f_c(Architecture, Dataset, U_c)
Convergence = f_v(Gradient_Stats, Loss_Curvature, U_v)

Training_Dynamics = (Gradient_Stats, Loss_Curvature, Convergence)

# Performance
Accuracy = f_acc(Architecture, Training_Dynamics, Dataset, U_acc)
Latency = f_lat(Architecture, U_lat)
FLOPs = f_flops(Architecture, U_flops)

Performance = (Accuracy, Latency, FLOPs)
```

---

### 4.3 TRAM-DAGs: Interpretable Neural Causal Models

**Framework**: Transformation Models (TRAMs) for SCMs

**Key Features**:
- Interpretable functional relationships
- Can answer queries at all three levels of Pearl's hierarchy:
  - L₁ Observational: P(Y | X)
  - L₂ Interventional: P(Y | do(X))
  - L₃ Counterfactual: P(Y_x | X'=x', Y=y)

**Application to NAS**:

```python
from tram_dag import TRAMDAG

# Define causal structure
causal_dag = {
    'depth': [],
    'width': ['depth'],
    'skip_connections': ['depth'],
    'accuracy': ['depth', 'width', 'skip_connections']
}

# Initialize model
model = TRAMDAG(causal_dag)

# Train on NAS-Bench-101
model.fit(architectures, performances)

# L1: Observational query
prob_high_acc = model.query(
    query_type='observational',
    target='accuracy',
    evidence={'depth': 5, 'width': 128}
)

# L2: Interventional query
effect_of_skip = model.query(
    query_type='interventional',
    target='accuracy',
    intervention={'skip_connections': True}
)

# L3: Counterfactual query
counterfactual_acc = model.query(
    query_type='counterfactual',
    target='accuracy',
    evidence={'depth': 5, 'accuracy': 0.94},
    intervention={'depth': 10}
)
```

**Reference**: [Interpretable Neural Causal Models with TRAM-DAGs](https://arxiv.org/abs/2503.16206)

---

### 4.4 DAG Constraints in Architecture Search

**Key Insight**: Neural architectures are themselves DAGs!

**Dual DAG Structure**:

1. **Architecture DAG**: Computational graph (operations and connections)
2. **Causal DAG**: Relationships between architectural features and performance

**Novel Framework**: **Meta-DAG Learning**

```
Learn:
1. Architecture DAG (computational graph)
2. Causal DAG (performance mechanisms)
3. Constraint: Both must be acyclic
```

**Optimization Problem**:
```
min_{W_arch, W_causal} L_performance(W_arch) + α·L_causal(W_causal)

subject to:
    tr(e^(W_arch ⊙ W_arch)) - d_arch = 0    ← Architecture is DAG
    tr(e^(W_causal ⊙ W_causal)) - d_causal = 0  ← Causal model is DAG
    Consistency(W_arch, W_causal)           ← Link between structures
```

**Reference**: [DAG-GNN: DAG Structure Learning](https://arxiv.org/pdf/1904.10098)

---

## 5. Causal Representation Learning for Architectures

### 5.1 Why Architectures Need Causal Representations

**Problem with Current Approach**:
```
Current GNN predictors learn: φ(architecture) → accuracy

This representation φ captures CORRELATIONS, not CAUSAL MECHANISMS
```

**Goal of Causal Representation Learning**:
```
Learn representation ψ(architecture) such that:
1. ψ contains causally relevant features
2. ψ is invariant across environments (datasets, tasks)
3. ψ enables out-of-distribution generalization
```

**Reference**: [Towards Causal Representation Learning](https://arxiv.org/pdf/2102.11107)

---

### 5.2 CARL: Causality-guided Architecture Representation Learning

**Paper**: "CARL: Causality-guided Architecture Representation Learning for an Interpretable Performance Predictor"

**Core Innovation**: Separate **critical (causal)** from **redundant (non-causal)** architectural features

**Architecture**:

```
Input Architecture
        |
        v
Substructure Extractor
        |
        ├─────────────┬─────────────┐
        v             v             v
   Critical      Redundant     Shared
   Features      Features     Features
   (causal)     (spurious)
        |             |
        └──────┬──────┘
               v
      Intervention Generator
      (pairs critical with diverse redundant)
               |
               v
        Performance Predictor
        (trained on invariant relationships)
```

**Key Mechanism**:

1. **Feature Disentanglement**:
   ```
   Architecture A = [Critical Components, Redundant Components]

   Critical: depth, skip connections, bottleneck structure
   Redundant: specific operation choices, exact channel counts
   ```

2. **Interventional Training**:
   ```python
   def generate_interventional_samples(architecture):
       # Extract critical and redundant features
       critical = extract_critical(architecture)
       redundant = extract_redundant(architecture)

       # Generate interventions: pair critical with different redundant
       interventions = []
       for other_arch in sample_architectures():
           other_redundant = extract_redundant(other_arch)
           # Counterfactual: same critical features, different redundant
           interventional_arch = combine(critical, other_redundant)
           interventions.append(interventional_arch)

       return interventions
   ```

3. **Invariant Loss**:
   ```
   L = L_prediction + λ · L_invariance

   where L_invariance penalizes performance differences
   for architectures with same critical features
   ```

**Results**:
- State-of-the-art accuracy on 5 NAS search spaces
- Superior interpretability: can identify which architectural choices causally affect performance
- Better generalization to unseen search spaces

**Reference**: [CARL: Causality-guided Architecture Representation Learning](https://arxiv.org/html/2506.04001)

---

### 5.3 Invariant Risk Minimization (IRM) for Architecture Search

**Core Principle**: Learn representations that are **causally invariant** across environments

**Standard ERM** (Empirical Risk Minimization):
```
min_θ E_{e∈E} [L(f_θ(X^e), Y^e)]

Problem: Learns spurious correlations that work on average
```

**IRM** (Invariant Risk Minimization):
```
min_θ E_{e∈E} [L(f_θ(X^e), Y^e)]

subject to: w* = argmin_w L(w ∘ f_θ(X^e), Y^e) is the same for all e

Intuition: Optimal predictor on top of representation should be
           the same across all environments
```

**Application to NAS**:

**Environments** = Different datasets, tasks, or search spaces

```python
class IRMArchitecturePredictor(nn.Module):
    def __init__(self):
        self.feature_extractor = GINPredictor(...)  # Φ: arch → features
        self.classifier = MLP(...)                   # w: features → performance

    def forward(self, architecture):
        features = self.feature_extractor(architecture)
        performance = self.classifier(features)
        return features, performance

    def irm_loss(self, architectures, performances, environments):
        """
        Enforce that optimal classifier is the same across environments
        """
        # Standard prediction loss
        erm_loss = 0

        # IRM penalty
        irm_penalty = 0

        for env in environments:
            # Get architectures and performances for this environment
            arch_e = architectures[environments == env]
            perf_e = performances[environments == env]

            # Forward pass
            features_e, pred_e = self(arch_e)

            # Loss for this environment
            loss_e = mse_loss(pred_e, perf_e)
            erm_loss += loss_e

            # IRM penalty: gradient of loss w.r.t. classifier should be zero
            # (meaning classifier is already optimal, can't improve by changing it)
            grad_w = torch.autograd.grad(loss_e, self.classifier.parameters(),
                                         create_graph=True)
            irm_penalty += torch.sum(torch.stack([g.pow(2).sum() for g in grad_w]))

        return erm_loss + self.lambda_irm * irm_penalty
```

**Key Insight**:
- If architectural features are **causally** related to performance, the relationship should be **invariant** across datasets
- If features are spuriously correlated, the relationship will vary across environments

**Benefits**:
- Discovers causal (not correlational) architecture-performance relationships
- Better generalization to new search spaces and datasets
- Robust to distribution shift

**Reference**: [Invariant Risk Minimization](https://arxiv.org/abs/1907.02893)

---

### 5.4 Architecture Inductive Biases as Causal Priors

**Observation**: Well-known architectural principles (skip connections, batch norm) encode causal knowledge

**Framework**: Formalize inductive biases as causal priors

**Examples**:

1. **Skip Connections**:
   ```
   Causal Claim: Skip connections → Improved gradient flow → Better training

   SCM:
   Gradient_Magnitude = f(Depth, Skip_Connections, ε)
   Training_Stability = g(Gradient_Magnitude, ε)
   Final_Accuracy = h(Training_Stability, ε)

   Prior: P(Skip_Connections → Gradient_Magnitude) is strong
   ```

2. **Batch Normalization**:
   ```
   Causal Claim: Batch norm → Smoother loss landscape → Faster convergence

   SCM:
   Loss_Curvature = f(Batch_Norm, ε)
   Convergence_Speed = g(Loss_Curvature, ε)
   Final_Accuracy = h(Convergence_Speed, ε)
   ```

**Application**: Incorporate these causal priors into architecture search

```python
def causal_prior_regularization(architecture, causal_graph):
    """
    Regularize architecture search to prefer causally-informed structures
    """
    prior_loss = 0

    # Prior 1: Deeper networks should have skip connections
    if architecture.depth > 20 and not architecture.has_skip_connections:
        prior_loss += penalty_no_skip_deep

    # Prior 2: Wide networks should have bottleneck structures
    if architecture.width > 256 and not architecture.has_bottlenecks:
        prior_loss += penalty_no_bottleneck_wide

    # Prior 3: Encourage causal DAG structure
    prior_loss += dag_structure_penalty(architecture, causal_graph)

    return prior_loss
```

**Reference**: [Causal Representation Learning](https://crl-community.github.io/neurips24)

---

## 6. Instrumental Variables for Confounded NAS Benchmarks

### 6.1 The Confounding Problem in NAS Benchmarks

**Issue**: Architecture performance is confounded by many factors

```
Dataset Characteristics (U - hidden confounders)
    |
    ├──────────────┐
    v              v
Architecture → Performance
    Choice

Examples of U:
- Implicit dataset biases
- Evaluation protocol quirks
- Hardware-specific optimizations
- Implementation details
```

**Result**: Observed correlations between architecture and performance are **biased**

---

### 6.2 Instrumental Variable (IV) Approach

**Definition**: An instrumental variable Z is a variable that:
1. Affects the treatment (architecture choice): `Z → Architecture`
2. Affects outcome (performance) **only through** treatment: `Z → Architecture → Performance`
3. Is independent of confounders: `Z ⊥ U`

**IV Assumptions**:
```
(A1) Relevance: Cov(Z, Architecture) ≠ 0
(A2) Exclusion: Z → Performance only through Architecture
(A3) Exogeneity: Z ⊥ U (confounders)
```

**Causal Graph**:
```
    Z (Instrument)
    |
    v
Architecture ← U (Confounder)
    |              |
    v              v
Performance ←──────┘
```

**Reference**: [Instrumental Variable Value Iteration](https://www.jmlr.org/papers/volume25/22-0965/22-0965.pdf)

---

### 6.3 Potential Instruments for NAS

**Challenge**: Finding valid instruments for NAS is difficult

**Potential Instruments**:

1. **Random Search Budget**:
   ```
   Instrument: Amount of compute allocated to random search
   Logic:
   - Affects which architectures are discovered (relevance)
   - Doesn't directly affect performance (exclusion)
   - Independent of dataset biases (exogeneity)
   ```

2. **Search Space Designer**:
   ```
   Instrument: Identity of researcher who designed search space
   Logic:
   - Affects architecture distribution (relevance)
   - Doesn't directly affect performance (exclusion - questionable)
   - May be independent of dataset (exogeneity - questionable)

   Note: Weak instrument, validity questionable
   ```

3. **Temporal Availability**:
   ```
   Instrument: Year architecture was proposed
   Logic:
   - Affects architecture characteristics (newer = more sophisticated)
   - Affects performance through architecture quality, not directly
   - Independent of specific dataset biases
   ```

4. **Hardware Constraints During Design**:
   ```
   Instrument: GPU memory available when architecture was designed
   Logic:
   - Affects architecture size/complexity (relevance)
   - Doesn't directly affect final performance on standard hardware
   - Independent of dataset characteristics
   ```

---

### 6.4 Two-Stage Least Squares (2SLS) for NAS

**Classical IV Estimation**: 2SLS

**Stage 1**: Regress architecture features on instrument
```
Architecture_Features = α₀ + α₁·Z + ε₁
```

**Stage 2**: Regress performance on predicted architecture features
```
Performance = β₀ + β₁·Architecture_Features_hat + ε₂

where Architecture_Features_hat = α₀ + α₁·Z (from Stage 1)
```

**Application to NAS-Bench-101**:

```python
import numpy as np
from sklearn.linear_model import LinearRegression

# Load NAS-Bench-101 data
architectures = load_nasbench_architectures()
performances = load_nasbench_performances()

# Define instrument: random seed used to sample architecture
# (affects which architectures are in benchmark, but not their intrinsic quality)
instruments = architectures['random_seed']

# Architecture features (potentially confounded)
arch_features = extract_features(architectures)  # depth, width, operations, etc.

# Stage 1: Architecture ~ Instrument
stage1 = LinearRegression()
stage1.fit(instruments.reshape(-1, 1), arch_features)
arch_features_predicted = stage1.predict(instruments.reshape(-1, 1))

# Stage 2: Performance ~ Predicted Architecture
stage2 = LinearRegression()
stage2.fit(arch_features_predicted, performances)

# Coefficients from stage2 are causal effects (under IV assumptions)
causal_effects = stage2.coef_
```

**Reference**: [Learning Decision Policies with Instrumental Variables](https://arxiv.org/html/2405.08498v3)

---

### 6.5 Deep IV: Neural Network Instrumental Variables

**Problem**: 2SLS assumes linear relationships (too restrictive for architectures)

**Solution**: Deep IV - use neural networks for both stages

**Framework**:

**Stage 1**: Neural network architecture predictor
```python
class Stage1Network(nn.Module):
    """Predict architecture features from instrument"""
    def __init__(self):
        self.net = MLP([instrument_dim, 128, 64, arch_feature_dim])

    def forward(self, instrument):
        return self.net(instrument)
```

**Stage 2**: Neural network performance predictor (using predicted architecture)
```python
class Stage2Network(nn.Module):
    """Predict performance from architecture features"""
    def __init__(self):
        self.net = MLP([arch_feature_dim, 128, 64, 1])

    def forward(self, arch_features):
        return self.net(arch_features)
```

**Training**:
```python
# Train Stage 1
for instrument, true_arch_features in data_loader:
    predicted_arch = stage1(instrument)
    loss1 = mse_loss(predicted_arch, true_arch_features)
    loss1.backward()

# Train Stage 2 with predicted (not true) architecture features
for instrument, performance in data_loader:
    predicted_arch = stage1(instrument).detach()  # Use predictions from Stage 1
    predicted_perf = stage2(predicted_arch)
    loss2 = mse_loss(predicted_perf, performance)
    loss2.backward()
```

**Key Insight**: By using **predicted** (not true) architecture features in Stage 2, we remove confounding

**Reference**: [Learning Deep Features in Instrumental Variable Regression](https://openreview.net/pdf?id=sy4Kg_ZQmS7)

---

### 6.6 Addressing Bias in NAS-Bench Datasets

**Problem**: NAS-Bench datasets may have selection bias

**Example**:
```
NAS-Bench-101 contains only valid architectures:
- Max 9 nodes
- Specific operation types
- Must satisfy connectivity constraints

This is NOT a random sample of all possible architectures!
```

**Selection Bias DAG**:
```
True Architecture Quality (U)
    |
    ├─────────────┐
    v             v
Architecture → Selection into Benchmark
Characteristics    (S = 1)
    |
    v
Observed Performance | S=1
```

**IV Solution**:

Use **instrument correlated with architecture but not selection bias**

**Potential Instrument**: Architecture complexity score
```
Complexity = f(depth, width, num_operations)

Assumptions:
- Complexity affects architecture characteristics (relevance)
- Complexity doesn't directly cause better/worse performance (exclusion)
- Complexity is defined before selection (exogeneity)
```

**Debiasing Procedure**:
```python
def debias_nasbench_with_iv(benchmark_data, instrument):
    """
    Estimate unbiased architecture effects using IV
    """
    # Architectures that made it into benchmark (S=1)
    selected_archs = benchmark_data['architectures']
    selected_perfs = benchmark_data['performances']

    # Instrument (e.g., architecture complexity)
    Z = compute_instrument(selected_archs)

    # IV regression (2SLS or Deep IV)
    causal_model = DeepIV(
        stage1=Stage1Network(),
        stage2=Stage2Network()
    )

    causal_model.fit(
        instruments=Z,
        treatments=selected_archs,
        outcomes=selected_perfs
    )

    # Now can estimate unbiased effects
    return causal_model
```

**Reference**: [Instrumental variables as bias amplifiers](https://pmc.ncbi.nlm.nih.gov/articles/PMC5636691/)

---

### 6.7 Warning: Instrumental Variables Can Amplify Bias

**Critical Finding**: Invalid instruments can make bias **worse**, not better

**Conditions for Bias Amplification**:
1. Instrument is weak (low correlation with treatment)
2. Instrument violates exclusion restriction
3. Presence of unmeasured confounding

**Quote from research**:
> "When the treatment and outcome are confounded, adjusting for an instrumental variable can result in greater bias than the unadjusted estimator."

**Application to NAS**:
- Be extremely careful in choosing instruments
- Validate IV assumptions empirically
- Compare IV estimates with other methods (sensitivity analysis)

**Best Practice**: Use IV only when:
1. Strong theoretical justification for instrument validity
2. Empirical tests pass (F-statistic > 10 for relevance)
3. Sensitivity analyses show robustness

**Reference**: [Instrumental variables as bias amplifiers](https://pmc.ncbi.nlm.nih.gov/articles/PMC5636691/)

---

## 7. Synthesis: Novel Frameworks for Causal NAS

### 7.1 Unified Causal NAS Framework

**Proposed Architecture**: Integrate all causal approaches

```
┌─────────────────────────────────────────────────────────────┐
│                    CAUSAL NAS FRAMEWORK                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  [1] CAUSAL DISCOVERY (Structure Learning)                  │
│      ├─ NOTEARS: Learn causal DAG from data                │
│      ├─ CASTLE: Joint architecture + causal learning        │
│      └─ Output: Causal graph of arch-performance relations  │
│                                                              │
│  [2] CAUSAL REPRESENTATION (Feature Learning)               │
│      ├─ CARL: Separate causal from spurious features       │
│      ├─ IRM: Learn invariant representations               │
│      └─ Output: Causally-informed architecture embeddings   │
│                                                              │
│  [3] STRUCTURAL CAUSAL MODEL (Mechanism Learning)           │
│      ├─ TRAM-DAG: Interpretable causal mechanisms          │
│      ├─ Neural SCM: Flexible functional forms              │
│      └─ Output: Generative model of architectures          │
│                                                              │
│  [4] CAUSAL INFERENCE (Effect Estimation)                   │
│      ├─ Do-calculus: Answer interventional queries         │
│      ├─ Backdoor/Frontdoor: Adjust for confounding        │
│      ├─ IV Estimation: Handle hidden confounders           │
│      └─ Output: Unbiased causal effect estimates           │
│                                                              │
│  [5] COUNTERFACTUAL REASONING (What-If Analysis)            │
│      ├─ Twin networks: Parallel factual/counterfactual     │
│      ├─ Abduction-Action-Prediction: 3-step inference     │
│      └─ Output: Counterfactual performance predictions     │
│                                                              │
│  [6] CAUSAL SEARCH (Mechanism-Guided Optimization)          │
│      ├─ Counterfactual search: "What if we modify X?"     │
│      ├─ Intervention-guided: Test causal hypotheses        │
│      └─ Output: Architectures with understood mechanisms   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

### 7.2 Integration with Current GNN-NAS System

**Current System**:
```
Architecture → Graph → GNN → Performance Prediction
                        ↓
                   (Correlational)
```

**Enhanced Causal System**:
```
Architecture → Graph → [Causal Processing Pipeline] → Causal Understanding
                              ↓
                        ┌─────┴─────┐
                        │           │
                  Prediction   Explanation
                        │           │
                  "Performance" "WHY this performance"
```

**Implementation Roadmap**:

**Phase 1: Causal Discovery** (2-3 weeks)
```python
# Add to gnn_nas/causal/discovery.py

class CausalArchitectureDiscovery:
    """Discover causal relationships in NAS-Bench-101"""

    def __init__(self, method='notears'):
        self.method = method
        self.causal_graph = None

    def fit(self, architectures, performances):
        """
        Learn causal DAG from architecture-performance data

        Variables:
        - Depth, Width, Skip Connections, Operations (architecture)
        - Gradient stats, Loss curve properties (training dynamics)
        - Accuracy, Latency (performance)
        """
        # Extract features
        features = self._extract_causal_variables(architectures, performances)

        # Learn causal graph
        if self.method == 'notears':
            self.causal_graph = notears_linear(features)
        elif self.method == 'castle':
            self.causal_graph = castle_learn(features, performances)

        return self.causal_graph

    def visualize(self):
        """Visualize discovered causal relationships"""
        import networkx as nx
        import matplotlib.pyplot as plt

        G = nx.DiGraph(self.causal_graph)
        pos = nx.spring_layout(G)
        nx.draw(G, pos, with_labels=True,
                node_color='lightblue',
                node_size=1000,
                arrowsize=20)
        plt.title("Discovered Causal Architecture-Performance Graph")
        plt.show()
```

**Phase 2: Causal Representation Learning** (3-4 weeks)
```python
# Add to gnn_nas/models/causal_gin.py

class CausalGINPredictor(GINPredictor):
    """GNN predictor with causal representation learning"""

    def __init__(self, causal_graph, **kwargs):
        super().__init__(**kwargs)
        self.causal_graph = causal_graph

        # Feature disentanglement (CARL-inspired)
        self.critical_extractor = MLP([hidden_dim, 64, critical_dim])
        self.redundant_extractor = MLP([hidden_dim, 64, redundant_dim])

        # IRM-style invariant learning
        self.invariant_classifier = MLP([critical_dim, 1])

    def forward(self, graph, environment=None):
        # Standard GNN encoding
        h = self.gnn_layers(graph)

        # Disentangle into causal and spurious
        critical_features = self.critical_extractor(h)  # Causal
        redundant_features = self.redundant_extractor(h)  # Spurious

        # Prediction uses both (but training enforces invariance on critical)
        combined = torch.cat([critical_features, redundant_features], dim=-1)
        performance = self.predictor(combined)

        return {
            'performance': performance,
            'critical': critical_features,
            'redundant': redundant_features
        }

    def irm_loss(self, outputs, targets, environments):
        """Enforce invariance across environments (datasets)"""
        erm_loss = 0
        irm_penalty = 0

        for env in torch.unique(environments):
            mask = (environments == env)

            # Use only critical features for environment-specific prediction
            critical_env = outputs['critical'][mask]
            targets_env = targets[mask]

            pred_env = self.invariant_classifier(critical_env)
            loss_env = F.mse_loss(pred_env, targets_env)

            erm_loss += loss_env

            # IRM penalty
            grad = torch.autograd.grad(loss_env,
                                       self.invariant_classifier.parameters(),
                                       create_graph=True)
            irm_penalty += sum([g.pow(2).sum() for g in grad])

        return erm_loss + self.lambda_irm * irm_penalty
```

**Phase 3: Structural Causal Model** (4-6 weeks)
```python
# Add to gnn_nas/causal/scm.py

class ArchitectureSCM(nn.Module):
    """Structural Causal Model for architectures"""

    def __init__(self, causal_graph):
        super().__init__()
        self.graph = causal_graph  # From Phase 1

        # Structural equation for each variable
        self.mechanisms = nn.ModuleDict({
            'depth': MLP([dataset_dim, 64, 1]),
            'width': MLP([dataset_dim + depth_dim, 64, 1]),
            'skip': MLP([depth_dim, 64, 1]),
            'accuracy': MLP([depth_dim + width_dim + skip_dim, 128, 1])
        })

    def forward(self, dataset_features, noise=None):
        """Generate architectures following causal order"""
        if noise is None:
            noise = {k: torch.randn(dataset_features.size(0), 1)
                     for k in self.mechanisms.keys()}

        # Follow topological order of causal graph
        depth = self.mechanisms['depth'](dataset_features) + noise['depth']
        width = self.mechanisms['width'](
            torch.cat([dataset_features, depth], dim=-1)
        ) + noise['width']
        skip = self.mechanisms['skip'](depth) + noise['skip']
        accuracy = self.mechanisms['accuracy'](
            torch.cat([depth, width, skip], dim=-1)
        ) + noise['accuracy']

        return {'depth': depth, 'width': width, 'skip': skip, 'accuracy': accuracy}

    def intervene(self, dataset_features, intervention):
        """
        Perform do-calculus intervention

        Example: intervene(data, {'depth': 10})
        Computes: P(accuracy | do(depth = 10))
        """
        output = {}
        noise = {k: torch.randn(dataset_features.size(0), 1)
                 for k in self.mechanisms.keys()}

        # For intervened variables, ignore structural equation
        for var in self.graph.topological_sort():
            if var in intervention:
                output[var] = intervention[var] * torch.ones(dataset_features.size(0), 1)
            else:
                # Compute from parents + noise
                parents = self.graph.parents(var)
                parent_values = torch.cat([output[p] for p in parents], dim=-1)
                output[var] = self.mechanisms[var](parent_values) + noise[var]

        return output

    def counterfactual(self, observed, intervention):
        """
        Answer counterfactual queries

        Example: counterfactual(
            observed={'depth': 5, 'accuracy': 0.94},
            intervention={'depth': 10}
        )

        Returns: "What would accuracy be if depth had been 10?"
        """
        # Step 1: Abduction - infer noise
        noise = self._infer_noise(observed)

        # Step 2: Action - apply intervention
        intervened_output = self._forward_with_intervention(intervention, noise)

        # Step 3: Prediction - return counterfactual outcome
        return intervened_output
```

**Phase 4: Causal Search Algorithm** (2-3 weeks)
```python
# Add to gnn_nas/search/causal_search.py

class CausalArchitectureSearch:
    """
    Architecture search guided by causal understanding
    """

    def __init__(self, scm, predictor):
        self.scm = scm  # From Phase 3
        self.predictor = predictor  # From Phase 2

    def search(self, num_iterations=100):
        """
        Search using counterfactual reasoning
        """
        # Initialize with random architecture
        current_arch = self._random_architecture()
        best_arch = current_arch
        best_performance = self.predictor(current_arch)

        for i in range(num_iterations):
            # Generate candidate interventions
            interventions = self._generate_interventions(current_arch)

            # Evaluate each intervention using counterfactual reasoning
            candidates = []
            for intervention in interventions:
                # Counterfactual: "What if we made this change?"
                counterfactual_perf = self.scm.counterfactual(
                    observed={'architecture': current_arch,
                              'performance': best_performance},
                    intervention=intervention
                )
                candidates.append((intervention, counterfactual_perf))

            # Select most promising intervention
            best_intervention, predicted_perf = max(candidates,
                                                    key=lambda x: x[1])

            # Apply intervention to create new architecture
            new_arch = self._apply_intervention(current_arch, best_intervention)

            # Verify with predictor
            actual_perf = self.predictor(new_arch)

            # Update if better
            if actual_perf > best_performance:
                best_arch = new_arch
                best_performance = actual_perf
                current_arch = new_arch
            else:
                # Exploration: sometimes accept worse architectures
                if np.random.random() < self._exploration_prob(i):
                    current_arch = new_arch

        return best_arch, best_performance

    def explain(self, architecture):
        """
        Explain WHY this architecture performs well
        """
        performance = self.predictor(architecture)

        # Decompose into causal effects
        effects = {}

        # Marginal effect of each component
        for component in ['depth', 'width', 'skip_connections', 'operations']:
            # Intervention: remove this component
            baseline_arch = self._ablate_component(architecture, component)
            baseline_perf = self.predictor(baseline_arch)

            # Causal effect
            effects[component] = performance - baseline_perf

        # Mediation analysis: how much effect flows through training dynamics?
        mediator_analysis = self._mediation_analysis(architecture)

        return {
            'total_performance': performance,
            'component_effects': effects,
            'mediator_effects': mediator_analysis,
            'explanation': self._generate_natural_language_explanation(effects)
        }

    def _generate_natural_language_explanation(self, effects):
        """Generate human-readable explanation"""
        sorted_effects = sorted(effects.items(), key=lambda x: abs(x[1]), reverse=True)

        explanation = f"This architecture achieves high performance primarily because:\n"
        for component, effect in sorted_effects[:3]:
            if effect > 0:
                explanation += f"  - {component} contributes +{effect:.3f} to accuracy\n"
            else:
                explanation += f"  - Removing {component} would reduce accuracy by {abs(effect):.3f}\n"

        return explanation
```

---

### 7.3 Expected Research Contributions

**Contribution 1: Causal Understanding**
```
Question: WHY do skip connections improve performance?

Current Answer (Correlational):
"Architectures with skip connections have 5% higher accuracy on average."

Causal Answer:
"Skip connections → Improved gradient flow (effect size: +0.12 gradient magnitude)
                 → Faster convergence (effect size: -10 epochs)
                 → Better accuracy (+5%)

Counterfactual: Without skip connections, this 95% accuracy architecture
would achieve only 88% accuracy."
```

**Contribution 2: Generalizable Insights**
```
Discovered Causal Principles (from NAS-Bench-101):

1. Depth → Performance relationship is MEDIATED by gradient flow
   - Direct effect: +2% per layer
   - Indirect effect (through gradients): +3% per layer
   - Total effect: +5% per layer

2. Skip connections and batch norm have SYNERGISTIC causal effects
   - Skip alone: +3% accuracy
   - Batch norm alone: +2% accuracy
   - Both together: +7% accuracy (> sum of individual effects)

3. Width → Performance follows DIMINISHING RETURNS
   - Causal effect saturates at width=256
   - Beyond 256, width has SPURIOUS correlation (confounded by depth)
```

**Contribution 3: Architecture Design Principles**
```
Causal Design Rules:

1. IF dataset_size < 10k AND task_complexity > 0.7
   THEN add skip connections (causal effect: +8% accuracy)

2. IF depth > 20
   THEN use bottleneck structure (causal effect: -30% FLOPs, -1% accuracy)

3. IF gradient_variance > 0.5
   THEN add batch normalization (causal effect: 2x convergence speed)
```

---

### 7.4 Comparison: Correlational vs. Causal NAS

| Aspect | Correlational NAS (Current) | Causal NAS (Proposed) |
|--------|---------------------------|----------------------|
| **Question** | "What performs well?" | "WHY does it perform well?" |
| **Method** | Predict P(performance \| architecture) | Estimate P(performance \| do(architecture)) |
| **Output** | Performance score | Causal explanation + score |
| **Generalization** | Same distribution | Out-of-distribution via invariances |
| **Interpretability** | Black box | Mechanistic understanding |
| **Search Strategy** | Random/Evolutionary | Counterfactual-guided |
| **Robustness** | Sensitive to spurious correlations | Robust via causal invariances |
| **Transferability** | Limited | High (causal principles transfer) |

---

## 8. Research Opportunities

### 8.1 Immediate Opportunities (3-6 months)

**Opportunity 1: Causal Feature Discovery**
- **Task**: Apply NOTEARS to NAS-Bench-101 to discover causal graph
- **Difficulty**: Low (existing implementations)
- **Impact**: Medium (interpretability)
- **Publication**: Workshop paper

**Opportunity 2: CARL Implementation**
- **Task**: Implement CARL framework for your GNN predictor
- **Difficulty**: Medium (need to adapt to graph inputs)
- **Impact**: High (SOTA performance + interpretability)
- **Publication**: Conference paper (NeurIPS, ICML, ICLR)

**Opportunity 3: Counterfactual Search**
- **Task**: Implement counterfactual architecture search
- **Difficulty**: Medium
- **Impact**: High (novel search paradigm)
- **Publication**: Conference paper

---

### 8.2 Medium-term Opportunities (6-12 months)

**Opportunity 4: Full SCM for Architectures**
- **Task**: Learn complete structural causal model for NAS-Bench-101
- **Difficulty**: High
- **Impact**: Very High (answer all three levels of causal queries)
- **Publication**: Top-tier conference (NeurIPS, ICML)

**Opportunity 5: Invariant Architecture Principles**
- **Task**: Discover architecture design principles that are causally invariant across datasets
- **Difficulty**: High
- **Impact**: Very High (generalizable insights)
- **Publication**: Top-tier conference + potential textbook chapter

**Opportunity 6: Causal NAS Benchmark**
- **Task**: Create benchmark for evaluating causal NAS methods
- **Difficulty**: High
- **Impact**: Very High (enable research field)
- **Publication**: Datasets & Benchmarks track (NeurIPS)

---

### 8.3 Long-term Opportunities (1-2 years)

**Opportunity 7: Unified Causal NAS Theory**
- **Task**: Develop theoretical framework unifying all causal approaches to NAS
- **Difficulty**: Very High (requires deep theory)
- **Impact**: Foundational
- **Publication**: Journal (JMLR, PAMI) or NeurIPS Outstanding Paper

**Opportunity 8: Causal Explanations for Architecture Design**
- **Task**: Build system that explains architecture design decisions using causal reasoning
- **Difficulty**: Very High
- **Impact**: Transformative (change how we design networks)
- **Publication**: Multiple papers + potential startup

**Opportunity 9: Cross-Domain Causal Transfer**
- **Task**: Transfer causal architecture principles from vision to NLP to robotics
- **Difficulty**: Very High
- **Impact**: Field-defining
- **Publication**: Science/Nature/PNAS

---

### 8.4 Open Research Questions

1. **Identifiability**: Under what conditions can we uniquely identify causal effects in architecture-performance relationships?

2. **Transportability**: Which causal relationships discovered in NAS-Bench-101 transfer to other search spaces?

3. **Sufficiency**: Is the causal graph sufficient, or do we need continuous structural equations?

4. **Time**: How do causal relationships evolve during training? (Time-varying causality)

5. **Multi-objective**: How to extend causal NAS to multi-objective optimization (accuracy + latency + energy)?

6. **Meta-causality**: Can we learn **how to do causal NAS** from data? (Meta-learning + causality)

---

## 9. Practical Implementation Guide

### 9.1 Quick Start: Add Causal Discovery to Your Project

**Step 1**: Install causal discovery tools
```bash
pip install causalnex  # Bayesian network learning
pip install cdt        # Causal Discovery Toolbox
pip install dowhy      # Causal inference
```

**Step 2**: Extract causal variables from NAS-Bench-101
```python
# scripts/extract_causal_variables.py

import numpy as np
import pandas as pd
from gnn_nas.data import load_nasbench

def extract_causal_variables():
    """Extract variables for causal analysis"""

    # Load NAS-Bench-101
    nasbench = load_nasbench('data/raw/nasbench_full.tfrecord')

    data = []
    for arch_hash in nasbench.hash_iterator():
        metadata = nasbench.get_metrics_from_hash(arch_hash)

        # Architecture features
        matrix, ops = nasbench.get_architecture(arch_hash)
        depth = compute_depth(matrix)
        width = compute_width(matrix)
        has_skip = has_skip_connections(matrix)
        num_conv = count_operations(ops, 'conv')
        num_pool = count_operations(ops, 'pool')

        # Performance
        accuracy = np.mean([m['final_test_accuracy'] for m in metadata])
        train_time = np.mean([m['final_training_time'] for m in metadata])

        # Training dynamics (if available)
        gradient_norm = compute_gradient_norm(metadata)
        loss_curve_slope = compute_loss_slope(metadata)

        data.append({
            'depth': depth,
            'width': width,
            'has_skip': has_skip,
            'num_conv': num_conv,
            'num_pool': num_pool,
            'gradient_norm': gradient_norm,
            'loss_slope': loss_curve_slope,
            'accuracy': accuracy,
            'train_time': train_time
        })

    df = pd.DataFrame(data)
    df.to_csv('data/processed/causal_variables.csv', index=False)
    return df
```

**Step 3**: Discover causal graph
```python
# scripts/discover_causal_graph.py

from causalnex.structure import notears
from causalnex.structure import StructureModel
import pandas as pd

# Load data
df = pd.read_csv('data/processed/causal_variables.csv')

# Learn causal structure
sm = notears.from_pandas(df,
                         max_iter=100,
                         w_threshold=0.3)  # Threshold for edge inclusion

# Visualize
from causalnex.plots import plot_structure
plot_structure(sm,
               graph_attributes={'size': 10},
               all_node_attributes={'size': 500})

# Save
sm.to_json('experiments/causal_graph.json')
```

**Step 4**: Estimate causal effects
```python
# scripts/estimate_causal_effects.py

import dowhy
from dowhy import CausalModel

# Load data and causal graph
df = pd.read_csv('data/processed/causal_variables.csv')
causal_graph = load_json('experiments/causal_graph.json')

# Create causal model
model = CausalModel(
    data=df,
    treatment='has_skip',  # Intervention variable
    outcome='accuracy',    # Outcome variable
    graph=causal_graph
)

# Identify causal effect
identified_estimand = model.identify_effect()
print(identified_estimand)

# Estimate causal effect
estimate = model.estimate_effect(
    identified_estimand,
    method_name="backdoor.linear_regression"
)

print(f"Causal effect of skip connections: {estimate.value:.4f}")
print(f"95% CI: [{estimate.confidence_intervals[0]:.4f}, "
      f"{estimate.confidence_intervals[1]:.4f}]")

# Refutation tests
refutation = model.refute_estimate(
    identified_estimand,
    estimate,
    method_name="random_common_cause"
)
print(refutation)
```

---

### 9.2 Integration with Existing Training Script

**Modify**: `scripts/train_nasbench101.py`

```python
# Add causal learning alongside standard training

from gnn_nas.causal import CausalGraphLearner, CausalRepresentationLearner

def main():
    # ... existing setup ...

    # Standard GNN training
    trainer = Trainer(model, train_loader, val_loader, test_loader)
    history = trainer.train(num_epochs=100)

    # NEW: Causal analysis
    print("\n" + "="*50)
    print("CAUSAL ANALYSIS")
    print("="*50)

    # 1. Discover causal graph
    causal_learner = CausalGraphLearner(method='notears')
    causal_graph = causal_learner.fit(train_loader)
    causal_learner.visualize(save_path='experiments/causal_graph.png')

    # 2. Estimate causal effects
    effects = {}
    for arch_component in ['depth', 'width', 'skip_connections']:
        effect = causal_learner.estimate_effect(
            treatment=arch_component,
            outcome='accuracy'
        )
        effects[arch_component] = effect
        print(f"Causal effect of {arch_component}: {effect:.4f}")

    # 3. Save results
    save_json(effects, 'experiments/causal_effects.json')

    # 4. Generate report
    generate_causal_report(causal_graph, effects,
                          save_path='experiments/CAUSAL_REPORT.md')
```

---

## 10. References and Further Reading

### Key Papers by Topic

#### Causal Discovery
- [Causal-aware Graph Neural Architecture Search under Distribution Shifts (KDD 2025)](https://dl.acm.org/doi/10.1145/3711896.3736873)
- [DAGs with NO TEARS (NeurIPS 2018)](https://github.com/xunzheng/notears)
- [CASTLE: Regularization via Auxiliary Causal Graph Discovery (NeurIPS 2020)](https://arxiv.org/abs/2009.13180)
- [Deep learning of causal structures in high dimensions (Nature MI 2023)](https://www.nature.com/articles/s42256-023-00744-z)

#### Do-Calculus and Interventions
- [The Seven Tools of Causal Inference (CACM 2019)](https://ftp.cs.ucla.edu/pub/stat_ser/r481.pdf)
- [Frontdoor adjustment for causal inference](https://arelbundock.com/posts/frontdoor/index.html)
- [CausalTrail: Testing hypothesis using causal Bayesian networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC4743151/)

#### Counterfactual Reasoning
- [Neural Causal Models for Counterfactual](https://causalai.net/r87.pdf)
- [Causal Mediation Analysis for Interpreting Neural NLP](https://ar5iv.labs.arxiv.org/html/2004.12265)

#### Structural Causal Models
- [Interpretable Neural Causal Models with TRAM-DAGs](https://arxiv.org/abs/2503.16206)
- [DAG-GNN: DAG Structure Learning](https://arxiv.org/pdf/1904.10098)

#### Causal Representation Learning
- [CARL: Causality-guided Architecture Representation Learning](https://arxiv.org/html/2506.04001)
- [Towards Causal Representation Learning](https://arxiv.org/pdf/2102.11107)
- [Invariant Risk Minimization](https://arxiv.org/abs/1907.02893)
- [NeurIPS: Why causal-representation learning may be the future of AI](https://www.amazon.science/blog/neurips-why-causal-representation-learning-may-be-the-future-of-ai)

#### Instrumental Variables
- [Instrumental Variable Value Iteration](https://www.jmlr.org/papers/volume25/22-0965/22-0965.pdf)
- [Learning Deep Features in Instrumental Variable Regression](https://openreview.net/pdf?id=sy4Kg_ZQmS7)
- [Instrumental variables as bias amplifiers](https://pmc.ncbi.nlm.nih.gov/articles/PMC5636691/)

#### Mediation Analysis
- [Bayesian network mediation analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC10131252/)
- [Generative adversarial mediation network (GAMN)](https://www.sciencedirect.com/science/article/abs/pii/S0950705123008675)

#### Meta-Learning and Transfer
- [Transfer Learning for Causal Effect Estimation](https://arxiv.org/html/2305.09126)
- [Empirical Analysis of Model Selection for Heterogeneous Causal Effect Estimation](https://arxiv.org/html/2211.01939)

### Software Libraries

- **DoWhy**: Causal inference library (Microsoft Research)
- **CausalNex**: Bayesian network and causal inference (QuantumBlack, McKinsey)
- **CausalML**: Meta-learners for causal effect estimation (Uber)
- **Causal Discovery Toolbox (CDT)**: Comprehensive causal discovery algorithms
- **EconML**: Heterogeneous treatment effects (Microsoft Research)

---

## 11. Conclusion

### Key Insights

1. **Largely Unexplored**: Causal inference for NAS is in its infancy, with immense research potential

2. **Multiple Entry Points**: Can start with causal discovery, representation learning, or counterfactual reasoning

3. **Complementary to Current Work**: Enhances (doesn't replace) GNN-based performance prediction

4. **Practical Benefits**:
   - Better generalization (via invariances)
   - Interpretability (understand WHY)
   - Robustness (adjust for confounding)
   - Transferability (causal principles transfer across domains)

### Recommended Starting Point

**For your project**, I recommend starting with **Phase 1-2** (Causal Discovery + Representation Learning):

1. Apply NOTEARS to discover causal relationships in NAS-Bench-101
2. Implement CARL-style feature disentanglement in your GNN predictor
3. Compare against baseline to show improved generalization

This provides:
- **Low risk** (doesn't require major codebase changes)
- **High impact** (interpretability + performance)
- **Publication potential** (novel application to NAS)
- **Foundation** for future causal work

### Final Thought

> "The goal is not just to predict WHICH architectures perform well,
> but to understand WHY they perform well.
> Causal inference is the key to this understanding."

This shift from correlation to causation could be **transformative** for Neural Architecture Search, moving the field from black-box optimization to principled, mechanistic understanding of architecture design.

---

**Document prepared by**: Claude (Anthropic)
**For project**: GNN-based Neural Architecture Search
**Date**: 2026-01-04
