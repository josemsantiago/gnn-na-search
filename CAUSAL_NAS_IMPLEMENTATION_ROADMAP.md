# Causal NAS Implementation Roadmap

**Practical guide to implementing causal inference in your GNN-NAS project**

---

## Overview

This roadmap provides a **phased approach** to adding causal inference capabilities to your existing GNN-based NAS performance predictor. Each phase builds on the previous, allowing you to stop at any point with a publishable result.

**Total Timeline**: 3-6 months for full implementation
**Minimum Viable Addition**: 2-3 weeks (Phase 1)

---

## Phase 0: Preparation (1 week)

### Goal
Set up infrastructure for causal analysis

### Tasks

#### 1. Install Causal Inference Libraries
```bash
# Core libraries
pip install dowhy           # Causal inference
pip install causalnex       # Bayesian networks
pip install econml          # Meta-learners
pip install cdt             # Causal Discovery Toolbox

# Supporting libraries
pip install pgmpy           # Probabilistic graphical models
pip install networkx        # Graph visualization
pip install graphviz        # DOT language support
```

#### 2. Create Directory Structure
```bash
mkdir -p gnn_nas/causal
mkdir -p experiments/causal_analysis
mkdir -p experiments/causal_analysis/graphs
mkdir -p experiments/causal_analysis/reports
```

#### 3. Extract Causal Variables from NAS-Bench-101
Create: `/home/user/gnn-na-search/scripts/extract_causal_data.py`

```python
"""
Extract causal variables from NAS-Bench-101 for analysis
"""
import numpy as np
import pandas as pd
from nasbench import api
import pickle

def load_nasbench(filepath):
    """Load NAS-Bench-101 dataset"""
    return api.NASBench(filepath)

def compute_architecture_features(matrix, ops):
    """Extract architectural features"""
    features = {}

    # Basic structure
    features['depth'] = compute_depth(matrix)
    features['width'] = np.sum(matrix, axis=0).max()  # Max fan-in
    features['num_nodes'] = len(ops)
    features['num_edges'] = np.sum(matrix)

    # Skip connections
    features['has_skip'] = has_skip_connections(matrix)
    features['num_skip'] = count_skip_connections(matrix)

    # Operation composition
    features['num_conv3x3'] = ops.count('conv3x3-bn-relu')
    features['num_conv1x1'] = ops.count('conv1x1-bn-relu')
    features['num_maxpool'] = ops.count('maxpool3x3')

    # Topological features
    features['avg_path_length'] = compute_avg_path_length(matrix)
    features['diameter'] = compute_diameter(matrix)

    return features

def compute_depth(matrix):
    """Compute depth (longest path from input to output)"""
    n = len(matrix)
    dist = np.zeros(n)
    for i in range(n):
        for j in range(i+1, n):
            if matrix[i, j]:
                dist[j] = max(dist[j], dist[i] + 1)
    return int(dist[-1])

def has_skip_connections(matrix):
    """Check if architecture has skip connections"""
    for i in range(len(matrix)):
        for j in range(i+2, len(matrix)):  # Skip at least one node
            if matrix[i, j]:
                return True
    return False

def extract_training_dynamics(metrics):
    """Extract training dynamics from metrics"""
    dynamics = {}

    # Get learning curves
    train_acc = metrics[0]['train_accuracy']
    val_acc = metrics[0]['validation_accuracy']

    # Compute statistics
    dynamics['final_train_acc'] = train_acc
    dynamics['final_val_acc'] = val_acc
    dynamics['train_time'] = metrics[0]['training_time']

    # Convergence speed (if we have curve data)
    # dynamics['convergence_epoch'] = find_convergence_epoch(learning_curve)
    # dynamics['learning_rate_sensitivity'] = compute_lr_sensitivity(metrics)

    return dynamics

def extract_all_data(nasbench_path, output_path, sample_size=None):
    """
    Extract all causal variables from NAS-Bench-101

    Args:
        nasbench_path: Path to NAS-Bench-101 tfrecord
        output_path: Where to save CSV
        sample_size: If not None, randomly sample this many architectures
    """
    # Load NAS-Bench-101
    nasbench = load_nasbench(nasbench_path)

    data = []
    hash_iter = nasbench.hash_iterator()

    # Optionally sample
    if sample_size:
        all_hashes = list(hash_iter)
        sampled_hashes = np.random.choice(all_hashes, size=sample_size, replace=False)
    else:
        sampled_hashes = hash_iter

    for i, arch_hash in enumerate(sampled_hashes):
        if i % 1000 == 0:
            print(f"Processing architecture {i}...")

        # Get architecture
        matrix, ops = nasbench.get_matrix_and_ops(arch_hash)

        # Get metrics (multiple runs)
        metrics = nasbench.query(arch_hash)

        # Extract features
        arch_features = compute_architecture_features(matrix, ops)
        training_features = extract_training_dynamics(metrics)

        # Combine
        row = {
            'hash': arch_hash,
            **arch_features,
            **training_features,
            'test_accuracy': metrics['test_accuracy'],
            'validation_accuracy': metrics['validation_accuracy'],
            'training_time': metrics['training_time'],
        }

        data.append(row)

    # Create DataFrame
    df = pd.DataFrame(data)

    # Save
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} architectures to {output_path}")

    return df

if __name__ == '__main__':
    # Extract data
    df = extract_all_data(
        nasbench_path='data/raw/nasbench_only108.tfrecord',
        output_path='data/processed/causal_variables.csv',
        sample_size=10000  # Start with 10k for faster iteration
    )

    # Print summary statistics
    print("\nSummary Statistics:")
    print(df.describe())
```

**Deliverable**: `data/processed/causal_variables.csv`

---

## Phase 1: Causal Discovery (2-3 weeks)

### Goal
Discover causal relationships between architectural features and performance

### Expected Output
- Causal graph showing architecture-performance relationships
- Quantified causal effects of each architectural component
- Visualizations and interpretations
- **Publishable**: Workshop paper or technical report

### Implementation

#### 1.1 Create Causal Discovery Module
Create: `/home/user/gnn-na-search/gnn_nas/causal/__init__.py`

```python
"""
Causal inference module for NAS
"""
from .discovery import CausalGraphDiscovery
from .estimation import CausalEffectEstimator
from .visualization import plot_causal_graph, generate_report

__all__ = [
    'CausalGraphDiscovery',
    'CausalEffectEstimator',
    'plot_causal_graph',
    'generate_report'
]
```

#### 1.2 Implement Causal Graph Discovery
Create: `/home/user/gnn-na-search/gnn_nas/causal/discovery.py`

```python
"""
Causal graph discovery for architectures
"""
import numpy as np
import pandas as pd
from causalnex.structure import notears
from causalnex.structure.structuremodel import StructureModel
import networkx as nx

class CausalGraphDiscovery:
    """Discover causal relationships in architecture-performance data"""

    def __init__(self, method='notears', **kwargs):
        """
        Args:
            method: 'notears', 'pc', or 'ges'
            **kwargs: Method-specific parameters
        """
        self.method = method
        self.kwargs = kwargs
        self.graph = None
        self.data = None

    def fit(self, data, target='test_accuracy'):
        """
        Discover causal graph from data

        Args:
            data: DataFrame with architectural features and performance
            target: Target variable (usually performance metric)

        Returns:
            StructureModel: Discovered causal graph
        """
        self.data = data
        self.target = target

        # Select relevant columns
        feature_cols = [
            'depth', 'width', 'num_edges', 'has_skip', 'num_skip',
            'num_conv3x3', 'num_conv1x1', 'num_maxpool',
            'avg_path_length', target
        ]

        df = data[feature_cols].copy()

        # Discretize if needed (for some methods)
        if self.method in ['pc']:
            df = self._discretize(df)

        # Discover structure
        if self.method == 'notears':
            self.graph = self._notears(df)
        elif self.method == 'pc':
            self.graph = self._pc(df)
        elif self.method == 'ges':
            self.graph = self._ges(df)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        return self.graph

    def _notears(self, df):
        """NOTEARS structure learning"""
        sm = notears.from_pandas(
            df,
            max_iter=self.kwargs.get('max_iter', 100),
            h_tol=self.kwargs.get('h_tol', 1e-8),
            w_threshold=self.kwargs.get('w_threshold', 0.3)
        )
        return sm

    def _pc(self, df):
        """PC algorithm"""
        from cdt.causality.graph import PC
        pc = PC()
        graph = pc.predict(df)
        return StructureModel(graph.edges())

    def _ges(self, df):
        """GES algorithm"""
        from cdt.causality.graph import GES
        ges = GES()
        graph = ges.predict(df)
        return StructureModel(graph.edges())

    def get_parents(self, node):
        """Get parents of a node in causal graph"""
        return list(self.graph.predecessors(node))

    def get_children(self, node):
        """Get children of a node in causal graph"""
        return list(self.graph.successors(node))

    def get_causal_order(self):
        """Get topological ordering of variables"""
        return list(nx.topological_sort(self.graph))

    def summary(self):
        """Print summary of discovered causal graph"""
        print("Causal Graph Summary")
        print("=" * 50)
        print(f"Method: {self.method}")
        print(f"Nodes: {self.graph.number_of_nodes()}")
        print(f"Edges: {self.graph.number_of_edges()}")
        print("\nCausal relationships:")

        for node in self.graph.nodes():
            parents = self.get_parents(node)
            if parents:
                print(f"  {node} ← {parents}")

        print("\nDirect causes of performance:")
        perf_parents = self.get_parents(self.target)
        print(f"  {perf_parents}")
```

#### 1.3 Implement Causal Effect Estimation
Create: `/home/user/gnn-na-search/gnn_nas/causal/estimation.py`

```python
"""
Causal effect estimation for architectures
"""
import pandas as pd
import numpy as np
import dowhy
from dowhy import CausalModel

class CausalEffectEstimator:
    """Estimate causal effects of architectural choices"""

    def __init__(self, causal_graph):
        """
        Args:
            causal_graph: StructureModel from CausalGraphDiscovery
        """
        self.graph = causal_graph
        self.effects = {}

    def estimate_effect(self, data, treatment, outcome,
                       method='backdoor.linear_regression'):
        """
        Estimate causal effect of treatment on outcome

        Args:
            data: DataFrame with variables
            treatment: Treatment variable (e.g., 'has_skip')
            outcome: Outcome variable (e.g., 'test_accuracy')
            method: Estimation method

        Returns:
            dict: Causal effect estimate with confidence intervals
        """
        # Convert graph to DOT format for DoWhy
        graph_dot = self._graph_to_dot()

        # Create causal model
        model = CausalModel(
            data=data,
            treatment=treatment,
            outcome=outcome,
            graph=graph_dot
        )

        # Identify causal effect
        identified_estimand = model.identify_effect()

        # Estimate effect
        estimate = model.estimate_effect(
            identified_estimand,
            method_name=method
        )

        # Refutation tests
        refute_random = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="random_common_cause"
        )

        refute_placebo = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="placebo_treatment_refuter"
        )

        # Store result
        result = {
            'treatment': treatment,
            'outcome': outcome,
            'effect': estimate.value,
            'stderr': estimate.get_standard_error() if hasattr(estimate, 'get_standard_error') else None,
            'estimand': str(identified_estimand),
            'refutation_random': refute_random.new_effect,
            'refutation_placebo': refute_placebo.new_effect
        }

        self.effects[f"{treatment} -> {outcome}"] = result

        return result

    def estimate_all_effects(self, data, outcome='test_accuracy'):
        """
        Estimate causal effects of all direct causes of outcome

        Args:
            data: DataFrame
            outcome: Target variable

        Returns:
            dict: All causal effects
        """
        # Get direct causes of outcome
        direct_causes = list(self.graph.predecessors(outcome))

        print(f"Estimating effects of {len(direct_causes)} direct causes...")

        all_effects = {}
        for treatment in direct_causes:
            print(f"  Estimating effect of {treatment}...")
            try:
                effect = self.estimate_effect(data, treatment, outcome)
                all_effects[treatment] = effect
            except Exception as e:
                print(f"    Failed: {e}")

        return all_effects

    def _graph_to_dot(self):
        """Convert NetworkX graph to DOT format"""
        import io
        from networkx.drawing.nx_agraph import write_dot

        # Write to string
        dot_str = io.StringIO()
        write_dot(self.graph, dot_str)
        return dot_str.getvalue()

    def summary(self, effects=None):
        """Print summary of causal effects"""
        if effects is None:
            effects = self.effects

        print("\nCausal Effect Estimates")
        print("=" * 70)
        print(f"{'Treatment':<20} {'Effect':<12} {'Std Err':<12} {'Robust?':<10}")
        print("-" * 70)

        for name, result in effects.items():
            robust = "✓" if abs(result['refutation_random']) < 0.05 else "✗"
            stderr_str = f"{result['stderr']:.4f}" if result['stderr'] else "N/A"

            print(f"{result['treatment']:<20} {result['effect']:>10.4f}  "
                  f"{stderr_str:<12} {robust:<10}")
```

#### 1.4 Create Analysis Script
Create: `/home/user/gnn-na-search/scripts/run_causal_discovery.py`

```python
"""
Run causal discovery analysis on NAS-Bench-101
"""
import pandas as pd
from gnn_nas.causal import CausalGraphDiscovery, CausalEffectEstimator
from gnn_nas.causal.visualization import plot_causal_graph, generate_report

def main():
    print("=" * 70)
    print("CAUSAL DISCOVERY FOR NEURAL ARCHITECTURE SEARCH")
    print("=" * 70)

    # Load data
    print("\n[1/4] Loading data...")
    data = pd.read_csv('data/processed/causal_variables.csv')
    print(f"Loaded {len(data)} architectures")

    # Discover causal graph
    print("\n[2/4] Discovering causal graph...")
    discovery = CausalGraphDiscovery(method='notears', w_threshold=0.3)
    graph = discovery.fit(data, target='test_accuracy')
    discovery.summary()

    # Visualize graph
    print("\n[3/4] Visualizing causal graph...")
    plot_causal_graph(
        graph,
        output_path='experiments/causal_analysis/graphs/causal_graph.png',
        highlight_nodes=['test_accuracy']
    )

    # Estimate causal effects
    print("\n[4/4] Estimating causal effects...")
    estimator = CausalEffectEstimator(graph)
    effects = estimator.estimate_all_effects(data, outcome='test_accuracy')
    estimator.summary(effects)

    # Generate report
    print("\nGenerating report...")
    generate_report(
        graph=graph,
        effects=effects,
        output_path='experiments/causal_analysis/reports/CAUSAL_ANALYSIS_REPORT.md'
    )

    print("\n✓ Analysis complete!")
    print(f"  - Graph: experiments/causal_analysis/graphs/causal_graph.png")
    print(f"  - Report: experiments/causal_analysis/reports/CAUSAL_ANALYSIS_REPORT.md")

if __name__ == '__main__':
    main()
```

**Run**:
```bash
python scripts/run_causal_discovery.py
```

### Expected Results (Phase 1)

1. **Causal Graph**: Visual representation showing which architectural choices causally affect performance

2. **Quantified Effects**:
   ```
   Direct Causal Effects on Test Accuracy:
   - skip_connections:  +0.034 ± 0.003
   - depth:             +0.012 ± 0.002 (per layer)
   - width:             +0.008 ± 0.002 (per unit)
   - num_conv3x3:       +0.005 ± 0.001
   ```

3. **Insights**:
   - Which features have DIRECT vs. INDIRECT effects
   - Which correlations are SPURIOUS (confounded)
   - Mediating pathways (e.g., depth → gradient flow → accuracy)

### Publication Potential (Phase 1)
- **Workshop Paper**: "Causal Discovery for Neural Architecture Search"
- **Appendix**: Add to main NAS paper as additional analysis
- **Technical Report**: Internal documentation

---

## Phase 2: Causal Representation Learning (3-4 weeks)

### Goal
Enhance GNN predictor with causally-informed representations

### Expected Output
- GNN model that separates causal from spurious features
- Improved generalization to out-of-distribution search spaces
- **Publishable**: Conference paper (ICLR/NeurIPS/ICML)

### Implementation

#### 2.1 Implement CARL-style Feature Disentanglement
Create: `/home/user/gnn-na-search/gnn_nas/models/causal_gin.py`

```python
"""
GNN with causal representation learning
"""
import torch
import torch.nn as nn
from .gin import GINPredictor

class CausalGINPredictor(GINPredictor):
    """
    GNN predictor with causally-informed representations

    Separates architectural features into:
    - Critical (causal): Features causally related to performance
    - Redundant (spurious): Features correlationally but not causally related
    """

    def __init__(self, causal_graph, critical_dim=32, redundant_dim=32, **kwargs):
        super().__init__(**kwargs)

        self.causal_graph = causal_graph
        self.critical_dim = critical_dim
        self.redundant_dim = redundant_dim

        # Feature disentanglement
        self.critical_extractor = nn.Sequential(
            nn.Linear(self.hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, critical_dim)
        )

        self.redundant_extractor = nn.Sequential(
            nn.Linear(self.hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, redundant_dim)
        )

        # Performance predictor (uses both critical and redundant)
        self.performance_predictor = nn.Sequential(
            nn.Linear(critical_dim + redundant_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)
        )

        # Invariant classifier (uses only critical)
        self.invariant_classifier = nn.Linear(critical_dim, 1)

    def forward(self, batch, return_features=False):
        """
        Forward pass with feature disentanglement

        Returns:
            dict with keys:
            - 'performance': Predicted performance
            - 'critical': Critical (causal) features
            - 'redundant': Redundant (spurious) features
        """
        # Standard GNN encoding
        h = super().forward(batch, return_embeddings=True)  # Get embeddings

        # Disentangle into critical and redundant
        critical_features = self.critical_extractor(h)
        redundant_features = self.redundant_extractor(h)

        # Performance prediction (uses both)
        combined = torch.cat([critical_features, redundant_features], dim=-1)
        performance = self.performance_predictor(combined)

        output = {
            'performance': performance.squeeze(),
            'critical': critical_features,
            'redundant': redundant_features
        }

        if return_features:
            output['embedding'] = h

        return output

    def compute_loss(self, outputs, targets, environments=None, lambda_inv=1.0):
        """
        Compute loss with invariance penalty

        Args:
            outputs: Model outputs (dict)
            targets: True performance values
            environments: Environment labels (e.g., different datasets)
            lambda_inv: Weight for invariance penalty
        """
        # Standard prediction loss
        pred_loss = nn.functional.mse_loss(outputs['performance'], targets)

        # Invariance penalty (IRM-style)
        if environments is not None:
            inv_loss = self._compute_invariance_penalty(
                outputs['critical'],
                targets,
                environments
            )
            total_loss = pred_loss + lambda_inv * inv_loss
        else:
            total_loss = pred_loss
            inv_loss = torch.tensor(0.0)

        return {
            'total': total_loss,
            'prediction': pred_loss,
            'invariance': inv_loss
        }

    def _compute_invariance_penalty(self, critical_features, targets, environments):
        """
        Compute IRM-style invariance penalty

        Encourages optimal classifier to be the same across environments
        """
        penalty = 0.0
        num_envs = 0

        for env in torch.unique(environments):
            # Get data for this environment
            mask = (environments == env)
            critical_env = critical_features[mask]
            targets_env = targets[mask]

            if len(targets_env) < 2:  # Need at least 2 samples
                continue

            # Prediction for this environment
            pred_env = self.invariant_classifier(critical_env).squeeze()
            loss_env = nn.functional.mse_loss(pred_env, targets_env)

            # Gradient of loss w.r.t. classifier
            grad_norm = 0.0
            for param in self.invariant_classifier.parameters():
                if param.grad is not None:
                    param.grad.zero_()

            loss_env.backward(retain_graph=True)

            for param in self.invariant_classifier.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.pow(2).sum()

            penalty += grad_norm
            num_envs += 1

        return penalty / max(num_envs, 1)
```

#### 2.2 Update Training Script
Modify: `/home/user/gnn-na-search/scripts/train_nasbench101.py`

```python
# Add imports
from gnn_nas.models.causal_gin import CausalGINPredictor
from gnn_nas.causal import CausalGraphDiscovery

def train_with_causal_learning():
    """Train GNN with causal representation learning"""

    # Load data
    train_loader, val_loader, test_loader = create_data_loaders(...)

    # Discover causal graph
    print("Discovering causal graph...")
    data_df = load_causal_data()
    discovery = CausalGraphDiscovery(method='notears')
    causal_graph = discovery.fit(data_df)

    # Create causal model
    model = CausalGINPredictor(
        causal_graph=causal_graph,
        input_dim=14,
        hidden_dim=128,
        num_layers=5,
        critical_dim=32,
        redundant_dim=32
    )

    # Training loop with invariance
    for epoch in range(num_epochs):
        for batch in train_loader:
            outputs = model(batch)

            # Compute loss with invariance penalty
            loss_dict = model.compute_loss(
                outputs,
                batch.y,
                environments=batch.dataset_id,  # If available
                lambda_inv=0.1
            )

            loss_dict['total'].backward()
            optimizer.step()

        # Validation
        val_metrics = evaluate(model, val_loader)
        print(f"Epoch {epoch}: Val Spearman = {val_metrics['spearman']:.4f}")

    return model
```

### Expected Results (Phase 2)

1. **Improved Generalization**:
   ```
   Baseline GNN: 0.92 Spearman (in-distribution)
                 0.78 Spearman (out-of-distribution)

   Causal GNN:   0.91 Spearman (in-distribution)  [-0.01]
                 0.87 Spearman (out-of-distribution)  [+0.09]
   ```

2. **Interpretable Features**:
   - Can identify which architectural choices are **causally** important
   - Visualize separation of causal vs. spurious features

3. **Robustness**:
   - More robust to distribution shift
   - Better transfer to new search spaces

### Publication Potential (Phase 2)
- **Conference Paper**: "Causal Representation Learning for Neural Architecture Search"
- **Venue**: ICLR, NeurIPS, ICML (main track)

---

## Phase 3: Structural Causal Model (4-6 weeks)

### Goal
Build complete generative causal model of architectures

### Expected Output
- SCM that can answer observational, interventional, and counterfactual queries
- Counterfactual architecture search algorithm
- **Publishable**: Top-tier conference paper

### Implementation

See detailed implementation in main research document.

Key components:
1. Architecture SCM with structural equations
2. Intervention mechanism (do-calculus)
3. Counterfactual inference (abduction-action-prediction)
4. Counterfactual-guided search algorithm

### Expected Results (Phase 3)

1. **Causal Understanding**:
   - Explain WHY architectures perform well
   - Answer "what if" questions
   - Decompose effects into direct/indirect pathways

2. **Better Search**:
   - Counterfactual search outperforms random/evolutionary
   - Fewer evaluations needed to find good architectures

3. **Transferable Insights**:
   - Discover architecture design principles
   - Transfer to new domains

### Publication Potential (Phase 3)
- **Top Conference**: NeurIPS/ICML (strong accept)
- **Journal**: JMLR, PAMI

---

## Testing and Validation

### For Each Phase

1. **Unit Tests**:
   ```python
   # tests/test_causal.py

   def test_causal_discovery():
       # Test graph discovery
       data = load_test_data()
       discovery = CausalGraphDiscovery()
       graph = discovery.fit(data)
       assert graph.number_of_nodes() > 0
       assert 'test_accuracy' in graph.nodes()

   def test_causal_effect_estimation():
       # Test effect estimation
       data = load_test_data()
       estimator = CausalEffectEstimator(known_graph)
       effect = estimator.estimate_effect(data, 'depth', 'accuracy')
       assert 'effect' in effect
       assert isinstance(effect['effect'], float)
   ```

2. **Integration Tests**:
   - End-to-end causal pipeline
   - Check consistency with correlational results
   - Validate on synthetic data with known ground truth

3. **Validation**:
   - Refutation tests (placebo, random common cause)
   - Sensitivity analysis
   - Cross-validation

---

## Troubleshooting

### Common Issues

**Issue 1: "Causal graph has cycles"**
```
Solution: Increase w_threshold in NOTEARS or use DAG constraint
```

**Issue 2: "Cannot identify causal effect"**
```
Solution: Check if backdoor criterion is satisfied
          Add common causes to graph
```

**Issue 3: "Invariance penalty too high"**
```
Solution: Reduce lambda_inv parameter
          Check environment labels are correct
```

**Issue 4: "Weak instrumental variable"**
```
Solution: Check F-statistic (should be > 10)
          Find stronger instrument
```

---

## Success Metrics

### Phase 1 Success
- ✓ Causal graph with >5 edges discovered
- ✓ At least 3 significant causal effects identified (p < 0.05)
- ✓ Refutation tests pass
- ✓ Report generated

### Phase 2 Success
- ✓ Out-of-distribution Spearman >0.85
- ✓ Improvement >0.05 over baseline
- ✓ Feature disentanglement works (can separate causal/spurious)
- ✓ Ablation studies confirm benefit

### Phase 3 Success
- ✓ Can answer counterfactual queries
- ✓ Counterfactual search finds top-10 architectures with <500 samples
- ✓ Explanations are interpretable and actionable
- ✓ Published in top venue

---

## Timeline Summary

```
Week 1:     Preparation (install libraries, extract data)
Week 2-3:   Phase 1 - Causal Discovery
Week 4-7:   Phase 2 - Causal Representation Learning
Week 8-13:  Phase 3 - Structural Causal Model
Week 14+:   Paper writing and submission
```

**Total**: 14-16 weeks for complete implementation + paper

---

## Next Steps

1. **Start with Phase 0 immediately**
   - Install libraries today
   - Extract causal variables this week

2. **Run Phase 1 analysis**
   - Quick validation of causal approach
   - Generate first results within 2-3 weeks

3. **Evaluate before Phase 2**
   - Assess if results are promising
   - Decide whether to proceed to full implementation

4. **Iterate and publish**
   - Phase 1 → Workshop paper
   - Phase 2 → Conference paper
   - Phase 3 → Top-tier venue

---

**Roadmap Version 1.0**
**Last Updated**: 2026-01-04
**Status**: Ready for Implementation
