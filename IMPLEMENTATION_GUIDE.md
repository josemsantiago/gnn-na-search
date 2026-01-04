# Spectral Graph Theory Features - Implementation Guide

## Quick Start

### 1. Installation Requirements
```bash
# Required packages (likely already installed)
pip install numpy scipy networkx scikit-learn

# For PyTorch Geometric (already in project)
pip install torch torch-geometric
```

### 2. Basic Usage

```python
from gnn_nas.data.spectral_features import extract_basic_spectral_features
import numpy as np

# Your architecture adjacency matrix (NAS-Bench-101 format)
adjacency_matrix = np.array([
    [0, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0],
])

# Extract 15-20 basic spectral features
features = extract_basic_spectral_features(adjacency_matrix)

print(f"Fiedler Value: {features['fiedler_value']}")
print(f"Spectral Gap: {features['spectral_gap']}")
print(f"Heat Kernel Persistence: {features['heat_kernel_persistence']}")
```

### 3. Integration with Existing Graph Converter

```python
# In gnn_nas/data/graph_converter.py

from gnn_nas.data.spectral_features import SpectralFeatureExtractor

class ArchitectureGraph:
    def __init__(self, adjacency_matrix, operations):
        # ... existing code ...
        self.spectral_extractor = SpectralFeatureExtractor()

    def _create_node_features(self):
        """Create node feature matrix."""
        features_list = []

        # Existing features
        features_list.append(self._encode_operations())
        features_list.append(positions.unsqueeze(1))
        features_list.append(torch.from_numpy(degrees).float())
        features_list.append(self._compute_path_features())

        # NEW: Add spectral features as graph-level features
        # (replicate for all nodes or add to global features)
        spectral_feats = self.spectral_extractor.extract_all_features(
            self.adjacency_matrix,
            feature_set='basic'
        )

        # Option A: Add as graph-level attributes
        # Will be added to Data object separately

        # Option B: Replicate spectral features for each node
        spectral_array = np.array(list(spectral_feats.values()))
        spectral_tensor = torch.from_numpy(spectral_array).float()
        spectral_replicated = spectral_tensor.unsqueeze(0).repeat(self.num_nodes, 1)
        features_list.append(spectral_replicated)

        return torch.cat(features_list, dim=1)
```

---

## Feature Categories Summary

### Tier 1: Essential Features (Highest Impact)
**Computation Time:** <1ms per graph (NAS-Bench-101 size)

| Feature | Range | High Value Means | Use Case |
|---------|-------|------------------|----------|
| `fiedler_value` | [0, 2] | Strong connectivity | Trainability predictor |
| `spectral_gap` | [0, 2] | Clear structure | Optimization landscape |
| `cheeger_lower_bound` | [0, 1] | No bottlenecks | Gradient flow quality |
| `heat_kernel_persistence` | [0, n] | Long-range info flow | Deep network suitability |
| `eigenvalue_entropy` | [0, log(n)] | Structural diversity | Architecture complexity |

**Implementation Priority:** Implement these first

### Tier 2: Advanced Features (Medium Impact)
**Computation Time:** 1-5ms per graph

| Feature | Description | Predictive Value |
|---------|-------------|------------------|
| `fiedler_bipartition_balance` | How balanced is natural partition | Modularity quality |
| `spectral_moment_2` | 2nd moment of eigenvalue dist | Structural regularity |
| `num_distinct_eigenvalues` | Eigenvalue multiplicity | Expressivity measure |
| `heat_trace_t1` | Heat capacity at t=1 | Information retention |
| `pagerank_entropy` | Node importance distribution | Critical node detection |

**Implementation Priority:** Add after Tier 1 validation

### Tier 3: Experimental Features (Research)
**Computation Time:** 5-10ms per graph

- `effective_resistance_*`: Electrical network properties
- `rw_entropy_step*`: Random walk spreading
- `spectral_clustering_*`: Partition quality metrics

**Implementation Priority:** Optional, for comprehensive studies

---

## Expected Performance Improvements

### Baseline (Current Implementation)
- **Features:** Operations, degrees, positions, path counts (~13 features per node)
- **Kendall's Tau:** 0.65-0.75 (typical GNN predictor)

### With Spectral Features (Predicted)
- **Features:** Baseline + 15-20 spectral features
- **Kendall's Tau:** 0.75-0.85 (10-15% improvement)
- **Reasoning:**
  - Captures trainability signals (gradient flow via Fiedler)
  - Global structure (paths miss this)
  - Multi-scale information (heat kernels)

### Best Case Scenario
- **Features:** Baseline + 40-50 spectral features
- **Kendall's Tau:** 0.80-0.90
- **Additional benefit:** Better generalization to unseen search spaces

---

## Validation Experiments

### Experiment 1: Correlation Analysis
```python
import pandas as pd
from scipy.stats import kendalltau, spearmanr

# Extract spectral features for all NAS-Bench-101 architectures
spectral_features = []
true_accuracies = []

for arch in nasbench_dataset:
    feats = extract_basic_spectral_features(arch['adjacency_matrix'])
    spectral_features.append(feats)
    true_accuracies.append(arch['validation_accuracy'])

# Compute correlations for each feature
df = pd.DataFrame(spectral_features)
correlations = {}

for col in df.columns:
    tau, _ = kendalltau(df[col], true_accuracies)
    correlations[col] = tau

# Rank features by predictive power
ranked_features = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)

print("Top 10 Most Predictive Spectral Features:")
for feat, tau in ranked_features[:10]:
    print(f"  {feat:40s}: τ = {tau:.4f}")
```

### Experiment 2: GNN Predictor Comparison
```python
# Baseline: Without spectral features
baseline_model = GCNPredictor(input_dim=13)
baseline_tau = train_and_evaluate(baseline_model, dataset)

# With spectral features
enhanced_model = GCNPredictor(input_dim=13+20)  # +20 spectral features
enhanced_tau = train_and_evaluate(enhanced_model, dataset_with_spectral)

print(f"Baseline Kendall's Tau:  {baseline_tau:.4f}")
print(f"Enhanced Kendall's Tau:  {enhanced_tau:.4f}")
print(f"Improvement:             {(enhanced_tau - baseline_tau):.4f}")
```

### Experiment 3: Feature Ablation
```python
feature_groups = {
    'basic_stats': ['spectral_gap', 'spectral_radius', 'eigenvalue_variance'],
    'fiedler': ['fiedler_value', 'normalized_fiedler', 'connectivity_robustness'],
    'cheeger': ['cheeger_lower_bound', 'cheeger_upper_bound'],
    'heat_kernel': ['heat_trace_t1', 'heat_decay_rate_t1', 'heat_kernel_persistence']
}

# Test each group individually
for group_name, features in feature_groups.items():
    model = train_with_features(baseline_features + features)
    tau = evaluate(model)
    print(f"{group_name:20s}: τ = {tau:.4f}")
```

---

## Computational Efficiency

### NAS-Bench-101 (7-node graphs)
- **Eigendecomposition:** O(n³) = O(343) ≈ **0.1ms**
- **Basic features (15):** **0.2ms**
- **Extended features (40):** **1-2ms**
- **Full features (50+):** **5-10ms**

**Recommendation:** Precompute all features offline during data loading

### Large Architectures (100+ nodes)
- Use sparse eigensolvers: `scipy.sparse.linalg.eigsh`
- Compute only first k=20 eigenvalues
- Approximate heat kernels with Chebyshev polynomials

```python
extractor = SpectralFeatureExtractor(
    normalized=True,
    use_sparse=True,  # Enable for n > 100
    heat_time_scales=[1.0]  # Reduce time scales
)
```

---

## Integration Roadmap

### Phase 1: Basic Integration (Week 1)
- [ ] Add `spectral_features.py` to codebase
- [ ] Test on sample architectures
- [ ] Verify numerical stability
- [ ] Document feature meanings

### Phase 2: Data Pipeline (Week 2)
- [ ] Modify `graph_converter.py` to include spectral features
- [ ] Update dataset loaders
- [ ] Precompute features for NAS-Bench-101
- [ ] Save as preprocessed files

### Phase 3: Model Training (Week 3)
- [ ] Update GNN input dimensions
- [ ] Train baseline vs. enhanced models
- [ ] Compare Kendall's Tau scores
- [ ] Analyze feature importance

### Phase 4: Validation (Week 4)
- [ ] Cross-validation on different splits
- [ ] Test on held-out architectures
- [ ] Ablation studies
- [ ] Write results report

### Phase 5: Publication (Month 2)
- [ ] Prepare figures and tables
- [ ] Write technical paper
- [ ] Submit to NAS workshop/conference
- [ ] Open-source release

---

## Expected Research Contributions

### Novel Aspects
1. **First comprehensive spectral analysis of NAS architectures**
   - Prior work: Graph features (degrees, paths)
   - This work: Eigenvalue-based structural properties

2. **Trainability prediction via graph theory**
   - Fiedler value → gradient flow quality
   - Cheeger constant → bottleneck detection
   - Heat kernels → multi-scale information

3. **Connection between spectral properties and performance**
   - Empirical validation on NAS-Bench-101
   - Theoretical justification via graph signal processing
   - Generalization to other search spaces

### Potential Publication Venues
- **NeurIPS 2026:** Neural Architecture Search track
- **ICML 2026:** Graph Neural Networks workshop
- **ICLR 2027:** Main conference or AutoML workshop
- **JMLR:** Full technical paper with theory

---

## Troubleshooting

### Issue: Numerical Instability
**Symptom:** NaN or Inf values in features
**Solution:**
```python
extractor = SpectralFeatureExtractor(epsilon=1e-8)  # Increase epsilon
```

### Issue: Disconnected Graphs
**Symptom:** `fiedler_value = 0.0`
**Interpretation:** Graph has multiple components (shouldn't happen in valid NAS architectures)
**Solution:** Verify adjacency matrix is correct

### Issue: Slow Computation
**Symptom:** >10ms per graph
**Solution:**
```python
# Cache eigenvalues
import functools

@functools.lru_cache(maxsize=10000)
def cached_spectral_features(adjacency_hash):
    # ... compute features ...
```

### Issue: Features Don't Improve Performance
**Possible Causes:**
1. Features are redundant with existing ones
2. Model capacity too small (increase hidden_dim)
3. Overfitting (add regularization)
4. Wrong normalization

**Debugging:**
- Check feature correlations with existing features
- Verify features correlate with ground truth performance
- Try feature selection (top-k by correlation)

---

## References

### Key Papers
1. **Spectral Graph Theory:**
   - Chung, F. R. (1997). Spectral Graph Theory. AMS.

2. **Graph Neural Networks:**
   - Kipf & Welling (2017). Semi-Supervised Classification with GCNs. ICLR.
   - Xu et al. (2019). How Powerful are GNNs? ICLR.

3. **Heat Kernels:**
   - Sun et al. (2009). A Concise and Provably Informative Multi-Scale Signature. SGP.

4. **Neural Architecture Search:**
   - Ying et al. (2019). NAS-Bench-101. ICML.
   - White et al. (2021). Neural Architecture Search: A Survey. JMLR.

### See Also
- [SPECTRAL_GRAPH_THEORY_RESEARCH.md](SPECTRAL_GRAPH_THEORY_RESEARCH.md) - Detailed research findings
- [spectral_features.py](gnn_nas/data/spectral_features.py) - Implementation code

---

## Contact & Contributions

For questions about implementation or research collaboration:
- Open an issue on GitHub
- Review the research document for theoretical background
- Check examples in `spectral_features.py`

**Last Updated:** 2026-01-04
