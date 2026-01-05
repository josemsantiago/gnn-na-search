# Test Suite for GNN-NAS

**Author**: Jose Santiago Echevarria

This directory contains comprehensive tests validating the mathematical correctness and algorithmic soundness of the GNN-NAS system.

## Test Structure

### Unit Tests

#### `test_advanced_features.py` (NEW)
Tests advanced feature extraction based on UART framework:
- **TopologicalFeatureExtractor**: Betti numbers, persistence homology, Euler characteristic
- **SpectralFeatureExtractor**: Laplacian eigenvalues, Fiedler value, heat kernels
- **InformationTheoreticFeatureExtractor**: Graph entropy, structural entropy, redundancy
- **NTKFeatureExtractor**: Condition number, trainability score, effective depth
- **UnifiedFeatureExtractor**: Combined feature extraction (36 dimensions)

#### `test_multiscale_gin.py` (NEW)
Tests multi-scale GNN architectures:
- **GlobalAttentionPooling**: Per-graph attention normalization
- **MultiScalePooling**: Combined mean/sum/max/attention pooling
- **MultiScaleGIN**: JK modes (cat/max/lstm), uncertainty estimation
- **SpectralRegularizedGIN**: Spectral regularization to prevent over-smoothing
- **VIBRegularizedGIN**: Variational Information Bottleneck regularization

#### `test_losses.py` (NEW)
Tests novel loss functions:
- **ListMLELoss**: Listwise ranking optimization
- **PairwiseRankingLoss**: Margin-based ranking with gradient preservation
- **ApproxNDCGLoss**: Differentiable NDCG approximation
- **UnifiedNASLoss**: Multi-objective combining MSE, ranking, and NDCG
- **CurriculumLoss**: Progressive curriculum learning schedule

#### `test_graph_converter.py`
Tests graph conversion and feature engineering:
- **Graph Construction**: Validates DAG properties, node/edge creation
- **One-Hot Encoding**: Verifies operation encoding correctness
- **Positional Features**: Tests topological depth computation
- **Degree Features**: Validates in-degree and out-degree calculations
- **Path Features**: Tests path counting via dynamic programming
- **Edge Cases**: Minimal graphs, maximal connectivity, etc.

**Mathematical Validation**:
- DAG property: $\forall (v_i, v_j) \in E: i < j$
- Position monotonicity: $(v_i, v_j) \in E \implies p_i < p_j$
- One-hot property: $\sum_k o_{ik} = 1$

#### `test_models.py`
Tests GNN model architectures:
- **Forward Pass**: Validates output shapes and values
- **Gradient Flow**: Tests backpropagation through deep networks
- **Permutation Invariance**: Verifies graph-level representations
- **GIN Expressiveness**: Tests ability to distinguish graphs
- **Batch Processing**: Validates batched graph handling
- **Numerical Stability**: Tests with extreme values

**Theoretical Validation**:
- GIN implements WL-test expressiveness
- Residual connections preserve gradients
- Attention weights sum to 1
- No NaN/Inf in forward/backward passes

#### `test_metrics.py`
Tests evaluation metrics:
- **Correlation Metrics**: Validates against scipy implementations
- **Top-k Accuracy**: Tests ranking quality measures
- **Statistical Properties**: Perfect correlation = 1.0, etc.
- **Edge Cases**: Small arrays, constant values, numerical limits

**Statistical Validation**:
- Spearman: $\rho \in [-1, 1]$
- Kendall: $\tau \in [-1, 1]$
- Pearson: $r \in [-1, 1]$
- NDCG: $\text{NDCG} \in [0, 1]$
- Comparison with scipy ensures correctness

### Integration Tests

#### `test_integration.py`
Tests end-to-end pipeline:
- **Graph to Prediction**: Full pipeline from architecture to performance
- **Training Pipeline**: Validates training loop convergence
- **Prediction and Search**: Tests architecture search algorithms
- **Batch Processing**: Validates batched operations
- **Data Flow Integrity**: Tests gradient accumulation, state consistency
- **Reproducibility**: Verifies determinism with seeds

## Running Tests

### All Tests
```bash
pytest
```

### Specific Test File
```bash
pytest tests/test_models.py -v
```

### With Coverage
```bash
pytest --cov=gnn_nas --cov-report=html
```

### Integration Tests Only
```bash
pytest -m integration
```

### Exclude Slow Tests
```bash
pytest -m "not slow"
```

## Validation Script

The `scripts/validate_system.py` script provides comprehensive system validation:

```bash
python scripts/validate_system.py
```

**Validates**:
1. ✓ Graph conversion correctness
2. ✓ Node feature engineering
3. ✓ GNN model forward/backward passes
4. ✓ Gradient flow through deep networks
5. ✓ Metrics computation accuracy
6. ✓ Correlation metrics vs scipy
7. ✓ Training loop convergence
8. ✓ Architecture search algorithms
9. ✓ Numerical stability

## Mathematical Correctness

### Graph Theory
- **DAG Property**: Adjacency matrices are upper triangular
- **Connectivity**: BFS verifies path from input to output
- **Topological Ordering**: Used for depth computation

### Linear Algebra
- **Matrix Operations**: All use PyTorch/NumPy validated implementations
- **Normalization**: Proper handling of numerical precision
- **Spectral Methods**: GCN uses normalized Laplacian

### Probability and Statistics
- **Correlation Coefficients**: Validated against scipy
- **Softmax**: Numerically stable implementation
- **Attention Weights**: Proper normalization ensures $\sum_i \alpha_i = 1$

### Optimization
- **Gradient Descent**: Standard Adam implementation
- **Backpropagation**: Automatic differentiation via PyTorch
- **Convergence**: Tests verify loss decreases

## Test Coverage Goals

- **Unit Tests**: >80% code coverage
- **Integration Tests**: All major pipelines
- **Edge Cases**: Boundary conditions, extreme values
- **Numerical Stability**: Small/large values, precision limits

## Continuous Validation

To ensure ongoing correctness:

1. **Run tests before commits**:
   ```bash
   pytest
   ```

2. **Check code quality**:
   ```bash
   black gnn_nas/
   flake8 gnn_nas/
   mypy gnn_nas/
   ```

3. **Validate system**:
   ```bash
   python scripts/validate_system.py
   ```

## Known Limitations

1. **Large Values**: Very large input values (>1e10) may cause numerical issues in some operations (expected behavior due to float32 precision)

2. **Small Graphs**: Graphs with <2 nodes are not valid in NAS-Bench-101

3. **Correlation on Small Samples**: Correlation coefficients may be unstable with n<10 samples

## Contributing Tests

When adding new features, include:
1. Unit tests for new functions/classes
2. Integration tests for new pipelines
3. Edge case tests
4. Docstrings explaining what is tested

Example:
```python
def test_new_feature():
    \"\"\"
    Test new feature correctness.

    Validates:
    - Property 1
    - Property 2
    - Edge case handling
    \"\"\"
    # Setup
    ...

    # Execute
    result = new_feature(input)

    # Validate
    assert property_1_holds(result)
    assert property_2_holds(result)
```

## References

- **PyTest Documentation**: https://docs.pytest.org/
- **PyTorch Testing**: https://pytorch.org/docs/stable/testing.html
- **SciPy Stats**: https://docs.scipy.org/doc/scipy/reference/stats.html
- **Numerical Stability**: Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic"
