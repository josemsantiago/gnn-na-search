# Test Suite

183 tests across 8 test files, all passing.

```bash
pytest tests/ -v
```

## Test Files

| File | Tests | Coverage |
|------|-------|----------|
| `test_models.py` | 18 | GIN, GAT, GCN: forward pass, gradients, batch processing |
| `test_losses.py` | 41 | All 8 loss functions: HingeRanking, ListMLE, NDCG, etc. |
| `test_metrics.py` | 26 | Kendall tau, Spearman, Pearson, NDCG, top-k accuracy |
| `test_graph_converter.py` | 16 | DAG properties, one-hot encoding, edge cases |
| `test_advanced_features.py` | 26 | Topological, spectral, information-theoretic features |
| `test_exceptions.py` | 31 | Custom exception hierarchy and error tracking |
| `test_integration.py` | 8 | End-to-end pipeline, training convergence, reproducibility |
| `test_uncertainty.py` | 17 | MC Dropout, ensembles, calibration |
