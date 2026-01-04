# Physics-Inspired Metrics: Quick Reference Guide

**21 Computable Metrics for Neural Architecture Performance Prediction**

---

## Summary Table

| # | Metric | Category | Range | Optimal | Interpretation |
|---|--------|----------|-------|---------|----------------|
| 1 | Free Energy | Thermodynamics | ℝ | Lower | Trainability cost |
| 2 | Effective Temperature | Thermodynamics | ℝ⁺ | ~0.1 | Landscape roughness |
| 3 | Landscape Ruggedness | Thermodynamics | [0,1] | Lower | Local minima density |
| 4 | Chi (χ) | Phase Transitions | ℝ⁺ | ≈1.0 | Edge of chaos parameter |
| 5 | Order Parameter | Phase Transitions | [0,1] | ~0.5 | Ordered/chaotic phase |
| 6 | Susceptibility | Phase Transitions | ℝ⁺ | Higher | Critical behavior |
| 7 | Curvature | Phase Transitions | ℝ | Negative | First-order transition |
| 8 | Replica Overlap P(q) | Spin Glass | Distribution | Broad | State space structure |
| 9 | Edwards-Anderson q_EA | Spin Glass | [0,1] | ~0.5 | Frozen-ness |
| 10 | Parisi Parameter | Spin Glass | Function | RSB | Replica structure |
| 11 | Effective Width | Mean Field | ℝ⁺ | Higher | Degrees of freedom |
| 12 | MF Free Energy | Mean Field | ℝ | Lower | Ensemble energy |
| 13 | Kernel Adaptation Rate | Mean Field | [0,1] | >0 | Feature learning |
| 14 | Spin Glass Order q_SG | Spin Glass | [0,1] | ~0.5 | Phase indicator |
| 15 | Energy Barrier Dist. | Spin Glass | Distribution | Low α | Optimization ease |
| 16 | Overlap Gap | Spin Glass | ℝ⁺ | Lower | Hardness indicator |
| 17 | Scaling Exponents α,β | Scaling Laws | (0,1) | Higher | Efficiency |
| 18 | Thermodynamic Depth | Scaling Laws | ℕ | log₂(depth) | Hierarchy levels |
| 19 | Critical Dimension | Scaling Laws | ℝ⁺ | Lower | Sample complexity |
| 20 | IB Capacity | Information | ℝ⁺ | Higher | Compression ability |
| 21 | Expected Sharpness | Landscape | ℝ⁺ | Lower | Generalization |

---

## Metric Categories

### 1️⃣ Free Energy Landscape (Metrics 1-3)
**Physics Basis:** Thermodynamics, Boltzmann distribution

**Key Equation:** F = E - TS

**Computable Metrics:**
- **Free Energy**: Architecture complexity cost
- **Effective Temperature**: Learning dynamics noise level
- **Ruggedness**: Ratio of local vs global variance

**Predicted Correlation:** -0.6 (negative: lower F → better performance)

---

### 2️⃣ Phase Transitions (Metrics 4-7)
**Physics Basis:** Critical phenomena, universality classes

**Key Equation:** χ = 𝔼[‖J‖₂] ≈ 1 at criticality

**Computable Metrics:**
- **Chi (χ)**: Jacobian spectral norm (edge of chaos)
- **Order Parameter**: Magnetization-like quantity
- **Susceptibility**: Response to perturbations
- **Curvature**: Ricci curvature of loss landscape

**Predicted Correlation:** U-shaped (optimal at χ ≈ 1.0)

---

### 3️⃣ Replica Method & Spin Glasses (Metrics 8-10, 14-16)
**Physics Basis:** SK model, RSB, Edwards-Anderson theory

**Key Equation:** q_ab = (1/N)Σᵢ sᵢᵃ sᵢᵇ

**Computable Metrics:**
- **Replica Overlap Distribution**: State space structure
- **Edwards-Anderson Parameter**: Frozen spin fraction
- **Parisi Function**: Full RSB description
- **Frustration**: Unsatisfiable constraints
- **Energy Barriers**: Optimization landscape
- **Overlap Gap**: Hardness indicator

**Predicted Correlation:** +0.4 (positive: higher capacity → better)

---

### 4️⃣ Mean Field Theory (Metrics 11-13)
**Physics Basis:** Infinite-width limits, NTK, μP

**Key Equation:** n_eff = (Σλᵢ)² / Σλᵢ²

**Computable Metrics:**
- **Effective Width**: True degrees of freedom
- **Mean Field Free Energy**: Ensemble average
- **Kernel Adaptation**: Feature learning vs lazy

**Predicted Correlation:** +0.5 (positive: more capacity → better)

---

### 5️⃣ Thermodynamic Limits (Metrics 17-19)
**Physics Basis:** Scaling laws, renormalization group

**Key Equation:** L(P,D) = A·P⁻ᵅ·D⁻ᵝ

**Computable Metrics:**
- **Scaling Exponents (α,β)**: Power law rates
- **Thermodynamic Depth**: Hierarchical levels
- **Critical Dimension**: Effective dimensionality

**Predicted Correlation:** +0.6 (positive: better scaling → better)

---

### 6️⃣ Information Theory (Metric 20)
**Physics Basis:** Information bottleneck principle

**Key Equation:** C_IB = I(X;T) - βI(T;Y)

**Computable Metrics:**
- **IB Capacity**: Compression capability
- **Compression Ratio**: Input/bottleneck ratio

**Predicted Correlation:** +0.7 (positive: better compression → better)

---

### 7️⃣ Loss Landscape (Metric 21)
**Physics Basis:** Hessian spectrum, PAC-Bayes

**Key Equation:** S = λ_max(H)

**Computable Metrics:**
- **Expected Sharpness**: Maximum curvature
- **Flatness Score**: 1/(1+S)

**Predicted Correlation:** -0.5 (negative: flatter → better)

---

## Implementation Checklist

### ✅ Completed
- [x] Comprehensive research document (60+ pages)
- [x] Full implementation in `gnn_nas/physics_metrics.py`
- [x] Demo script with examples
- [x] All 21 metrics implemented
- [x] Batch processing support

### 📋 Next Steps
1. **Validation (Week 1-2)**
   - [ ] Compute metrics on NAS-Bench-101 subset
   - [ ] Measure correlations with true performance
   - [ ] Validate theoretical predictions

2. **Integration (Week 3-4)**
   - [ ] Add to graph converter as features
   - [ ] Modify GNN models to use physics features
   - [ ] Train enhanced models

3. **Evaluation (Week 5-6)**
   - [ ] Compare with baseline (no physics features)
   - [ ] Ablation studies (individual metric importance)
   - [ ] Ensemble combinations

4. **Publication (Week 7-8)**
   - [ ] Results analysis
   - [ ] Manuscript preparation
   - [ ] Code release

---

## Quick Start

```python
from gnn_nas.data.graph_converter import ArchitectureGraph
from gnn_nas.physics_metrics import PhysicsMetrics

# Create architecture
arch_graph = ArchitectureGraph(adjacency_matrix, operations)

# Compute physics metrics
physics = PhysicsMetrics(arch_graph)

# Get all metrics
metrics = physics.compute_all_metrics()

# Or get feature vector for ML
features = physics.get_feature_vector()  # 19-dimensional
```

---

## Expected Performance Gain

**Baseline:** Spearman ρ = 0.90-0.94 (GNN alone)

**With Physics Features:** Spearman ρ = 0.93-0.97 (predicted)

**Improvement:** +0.03 to +0.05 absolute gain

**Mechanism:** Physics metrics capture global properties that local GNN features miss

---

## Key References (2025)

1. **Thermodynamics**: [arXiv:2503.09980](https://arxiv.org/html/2503.09980)
2. **Phase Transitions**: [arXiv:2307.02284](https://arxiv.org/html/2307.02284v3)
3. **Spin Glasses**: [arXiv:2508.07397](https://arxiv.org/abs/2508.07397)
4. **Mean Field**: [OpenReview 2025](https://openreview.net/forum?id=fKwG6grp8o)
5. **Scaling Laws**: [arXiv:2507.02119](https://arxiv.org/html/2507.02119v2)
6. **Information**: [arXiv:2509.26327](https://arxiv.org/abs/2509.26327)
7. **Hessian**: [arXiv:2412.10146](https://arxiv.org/abs/2412.10146)

---

## Contact & Attribution

**Research Compiled By:** Claude Code
**Date:** 2026-01-04
**Project:** GNN-NAS
**Status:** Ready for implementation and validation

**Nobel Prize Context:** Hopfield & Hinton won 2024 Physics Nobel for neural network foundations based on statistical mechanics.
