# FORGE: Adaptive Operation-Pair Gating for GNN-Based NAS Predictors

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests: 207 passing](https://img.shields.io/badge/tests-207%20passing-brightgreen.svg)]()

A self-configuring graph neural network framework for neural architecture performance prediction. FORGE integrates three innovations: (1) pre-aggregation pair-conditioned gating with Wiener/Tikhonov adaptive shrinkage, (2) an integrated backward flow stream that refines operation embeddings at each depth level, and (3) an operation-aware virtual node auto-gate that adapts VN contribution per graph. Together, these make FORGE the first NAS predictor whose complexity self-configures across benchmarks and data regimes.

**Author:** Anonymous

---

## Key Results

Controlled comparison on NAS-Bench-101 with identical data splits, training protocol, and evaluation across 12 models. GATES reimplemented from the official `aw_nas` repository (dual-embedding architecture) for fair comparison.

Kendall's tau (mean ± std) over 50 random training seeds. All differences between FORGE and baselines are statistically significant (Bonferroni-corrected Wilcoxon signed-rank tests, p < 2×10⁻⁴).

| Model | N=211 (0.05%) | N=423 (0.1%) | N=2118 (0.5%) | N=4236 (1%) | Type |
|-------|:---:|:---:|:---:|:---:|------|
| **FORGE (ours)** | **.593 ± .013** | **.633 ± .010** | **.674 ± .006** | **.682 ± .006** | Ours (flagship) |
| FORGE + VN | .572 ± .014 | .611 ± .013 | .662 ± .008 | .670 ± .007 | Ours + virtual node |
| FORGE-scalar | .580 ± .012 | .617 ± .012 | .659 ± .008 | .666 ± .008 | Base gate only |
| FOI-Predictor | .581 ± .015 | .616 ± .011 | .656 ± .007 | .663 ± .006 | Full pair gate, no shrinkage |
| GATES (official) | .560 ± .018 | .614 ± .013 | .667 ± .006 | .674 ± .008 | Ning et al. TPAMI 2023 |
| GATES+VN (official) | .563 ± .025 | .605 ± .014 | .636 ± .016 | .642 ± .009 | Official + virtual node |
| GATES (unified) | .560 ± .016 | .593 ± .015 | .625 ± .010 | .630 ± .011 | Same arch, our protocol |
| GATES+VN (unified) | .543 ± .018 | .571 ± .014 | .597 ± .011 | .601 ± .011 | Unified + VN |
| GIN | .550 ± .017 | .597 ± .009 | .656 ± .005 | .670 ± .004 | Xu et al. ICLR 2019 |
| GAT | .458 ± .036 | .512 ± .036 | .583 ± .014 | .594 ± .012 | Velickovic et al. ICLR 2018 |
| GCN | .480 ± .031 | .522 ± .016 | .559 ± .007 | .569 ± .007 | Kipf & Welling ICLR 2017 |
| Random Forest | .426 ± .024 | .469 ± .016 | .536 ± .006 | .548 ± .004 | Classical baseline |

All entries: Kendall's tau (mean ± std over 30 seeds). Bold = best. Seed-paired Wilcoxon signed-rank tests with Bonferroni correction determine statistical significance.

---

## Contributions

This work makes contributions at four levels: theoretical, architectural, methodological, and engineering.

### Theoretical Contributions

**1. Classical adaptive gate applied to GNN gating.** We apply the well-known Wiener/Tikhonov shrinkage formula -- known from Wiener filtering (1949), Tikhonov regularization (1943), reservoir computing conceptors (Jaeger, 2014), and high-dimensional shrinkage estimation (Bickel & Levina, 2008) -- as a per-dimension gating coefficient:

$$g_k = \frac{\hat{\sigma}_k^2}{\hat{\sigma}_k^2 + \lambda(n)}, \quad \lambda(n) = C \cdot \frac{\log d}{n}$$

The formula is well-established in signal processing and statistics. What is novel is its application as a closed-form mechanism -- with a single learned C per layer (parameterized as $C = \exp(\log C)$, initialized at 10) -- to control GNN gate complexity based on dataset size.

**2. First application of reservoir conceptors to GNN message gating.** Jaeger's conceptors (2014) were developed for controlling echo state networks. We are the first to apply the conceptor formalism to GNN message passing, where it naturally solves the expressiveness-efficiency tradeoff by adapting gate complexity to the signal-to-noise ratio of available training data.

**3. Data-dependent complexity.** The regularization scale λ(n) = C·log(d)/n is a heuristic inspired by the log(d)/n rates of Bickel & Levina (2008) for high-dimensional covariance estimation—a related but distinct setting. It is not a derived optimal rate for GNN gating, but provides a principled scaling that the learned C constant self-calibrates.

### Architectural Contributions

**4. Factorized Operation Interaction (FOI).** Pre-aggregation gating conditioned on the source-destination operation pair, factorized through shared operation embeddings. Subsumes GATES' destination-only post-aggregation gating as a special case, while being more parameter-efficient than independent pair lookup tables.

**5. Base + residual gate decomposition with zero initialization.** The gate is decomposed into a destination-only base (always active, like GATES) and a pair residual (conditionally active). The residual's last linear layer is initialized to zero (ReZero; Bachlechner et al., 2021), ensuring the model starts functionally equivalent to destination-only gating. Pair interactions activate only as gradient signal from the data justifies them.

**6. Conceptor-Wiener adaptive coefficient.** A closed-form mechanism that scales each dimension of the pair residual by the ratio of message signal power to estimation noise. With small training sets, most dimensions are suppressed (scalar-like behavior). With large training sets, most dimensions are active (full pair behavior). The transition is continuous and automatic. The shrinkage constant C is learned per layer (parameterized as $C = \exp(\log C)$, initialized at 10), so each layer and each benchmark self-calibrates without manual tuning.

**7. Virtual node integration for directed acyclic graphs.** A global relay node connected bidirectionally to all architecture nodes (Gilmer et al., 2017; Hu et al., 2020) reduces the effective graph diameter to 2, ensuring every node has access to a whole-graph summary from the first message passing layer.

**8. Bidirectional encoding.** Independent forward (data flow) and reverse (gradient flow) message passing stacks with separate weights. In neural architectures, both the forward computation and backward gradient propagation affect performance. Bidirectional encoding captures both.

### Methodological Contributions

**9. GATES reimplementation for fair comparison.** We reimplemented GATES from the official `aw_nas` source code (Ning et al.): post-aggregation destination-only gating, dual-embedding architecture for NB-101 (`has_io_nodes=True`), and a generic mode for NB-201/301/TransNAS. Three minor deviations are documented in the paper appendix and in `gates_reimpl.py`: (1) omitted per-layer output bias, (2) mean pooling over all nodes (official excludes input node), (3) trainable input-op embedding (official freezes at zero). Our GATES achieves τ=0.674 at N=4,236, consistent with independent reimplementations.

**10. Evolutionary model comparison.** Our experiment design compares 12 models where each represents a specific design decision. Comparing adjacent models isolates the contribution of each choice: GCN -> GIN -> GAT (standard baselines), GATES (operation-aware gating), FOI-Predictor (pair gating + bidirectional), AFOI variants (adaptive gate + VN). Every delta is attributable to one change.

**11. Feature simplicity.** Op-only features (5-dim one-hot) perform comparably to richer 11-dim features (with degree, position, path counts) at N=2,118 (Δ < 0.002 KT). We retain 5d op-only as default because it matches the NAS predictor convention and avoids benchmark-specific feature engineering.

**12. The ~63% variance decomposition.** Within-topology variance (which includes operation effects) accounts for ~63% of total performance variance on NAS-Bench-101 (one-way ANOVA, F=13.85, p<10⁻¹⁰). This validates the focus on operation-aware gating.

### Engineering Contributions

**13. Modular, independently callable model implementations.** Every model (AFOI, FOI-Predictor, GATES, GIN, GAT, GCN) can be instantiated and used independently with the same forward interface. Models are not coupled to each other or to specific data pipelines.

**14. Comprehensive experiment infrastructure.** The experiment runner supports incremental saving with resume capability, automatic publication material generation (LaTeX tables, PDF/PNG figures, JSON statistical tests), seed-paired Wilcoxon significance tests with Bonferroni correction, and multi-model comparison across training fractions.

**15. 207-test validation suite.** Mathematical correctness of all losses, metrics, and model components is verified by automated tests.

---

## Method Overview

```
Architecture DAG
       |
       +-- Add Virtual Node (with auto-gate: learned per-graph control)
       |
       +-- Input Projection (op one-hot -> hidden, LayerNorm)
       |
       +-- For each layer l = 0..K-1:
       |     |
       |     +-- AFOI Layer (forward: data flow)
       |     |     g_base = sigmoid(linear(emb(op_v)))           [scalar, always active]
       |     |     g_res = tanh(MLP(emb(op_u) || emb(op_v)))     [pair, zero-initialized]
       |     |     alpha_k = sigma_k / (sigma_k + C*log(d)/n)    [adaptive shrinkage]
       |     |     gate = clamp(g_base + alpha * g_res, 0, 1)
       |     |     VN messages *= gamma_G                         [VN auto-gate]
       |     |
       |     +-- AFOI Layer (reverse: gradient flow, independent weights)
       |     |
       |     +-- Backward GCN (lightweight, reversed edges, gradient-flow inductive bias)
       |     |
       |     +-- Embedding Refinement:
       |           E_op^(l+1) = E_op^(l) + s * mask * MLP(E_op || ctx_fwd || ctx_bwd)
       |           (refined embeddings flow to next layer's AFOI gates)
       |
       +-- Mean Pooling (three streams: fwd, rev, bwd)
       |
       +-- MLP Head (concat [fwd, rev, bwd] -> hidden -> prediction)
       |
       v
  Predicted Performance (scalar)
```

### Adaptive Behavior

| Training Size | Mean α | Active Dims (of 96) | Gate Behavior |
|:---:|:---:|:---:|:---:|
| N = 211 (0.05%) | 0.54 | 54 (56%) | Mostly scalar, strong filtering |
| N = 423 (0.1%) | 0.67 | 67 (70%) | Mixed, partial pair signal |
| N = 2,118 (0.5%) | 0.89 | ~96 (≈100%) | Mostly pair-conditioned |
| N = 4,236 (1%) | 0.94 | 96 (100%) | Full pair-conditioned |

The transition is continuous and automatic. No mode switching, no hyperparameter schedules.

---

## Training Protocol

Each model runs under its **own published best settings** for fair comparison:

| Model | Epochs | LR Schedule | Loss | Source |
|-------|--------|-------------|------|--------|
| **FORGE** | 100 | Cosine annealing (T_max=100) | Hinge ranking (margin=0.1) | Ours |
| **TA-GATES** | 200 | Flat (lr=0.001) | Hinge ranking (margin=0.1) | Ning et al. NeurIPS 2022 |
| **GATES** | 200 | Flat (lr=0.001) | Hinge ranking (margin=0.1) | Ning et al. TPAMI 2023 |
| **GIN, GAT, GCN** | 100 | Cosine annealing | Hinge ranking (margin=0.1) | Unified |
| **Random Forest** | — | — | — | scikit-learn defaults |

**Shared settings (all GNN models):** Adam optimizer (lr=0.001), full-batch gradient descent (batch size = min(N, 4236)), gradient clipping (max norm 1.0), dropout (p=0.1), no weight decay, no early stopping, no validation split, Kendall's tau evaluation on held-out 10% test set.

---

## Installation

**Important:** All commands below must be run from the project root directory (`gnn-na-search/`).

### Step 1: Clone and create environment

```bash
git clone https://github.com/anonymous/gnn-na-search.git
cd gnn-na-search
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### Step 2: Install all dependencies

```bash
# PyTorch (auto-detects CUDA/MPS/CPU)
pip install torch torchvision torchaudio

# PyTorch Geometric + extensions
pip install torch-geometric
pip install torch-scatter torch-sparse torch-cluster \
    -f https://data.pyg.org/whl/torch-$(python -c "import torch; print(torch.__version__)")+cpu.html

# FORGE package + all dependencies (benchmarks, testing, NB-101 reader)
pip install -e ".[dev,benchmarks]"
pip install -r requirements.txt
```

### Step 3: TransNAS-Bench-101 API and NB-301 setup

```bash
# TransNAS-Bench-101 API (not pip-installable, must be cloned)
rm -rf vendor/TransNASBench
git clone --depth 1 https://github.com/yawen-d/TransNASBench.git vendor/TransNASBench

# NAS-Bench-301: patch ConfigSpace compatibility + download surrogate models
python scripts/setup_nb301.py
```

### Step 4: Download benchmark data

```bash
mkdir -p data/raw/{nb101,nb201,nb301,transnas}
```

| Benchmark | File | Size | Download |
|-----------|------|------|----------|
| NAS-Bench-101 | `data/raw/nb101/nasbench_only108.tfrecord` | ~500MB | `wget https://storage.googleapis.com/nasbench/nasbench_only108.tfrecord -P data/raw/nb101/` |
| NAS-Bench-201 | `data/raw/nb201/NATS-tss-v1_0-3ffb9-simple.tar` | ~1GB | [Google Drive](https://drive.google.com/file/d/17_saCsj_krKjlCBLOJEpNtzPXArMCqxU) — place the `.tar` file directly (no extraction needed) |
| NAS-Bench-301 | `data/raw/nb301/` | ~200MB | Auto-downloaded by `setup_nb301.py` (Step 3) |
| TransNAS-Bench-101 | `data/raw/transnas/transnas-bench_v10141024.pth` | ~100MB | [Google Drive](https://drive.google.com/drive/folders/1HlLr2ihZX_ZuV3lJX_4i7q4w-ZBdhJ6o) |

### Step 5: Verify installation

```bash
# Run test suite (should pass 207 tests)
pytest tests/ -q

# Quick experiment validation (2 seeds, ~1-2 hours)
python scripts/run_experiments.py --experiment all --quick
```

### Requirements Summary

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | 3.11 (tested) | Runtime |
| PyTorch | 2.0+ | Deep learning backend (MPS/CUDA/CPU) |
| PyTorch Geometric | 2.3+ | Graph neural network operations |
| torch-scatter, torch-sparse, torch-cluster | Latest | PyG C++ extensions |
| TensorFlow | 2.x | NAS-Bench-101 tfrecord reading only |
| NATS-Bench | 1.8+ | NAS-Bench-201 API |
| nasbench301 | 0.3+ | NAS-Bench-301 surrogate |
| See `requirements.txt` | | Full dependency list |

---

## Quick Start

```python
from gnn_nas.models import AFOIPredictor, GateMode, add_virtual_node

# Create the full FORGE model (three-stream with backward flow + VN auto-gate)
model = AFOIPredictor(
    input_dim=6,            # 5 ops + 1 virtual node type
    hidden_dim=96,
    num_layers=5,
    num_ops=6,
    gate_mode=GateMode.CONCEPTOR,
    use_backward_flow=True,   # Integrated backward flow stream
    use_vn_auto_gate=True,    # Learned per-graph VN control
)
model.set_n_train(1000)  # Controls adaptive gate complexity

# All models are independently callable with the same interface
from gnn_nas.models import GATESPredictor, FOIPredictor, GINPredictor

# GATES: NB-101 mode (dual-embedding, matches official aw_nas)
gates_nb101 = GATESPredictor(
    input_dim=5, hidden_dim=128, num_layers=4,
    has_io_nodes=True, num_real_ops=3,
)

# GATES: generic mode (NB-201, NB-301, TransNAS)
gates_generic = GATESPredictor(
    input_dim=5, hidden_dim=128, num_layers=4,
    has_io_nodes=False,
)

foi = FOIPredictor(input_dim=5, hidden_dim=96, num_layers=5)
gin = GINPredictor(input_dim=5, hidden_dim=128, num_layers=5)

# Virtual node augmentation
from torch_geometric.data import Data
graph = Data(x=..., edge_index=..., y=...)
graphs_with_vn = add_virtual_node([graph])  # Adds global relay node
```

---

## Models

All models are independent, modular, and callable. Each can be instantiated, trained, and evaluated without any dependency on the others.

| Model | File | Description | Params |
|-------|------|-------------|--------|
| `AFOIPredictor` | `gnn_nas/models/afoi_predictor.py` | FORGE: adaptive pair gating + backward flow + VN auto-gate | ~530K (full) |
| `TAGATESPredictor` | `gnn_nas/models/tagates_reimpl.py` | TA-GATES reimpl (Ning et al. NeurIPS 2022) for fair comparison | ~286K |
| `FOIPredictor` | `gnn_nas/models/foi_predictor.py` | FOI v1: fixed pair gating, bidirectional | ~302K |
| `GATESPredictor` | `gnn_nas/models/gates_reimpl.py` | GATES reimpl (Ning et al. TPAMI 2023) for fair comparison | ~118K |
| `GINPredictor` | `gnn_nas/models/gin.py` | Graph Isomorphism Network baseline | ~245K |
| `GATPredictor` | `gnn_nas/models/gat.py` | Graph Attention Network baseline | ~144K |
| `GCNPredictor` | `gnn_nas/models/gcn.py` | Graph Convolutional Network baseline | ~143K |

### AFOI Gate Modes

The `AFOIPredictor` supports 6 gate complexity modes, enabling controlled ablation:

| Mode | Description | Adaptation Mechanism |
|------|-------------|---------------------|
| `SCALAR` | Destination-only gate (GATES-like) | None |
| `INTERPOLATED` | Learned scalar blend of base + pair | Heuristic penalty (C*log(d)/n) |
| `CONCRETE` | Per-dimension variational dropout on pair | Bayesian (1/N KL divergence) |
| `CONCEPTOR` | Wiener-conceptor adaptive filter (C learned per layer) | Closed-form, C = exp(log_C) |
| `NEUROMOD` | Conceptor + divisive normalization (experimental) | Multi-signal (loss + variance) |
| `FOI` | Full pair gate with sigmoid | None (original FOI baseline) |

---

## Benchmarks

FORGE is evaluated on 4 NAS benchmarks spanning tabular, surrogate, and cross-task settings:

| Benchmark | Search Space | Architectures | Tasks | Reference |
|-----------|-------------|---------------|-------|-----------|
| NAS-Bench-101 | Cell-based (5 ops, 7 nodes) | 423,624 | CIFAR-10 | Ying et al. ICML 2019 |
| NAS-Bench-201 | Cell-based (5 ops, fixed topology) | 15,625 | CIFAR-10, CIFAR-100, ImageNet-16-120 | Dong & Yang ICLR 2020 |
| NAS-Bench-301 | DARTS (7 ops, normal + reduction cells) | ~10^18 (surrogate) | CIFAR-10 | Siems et al. 2021 |
| TransNAS-Bench-101 | Cell-based (macro search) | 4,096 | 7 vision tasks | Duan et al. CVPR 2021 |

---

## Experiments

The full experiment suite consists of 9 experiments (8 main + 1 supplementary). Each model runs under its OWN published best settings for fair comparison.

### Experiment 1: NAS-Bench-101 Main Comparison

The primary result. 7 models, 4 training fractions (0.05%--1% of the search space), 30 seeds per configuration. Each model runs under its own best published settings.

- **Total runs:** 7 models x 4 fractions x 30 seeds = 840
- **Models:** FORGE (full), TA-GATES (published protocol), GATES (published protocol), GIN, GAT, GCN, RF
- **Training fractions:** 0.05%, 0.1%, 0.5%, 1% (small-N regime, matching GATES, GRAF, and Encodings survey conventions)
- **Output:** LaTeX tables, sample efficiency curves, seed-paired Wilcoxon tests

```bash
python scripts/run_experiments.py --experiment nb101 --seeds 30
```

### Experiment 2: Ablation Study

Isolates each FORGE component on NB-101 at 0.5% training fraction.

- **12 ablation variants:** FORGE (full), -backward flow, -VN auto-gate, -pair gate (scalar), -adaptive shrinkage (FOI), -bidirectional, -zero init, MSE loss, 11d features, TA-GATES baseline, GATES baseline, GIN baseline
- **"Less is more" finding:** op-only (5d) vs. full features (11d)
- **C sensitivity:** sweeps over the learned initialization

```bash
python scripts/run_experiments.py --experiment ablation --seeds 30
```

### Experiment 3: NAS-Bench-201 Cross-Dataset

Tests generalization across 3 image classification tasks with different dataset complexities.

- **Total runs:** 6 models x 3 datasets x 4 sizes x 30 seeds = 2,160
- **Models:** FORGE, AFOI (no bwd flow), TA-GATES, GATES, GIN, RF
- **Datasets:** CIFAR-10, CIFAR-100, ImageNet-16-120
- **Training sizes:** 50, 100, 200, 500 architectures

```bash
python scripts/run_experiments.py --experiment nb201 --seeds 30
```

### Experiment 4: Ensemble Comparison

Compares ensembles of FORGE vs. GATES at varying ensemble sizes.

- **Ensemble sizes:** k = 1, 3, 5, 10
- **Methods:** FORGE ensembles vs. GATES ensembles

```bash
python scripts/run_experiments.py --experiment ensemble --seeds 30
```

### Experiment 5: Adaptive Gate Diagnostics

Visualizes the conceptor mechanism and decomposes prediction variance.

- **Conceptor visualization:** per-layer, per-dimension gate values across training sizes
- **Variance decomposition:** operation choice vs. topology contribution

```bash
python scripts/run_experiments.py --experiment diagnostics
```

### Experiment 6: NAS-Bench-301 (DARTS Surrogate)

Tests scalability to the continuous DARTS search space (~10^18 architectures).

- **Models:** FORGE+VN, FORGE, GATES, GIN
- **Training sizes:** 500, 1000, 2000 sampled architectures

```bash
python scripts/run_experiments.py --experiment nb301 --seeds 10
```

### Experiment 7: TransNAS-Bench-101 (Cross-Task Transfer)

Evaluates on 7 diverse vision tasks with a shared architecture search space.

- **Models:** FORGE+VN, FORGE, GATES, GIN
- **Tasks:** class_scene, class_object, autoencoder, normal, jigsaw, room_layout, segmentsemantic
- **Training sizes:** 100, 200, 500, 1000

```bash
python scripts/run_experiments.py --experiment transnas --seeds 10
```

### Experiment 8: GATES Loss Function Comparison

Verifies that using hinge ranking loss for GATES (instead of its original MSE) favors the baseline. Supports the fairness claim in §6.

- **Models:** GATES (official protocol, 200 epochs, flat lr)
- **Loss functions:** Hinge ranking (margin=0.1) vs MSE
- **Seeds:** 20
- **Output:** `gates_loss_comparison.json`

```bash
python scripts/run_gates_loss_comparison.py
```

### Experiment 9: Additional Analyses (optional)

Post-hoc analyses on saved results: training time comparison, scaling analysis, qualitative examples, and learned gate heatmaps.

```bash
python scripts/run_additional_analyses.py --results-dir experiments/publication_20260403_192039 --analysis all
```

### Running All Main Experiments

```bash
# Full reproduction (~20 hours on a modern workstation, longer on CPU-only)
# This produces ALL results, tables, and figures reported in the paper.
python scripts/run_experiments.py --experiment all --seeds 30

# Quick validation (2 seeds, reduced fractions, ~2 hours)
# Runs the same pipeline with minimal compute to verify everything works.
# Produces the same output structure but with fewer seeds/sizes.
python scripts/run_experiments.py --experiment all --quick
```

**For reproducibility reviewers:** The `--quick` flag runs 2 seeds at 2 training sizes per benchmark. Results will differ from the paper (which uses 30 seeds) but the pipeline, models, and output structure are identical. A quick run confirms the code works end-to-end without requiring ~20 hours of compute.

### Supplementary Experiments (run after main campaign)

These experiments are NOT included in `--experiment all` and must be run separately after the main campaign finishes. They produce self-contained results files under `experiments/`.

```bash
# 1. Low-N Ablation (~3 hours, 300 runs)
#    Runs the same 10 ablation variants at N=211 and N=423 (the small-data
#    regime where FORGE has its largest lead). Answers: "Do FORGE's adaptive
#    components (shrinkage, pair gating, backward flow) help at small N?"
python scripts/run_low_n_ablation.py
# Options: --seeds 15 --train-sizes 211 423 --variants forge_full no_adapt

# 2. Parameter-Matched Control (~21 hours, 210 runs)
#    Tests whether FORGE's advantage comes from architecture or param count.
#    Runs FORGE at reduced capacity (matched to GATES/TA-GATES) and
#    GATES/TA-GATES at expanded capacity (matched to FORGE) at two training
#    sizes (N=2118 and N=4236).
python scripts/run_param_matched_control.py
# Options: --seeds 15 --train-sizes 2118 4236 --variants forge_tiny gates_large
```

Results:
- `experiments/low_n_ablation_results.json` — Low-N ablation (Appendix)
- `experiments/param_matched_control_results.json` — Parameter-matched control (Appendix)
- `experiments/param_matched_control_results_summary.json` — Summary with headline comparisons

### Outputs

All results are saved to `experiments/publication_<timestamp>/`:

| File | Contents | Used in Paper |
|------|----------|---------------|
| `results_nb101.json` | Raw KT per (model, size, seed) for 7 models | Table 1, Figure 1, Table 5 |
| `results_ablation.json` | Ablation variant metrics (30 seeds) | Table 2, Figures 3, 6, 8 |
| `results_nb201.json` | NB-201 across 3 datasets (30 seeds) | Table 3, Figure 5 |
| `results_nb301.json` | NB-301 DARTS surrogate (10 seeds) | Table 4 |
| `results_transnas.json` | TransNAS 7 tasks (10 seeds) | Table 4 |
| `results_ensemble.json` | Ensemble k=1,3,5,10 | Table 6, Figure 2 |
| `results_diagnostics.json` | Mean α, active dims per training size | Figure 7 |
| `statistical_tests.json` | Wilcoxon tests, Bonferroni correction | Table 1 caption, §6 |
| `results_downstream_nas.json` | Predictor-guided search (20 seeds) | Table 5 (NEW) |
| `gates_loss_comparison.json` | GATES hinge vs MSE (20 seeds) | Appendix A |
| `experiment_summary.json` | Run counts per experiment | Checklist |
| `tables/` | Auto-generated LaTeX tables | Tables 1-6 |
| `figures/` | Auto-generated PDF+PNG figures | Figures 1-8 |

---

## Project Structure

```
gnn-na-search/
  gnn_nas/
    models/
      afoi_layer.py          # Core AFOI layer (6 gate modes, learnable C per layer, op_emb_override, VN gate)
      afoi_predictor.py      # FORGE predictor (two-stream or three-stream with backward flow + VN auto-gate)
      backward_flow.py       # Backward GCN + per-layer embedding refinement
      gates_reimpl.py        # GATES reimplementation (dual-embedding + generic, 3 documented deviations)
      tagates_reimpl.py      # TA-GATES reimplementation (forward-backward iterative embedding refinement)
      foi_predictor.py       # FOI v1 predictor (non-adaptive reference)
      virtual_node.py        # Virtual node augmentation + VNAutoGate (learned per-graph control)
      gin.py, gat.py, gcn.py # Standard GNN baselines
      base.py                # Base class and shared components
    data/
      graph_converter.py     # Architecture DAG -> PyG Data conversion
      nasbench_official_reader.py  # NAS-Bench-101 TF2-compatible reader
      nasbench201.py         # NAS-Bench-201 (NATS-Bench) integration
      nasbench301.py         # NAS-Bench-301 (DARTS surrogate) integration
      transnasbench.py       # TransNAS-Bench-101 (7-task) integration
      advanced_features.py   # Topological, spectral, info-theoretic features
    training/
      losses.py              # 8 loss functions inc. HingeRanking, ListMLE
      metrics.py             # Kendall tau, Spearman, NDCG, top-k, etc.
    evaluation/
      baselines.py           # Random Forest, XGBoost, MLP baselines
      statistics.py          # Bootstrap CI, Wilcoxon, Bonferroni correction
      figures.py             # Publication figures (300 DPI, PDF+PNG)
      uncertainty.py         # MC Dropout, deep ensembles, calibration
    search/
      predictor_nas.py       # Predictor-guided NAS (top-K selection + hill-climbing)
    utils/
      device.py              # MPS/CUDA/CPU management + seed control
      config.py, logging.py, model_utils.py
  scripts/
    run_experiments.py       # Main experiment runner (8 experiments) with resume
    run_low_n_ablation.py    # Low-N ablation: component contributions at N=211,423
    run_param_matched_control.py  # Parameter-matched control: capacity fairness test
    run_adhoc_settings.py    # Ad-hoc hyperparameter validation (5 seeds)
    run_gates_loss_comparison.py  # GATES hinge vs MSE loss comparison
    run_additional_analyses.py   # Post-hoc analyses and visualizations
    setup_nb301.py           # NAS-Bench-301 ConfigSpace fix + model download
  tests/                     # 207 tests across 8 test files
  configs/                   # Hydra/YAML configurations
```

---

## Testing

```bash
pytest tests/ -v
```

207 tests covering: model forward/backward correctness, loss function behavior, metric computation against scipy baselines, graph conversion, feature extraction, exception handling, uncertainty quantification, and end-to-end integration.

---

## Citation

```bibtex
@inproceedings{anonymous2026forge,
  title={FORGE: Adaptive Operation-Pair Gating for
         GNN-Based NAS Predictors},
  author={Anonymous},
  booktitle={International Conference on Automated Machine Learning (AutoML)},
  year={2026}
}
```

---

## References

1. Ning, X., et al. (2023). A Generic Graph-based Neural Architecture Encoding Scheme with Multifaceted Information. IEEE TPAMI. (TA-GATES: Ning et al., NeurIPS 2022.)
2. Wiener, N. (1949). Extrapolation, Interpolation, and Smoothing of Stationary Time Series. MIT Press.
3. Jaeger, H. (2014). Controlling Recurrent Neural Networks by Conceptors. Jacobs University.
4. Tikhonov, A.N. (1943). On the stability of inverse problems. Doklady Akademii Nauk SSSR.
5. Bickel, P.J. & Levina, E. (2008). Regularized estimation of large covariance matrices. Annals of Statistics.
6. Bachlechner, T., et al. (2021). ReZero is All You Need: Fast Convergence at Large Depth. UAI.
7. Gilmer, J., et al. (2017). Neural Message Passing for Quantum Chemistry. ICML.
8. Hu, W., et al. (2020). Open Graph Benchmark: Datasets for Machine Learning on Graphs. NeurIPS.
9. Xu, K., et al. (2019). How Powerful are Graph Neural Networks? ICLR.
10. Ying, C., et al. (2019). NAS-Bench-101: Towards Reproducible Neural Architecture Search. ICML.
11. White, C., et al. (2021). How Powerful are Performance Predictors in Neural Architecture Search? NeurIPS.
12. White, C., et al. (2021). BANANAS: Bayesian Optimization with Neural Architectures for Neural Architecture Search. AAAI.
13. Akhauri, Y., et al. (2024). Encodings for Prediction-based Neural Architecture Search. ICML.
14. Kadlecova, G., et al. (2024). Surprisingly Strong Performance Prediction with Neural Graph Features. ICML.
15. Ji, H., et al. (2025). Loss Functions for Predictor-based Neural Architecture Search. ICCV.
16. Dong, X. & Yang, Y. (2020). NAS-Bench-201: Extending the Scope of Reproducible Neural Architecture Search. ICLR.
17. Siems, J., et al. (2020). NAS-Bench-301 and the Case for Surrogate Benchmarks for Neural Architecture Search. NeurIPS Workshop.
18. Duan, Y., et al. (2021). TransNAS-Bench-101: Improving Transferability and Generalizability of Cross-Task Neural Architecture Search. CVPR.
19. Demsar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. JMLR.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
