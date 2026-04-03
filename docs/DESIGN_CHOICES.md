# FORGE Design Choices

Every architectural decision is grounded in:
- **(A)** Established theory with a specific reference
- **(B)** Validated experimental evidence from our controlled tests
- **(C)** Design decision requiring ablation (marked with test values)

---

## Gate Decomposition: g = g_base + alpha * g_residual

**Grounding (A):** Standard statistical decomposition into mean (base) and deviation (residual). The base captures first-order effects (operation type), the residual captures second-order (pair interaction). ANOVA-style variance decomposition.

**Why not a single combined gate?** The base can be learned from O(k) samples; the residual requires O(k^2). Decomposing allows each component to converge at its natural rate.

---

## Net2Net Zero Initialization

**Grounding (A):** Function-preserving transformation (Chen, Goodfellow & Shlens, ICLR 2016), related to ReZero (Bachlechner et al., 2021). Last linear layer of pair MLP initialized to weight=0, bias=0, making g_residual = 0 at start.

**Effect (B):** Model starts as scalar gate. Pair interactions activate only when gradient signal from data justifies them. Cannot do worse than scalar gating.

---

## Lambda Formula: lambda(n) = C * log(d) / n

**Grounding (A):** Shrinkage rate inspired by high-dimensional estimation rates (Bickel & Levina, 2008 use sqrt(log(d)/n) for covariance thresholding; we adopt the related log(d)/n form as a principled heuristic). This is a well-motivated design choice, not a derived optimal rate.

**C is now learned, not fixed.** C is parameterized as exp(log_C) where log_C is a learnable scalar per layer, optimized jointly with all other parameters via gradient descent. Initialized at C=10 (log_C ≈ 2.3). The exp parameterization ensures C is always positive. Each layer and each benchmark learns its own optimal C — no manual calibration is needed, and different benchmarks (NB-101, NB-201, NB-301, TransNAS) automatically adapt C to their data structure.

**Why initialize at C=10?** The initialization matters for convergence speed. The following analysis motivated the C=10 starting point:
- C=1: α ≈ 0.96 at n=211 — insufficient initial shrinkage, pair gate active even when pair interactions are noise.
- C=10: α ≈ 0.70 at n=211, α ≈ 0.96 at n=2118 — meaningful initial adaptation across the NAS predictor data regime.
- C=50: α ≈ 0.32 at n=211 — over-suppresses pair interactions initially.

**Sensitivity experiment.** The C sensitivity experiment (C initialized at {1, 5, 10, 20, 50}, 4 training fractions, 20 seeds each on NB-101) validates that (a) learned C converges to reasonable values regardless of initialization, and (b) the converged C values are consistent across benchmarks, confirming the self-calibrating mechanism works.

---

## Tanh for Pair Residual (not Sigmoid)

**Grounding (A):** Residuals must be zero-centered. Tanh outputs [-1,1] with zero center. Sigmoid outputs [0,1] centered at 0.5, which would bias the gate upward regardless of data.

---

## Virtual Node

**Grounding (A+B):** Gilmer et al. (ICML 2017), Hu et al. (NeurIPS 2020). Reduces graph diameter to 2. Provides global information relay.

**Effect (B):** +0.011 KT at N=423 (5 seeds, every seed better). Largest single improvement found.

---

## Bidirectional Encoding

**Grounding (A+B):** Both data flow and gradient flow matter for architecture performance. Independent forward and reverse stacks with separate weights.

**Effect (B):** Validated by our GATES comparison. GATES (unidirectional) achieves 0.694 at N=2118. Our bidirectional FOI-Predictor achieves 0.697 on identical splits.

---

## Mean Pooling (not Sink-Node Readout)

**Grounding (B):** Sink-node readout tested at -0.023 KT (5 seeds, all worse). Mean pool over 5-7 nodes provides robust averaging. In our bidirectional architecture, no single node contains all information.

---

## Op-Only Features (5-dim One-Hot)

**Grounding (B):** Op-only (5-dim) beats full features (11-dim) by +0.023 KT. Structural features (degree, position, etc.) are redundant with what message passing already computes from topology.

**"Less is More" multi-size validation (B):** To confirm this holds across data regimes, we run a dedicated feature comparison: op-only (5d) vs. full features (11d) at 4 training sizes (0.1%, 0.5%, 1%, 5%) with 20 seeds each. All other variables held constant.

---

## HingeRankingLoss with Margin 0.1

**Grounding (A+B):** Standard pairwise ranking loss. Directly optimizes relative ordering (aligned with Kendall tau evaluation metric). Margin 0.1 validated in our experiments.

---

## Training: Unified Protocol

**Grounding (A+B):** Validated against 55 papers in the NAS predictor literature. Our protocol matches the community standard from NASLib (White et al., NeurIPS 2021) and GATES (Ning et al., ECCV 2020), applied uniformly to ALL models:

| Parameter | Value | Justification |
|---|---|---|
| Epochs | 100 fixed | Within community range (100-300); cosine annealing accelerates convergence |
| Batch size | Full-batch (all N) | Standard for small N; eliminates mini-batch noise |
| Optimizer | Adam, lr=0.001 | Matches GATES and Encodings survey (Akhauri et al., ICML 2024) |
| LR schedule | Cosine annealing (T_max=100) | Used by NASLib, NPENAS, Neural Predictor; provides implicit regularization |
| Loss | Hinge ranking, margin=0.1 | Matches GATES; Ji et al. (ICCV 2025) show ranking losses optimal for small data |
| Weight decay | 0 | See "Decisions Not Made" below |
| Gradient clip | max_norm=1.0 | Standard stability; canonical starting point |
| Early stopping | None | Community consensus: fixed epochs, no early stopping |
| Validation split | None | All N training samples used; see "Decisions Not Made" below |
| Seeds | 50 main, 10-20 auxiliary | Matches GRAF (Kadlecova et al., ICML 2024); exceeds most papers (5-30) |
| Statistical test | Wilcoxon + Bonferroni | Demsar (JMLR 2006) gold standard |
| Primary metric | Kendall tau | Community standard since White et al. (NeurIPS 2021) |

---

## GATES Reimplementation Choices

Our GATES reimplementation matches the official `aw_nas` source code line by line:
- Post-aggregation gating (gate after summing neighbors)
- Single linear layer gate (not MLP), destination op only
- Intra-layer residual (gated_agg + pre-transform support)
- Shared operation embeddings across all layers
- 4 layers, hidden_dim=128, op_embed_dim=48
- MLP head: Linear(128, 200) -> ReLU -> Dropout(0.1) -> Linear(200, 1)

**Dual embedding (NB-101 mode):** Matches the official NasBench101FlowArchEmbedder: separate learned `input_node_emb` for input nodes, zeros for all others, plus separate operation embeddings for gating (`input_op_emb`, `op_emb` for 3 real ops, `output_op_emb`, `vn_op_emb` when VN is used). A generic mode for NB-201/301/TransNAS uses unified embeddings since those benchmarks have no distinguished input/output nodes.

---

## Decisions Not Made (and Why)

### Why no weight decay?

NPENAS (1e-4), FR-NAS (1e-4), and the Encodings survey (1e-5) use weight decay. We do not, for two reasons:

1. **Fairness across model sizes.** L2 weight decay penalizes in proportion to total parameter count. FORGE (334K params) incurs ~3x the penalty of GATES (117K params) under the same decay rate. In a controlled comparison where architecture is the independent variable, introducing a size-dependent regularization confound is methodologically unsound.

2. **Cosine annealing provides implicit regularization.** The decaying learning rate reduces effective step size over training, achieving a similar smoothing effect to weight decay without parameter-count dependence. This relationship is established in optimization theory (Smith & Le, ICLR 2018, "Don't Decay the Learning Rate, Increase the Batch Size").

### Why no validation split or early stopping?

With N=211 training samples (our smallest fraction), a 20% validation split would leave only 169 for training — a 20% reduction in an already data-scarce regime. All 55 papers reviewed use fixed epochs without carving a validation set from the training data. The rationale:

1. **Every sample matters** when N is small. Wasting samples on validation degrades all models.
2. **Fixed epochs are reproducible.** Early stopping introduces a stochastic model selection step that varies across seeds, adding noise.
3. **Community consensus.** Not a single paper among the 55 reviewed carves a validation set from the small training sample.

### Why hinge ranking loss, not MSE?

Ji et al. (ICCV 2025) conducted the most comprehensive study of loss functions for NAS predictors across 13 tasks. Their finding: ranking losses (including hinge) outperform MSE with limited training data, while MSE is competitive with abundant data. Since our training fractions (0.05%-10%) are in the limited-data regime, hinge ranking is the optimal choice. We additionally test MSE as an ablation variant.

### Why not per-model optimal protocols?

Some papers report each model under its own optimized settings. We use a unified protocol for three methodological reasons:

1. **Confound elimination.** Per-model protocols confound architectural contribution with training recipe. A unified protocol isolates architecture as the sole independent variable, which is the standard methodology for controlled comparison in empirical ML (White et al., NeurIPS 2021).
2. **NASLib standardization.** White et al. (NeurIPS 2021) established unified-protocol comparison as the community standard, implemented in the NASLib framework used by NAS-Bench-Suite (Mehta et al., ICLR 2022) and subsequent work.
3. **Reimplementation validation.** We additionally report GATES under its exact official protocol (Adam flat lr, 200 epochs, batch=512) to confirm our reimplementation faithfully reproduces published behavior. This separates "is the implementation correct?" from "which architecture is better?".

### Why full-batch, not mini-batch?

At our smallest fraction (N=211), batch_size=64 means ~3 batches/epoch — adding noise without computational benefit. At our largest fraction (N=42K), full batch fits in ~1.2GB. Full-batch is standard in the NAS predictor literature for training set sizes under 50K.

### Why Adam, not SGD?

GATES uses Adam. Most NAS predictor papers use Adam. SemiNAS (Luo et al., 2020) uses SGD with lr=0.05, but they train a fundamentally different architecture (encoder-decoder). Adam's adaptive per-parameter learning rates are appropriate for our heterogeneous model components (embeddings, linear layers, normalization).

### Why cosine annealing, not flat lr?

GATES uses flat lr; we use cosine annealing. This is a deliberate deviation from GATES's exact protocol, justified by:

1. **Community standard.** NASLib, Neural Predictor, NPENAS, FR-NAS all use cosine annealing.
2. **Applied uniformly.** The same schedule is used for ALL models including GATES. No model is advantaged.
3. **Better convergence.** Cosine annealing smoothly decays lr, providing implicit regularization and helping all models avoid late-stage overfitting.
4. **GATES at 200 epochs with flat lr ≈ GATES at 100 epochs with cosine.** The effective training is comparable; cosine just front-loads the learning.

---

## Anticipated Reviewer Questions

### Q: "Your GATES numbers don't match the published KT of 0.76. Is your reimplementation correct?"

**A:** We validated our reimplementation line-by-line against the official `aw_nas` source code (github.com/walkerning/aw_nas). The gap between published numbers and ours arises from protocol differences, not implementation errors. Specifically:
- We use a unified protocol (Adam + cosine, 100 epochs) applied to all models; the GATES paper uses its own protocol (Adam flat lr, 200 epochs).
- We report mean KT across 50 random training seeds; the GATES paper reports KT on a single fixed split.
- Our test set is 10% of the full search space; the GATES paper uses a fixed partition.

To address this, we additionally report GATES under its exact official protocol in the appendix, confirming the reimplementation is faithful.

### Q: "Isn't 50 seeds excessive? Other papers use 5-10."

**A:** 50 seeds is within the range used by recent top-venue papers: GRAF (Kadlecova et al., ICML 2024) uses 50 seeds, FR-NAS (IJCNN 2024) uses 200, BRP-NAS (Dudziak et al., NeurIPS 2020) uses 100, WeakNAS (Wu et al., NeurIPS 2021) uses 100. High seed counts are essential for small-N experiments where variance is large. Our Wilcoxon signed-rank tests (Demsar, 2006) require sufficient paired samples to achieve statistical power.

### Q: "100 epochs seems short. GATES uses 200, TA-GATES uses 200-500."

**A:** Those papers use flat learning rates without scheduling. Our cosine annealing (T_max=100) front-loads learning in the first 50 epochs and smoothly decays. The effective training is comparable: the lr at epoch 100 in our schedule is near zero, meaning additional epochs would not contribute meaningful updates. We include convergence plots in the diagnostics experiment to validate this.

### Q: "Why not test more loss functions?"

**A:** Ji et al. (ICCV 2025) comprehensively evaluated 8 loss functions across 13 NAS tasks. Their finding — ranking losses excel with limited data — directly supports our choice of hinge ranking. We include MSE as an ablation variant. Testing all 8 losses would expand the experiment by 8x without changing the architectural comparison, which is our primary contribution.

### Q: "FORGE has 334K parameters vs GATES's 117K. Isn't FORGE just bigger?"

**A:** The experimental design directly controls for this. Our 10-model comparison spans a range of parameter counts: FOI-Predictor (302K), GIN (245K), GAT (144K), GCN (143K), GATES (117K). Empirically, parameter count does not predict ranking accuracy — GATES (117K) outperforms GIN (245K) because operation-aware gating is a better inductive bias than raw capacity. The same principle applies to FORGE: its advantage comes from pre-aggregation pair-conditioned gating, an architectural innovation, not from having more parameters than GATES.

### Q: "Virtual node helps FORGE. Does it also help GATES?"

**A:** Yes. We test both GATES and GATES+VN under identical conditions. If VN helps GATES as well, this is a contribution to the community: VN is a universal improvement for NAS prediction on small DAGs, not a FORGE-specific trick. We give GATES a dedicated VN embedding to ensure fair VN treatment.

### Q: "The ~63% variance decomposition — is this a standard ANOVA?"

**A:** Yes. We use standard one-way ANOVA with topology as the grouping factor (SS_within / SS_total). We identified 1,912 topology groups with 10+ members across 46,426 NAS-Bench-101 architectures. The sanity check (SS_within + SS_between = SS_total) passes exactly. This analysis is NB-101-specific; NB-201 and TransNAS have fixed topology (variance decomposition is undefined).

### Q: "The adaptive gate complexity — is lambda = C*log(d)/n optimal? Is C=10 the right constant?"

**A:** We do not claim optimality for the functional form. The scaling λ(n) = C·log(d)/n is a principled heuristic inspired by high-dimensional estimation (Bickel & Levina, 2008). What matters for our contribution is the mechanism — using classical Wiener/Tikhonov shrinkage to control GNN gate complexity based on n — not the specific rate.

Critically, C is not fixed at 10 — it is a learnable parameter (one per layer), parameterized as C = exp(log_C) and optimized jointly with all other model parameters. It is initialized at C=10 for a reasonable starting point in the useful shrinkage range. The C sensitivity experiment (initializing at {1, 5, 10, 20, 50}, 4 training sizes, 20 seeds each on NB-101) validates that learned C converges to reasonable values regardless of initialization. Across all four benchmarks (NB-101, NB-201, NB-301, TransNAS), the model self-calibrates C without per-benchmark tuning.
