# Module 11: The Experimental Framework

## Overview: Seven Experiments, Each With a Purpose

FORGE's experimental framework runs seven experiments, each designed to answer a specific question. Understanding why each exists is as important as understanding the results.

| # | Experiment | Question It Answers |
|---|-----------|-------------------|
| 1 | NB101 Main | Does FORGE beat baselines on fair comparison? |
| 2 | Ablation | Which component contributes what? |
| 3 | NB201 Cross-Benchmark | Does FORGE generalize to a different search space? |
| 4 | Ensemble + Uncertainty | Who benefits more from ensembling? How reliable are predictions? |
| 5 | Diagnostics | Does the adaptive gate actually adapt as theory predicts? |
| 6 | NB301 (DARTS) | Does FORGE scale to larger operation vocabularies? |
| 7 | TransNAS (Cross-Task) | Do operation interactions transfer across tasks? |
| 8 | "Less is More" Features | Do op-only features beat full features across data regimes? |

---

## How to Read NAS Prediction Results

### Kendall's Tau (KT)

Our primary metric. It measures how well two rankings agree:

```
KT = (concordant_pairs - discordant_pairs) / total_pairs
```

- KT = 1.0: predictor ranks everything perfectly
- KT = 0.7: good — about 85% of pairs are correctly ordered
- KT = 0.0: random guessing

Every +0.01 KT matters. With 423,624 architectures, +0.01 means ~4,236 additional pairs correctly ordered.

### Seeds and Statistical Significance

We run 50 random seeds per configuration. Each seed uses a different training split (all N training samples are used for training; there is no validation split). This gives us:
- **Mean KT** with standard deviation
- **Wilcoxon signed-rank tests** (paired by seed) with Bonferroni correction

---

## Experiment 1: NB101 Main Comparison

**Purpose:** The primary results table for the paper.

**Design:** 10 models compared at 6 training sizes (GATES protocol fractions from 0.05% to 10%), 50 seeds each. Models tell an evolutionary story:

| Step | Model | What Changes |
|------|-------|-------------|
| Baselines | GCN, GIN, GAT | Standard GNNs (no operation gating) |
| + Op gating | GATES | Post-agg destination-only gate (SOTA baseline) |
| + Pair gating | FOI-Predictor | Pre-agg pair-conditioned gate + bidirectional |
| + Decomposition | FORGE (scalar) | Base + residual with Net2Net zero init |
| + Adaptation | FORGE | Adaptive pair blending via Wiener/Tikhonov |
| + Global relay | FORGE + VN | Virtual node for global information |
| Fair VN test | GATES + VN | Does VN help GATES too? |

Comparing adjacent models isolates exactly one design decision. This is the scientific method applied to architecture design.

**Outputs:** LaTeX table, sample efficiency curves, scatter plots, statistical tests, raw JSON with wall_clock and parameter counts per run.

---

## Experiment 2: Ablation Study

**Purpose:** Isolate the contribution of each FORGE component.

**Design:** 10 ablation variants, each removing or changing ONE thing from the full FORGE framework:

| Variant | What's Different | What It Tests |
|---------|-----------------|--------------|
| forge_full | Nothing (full FORGE+VN) | Reference point |
| no_vn | Remove virtual node | VN contribution |
| no_pair | Scalar gate only (no pair residual) | FOI pair gating value |
| no_bidir | Forward-only (skip reverse pass) | Bidirectional encoding value |
| no_net2net | Random init (not zero-init residual) | Net2Net safety guarantee |
| no_adapt | Fixed pair gate (original FOI) | Adaptive mechanism value |
| full_features | 11-dim features (not 5-dim op-only) | "Less is more" finding |
| mse_loss | MSE instead of hinge ranking | Loss function choice |
| gin_baseline | GIN (no operation gating at all) | Gating vs no gating |
| gates_baseline | GATES architecture | Our approach vs SOTA design |

Fixed at N=2118 (0.5% training), 50 seeds.

**Why it matters:** A reviewer will ask "you have 5 components — which ones actually help?" This table provides the answer. If removing any component hurts, it earns its place in the framework.

---

## Experiment 3: NB201 Cross-Benchmark

**Purpose:** Validate universality — does FORGE work on a different benchmark?

NAS-Bench-201 differs from NAS-Bench-101 in fundamental ways:
- Fixed topology (4 nodes, 6 edges) vs. variable topology (2-7 nodes)
- Operations on edges vs. operations on nodes
- 15,625 architectures vs. 423,624
- Results on 3 datasets: CIFAR-10, CIFAR-100, ImageNet-16-120

**Design:** 6 models (FORGE+VN, FORGE, FOI-Predictor, GATES, GIN, RF) at 4 training sizes (50, 100, 200, 500), 50 seeds, across all 3 datasets.

**Why it matters:** If FORGE only works on NB-101, it's a benchmark-specific trick. If it works on NB-201 too, the pair-gating and adaptive mechanisms generalize across search spaces.

---

## Experiment 4: Comparative Ensemble + Uncertainty

**Purpose:** Two questions that work together:
1. **Who benefits more from ensembling?** (Can GATES close the gap by using more models?)
2. **How trustworthy are FORGE's predictions?** (Does ensemble disagreement predict actual error?)

**Design:** Train 10 individual models each of FORGE+VN and GATES. Evaluate ensembles of 1, 3, 5, 10. For each ensemble:
- Compute mean prediction (standard ensemble)
- Compute prediction standard deviation across members (uncertainty estimate)
- Measure correlation between uncertainty and actual prediction error (calibration)

**Why this is powerful:**

If FORGE x1 beats GATES x10, that's a strong practical claim: "one FORGE model is worth ten GATES models."

If FORGE's uncertainty is better calibrated (disagreement correlates with error), it means FORGE isn't just more accurate — it knows when it's uncertain. For practical NAS, this means you can trust FORGE's top-ranked architectures more confidently.

The uncertainty angle connects to the Wiener/Tikhonov theory: the adaptive gate estimates signal-to-noise at every dimension. If this information propagates to the predictions, FORGE should have naturally calibrated uncertainty.

---

## Experiment 5: Adaptive Gate Diagnostics

**Purpose:** Directly validate the core theoretical claim — that the conceptor gate adapts its complexity to the training data size.

**Design:** Train FORGE at each of the 6 training sizes, then extract the conceptor alpha values from every layer. Plot:
- Mean conceptor alpha vs. N (should go from ~0.14 at N=50 to ~0.99 at N=50000)
- Number of active hidden dimensions vs. N
- KT of FORGE vs. FORGE-scalar at each N (shows where pair gating activates)

Also computes the **~63% variance decomposition**: groups NAS-Bench-101 architectures by topology (same wiring, different operations) and measures what fraction of performance variance comes from operation choice vs. topology.

**Why it matters:** The entire theoretical contribution of FORGE rests on the claim that the gate adapts. This experiment shows it happening in practice — not just in a smoke test, but on real data across real training regimes.

---

## Experiments 6-7: NB301 and TransNAS

**Purpose:** Test FORGE at larger scale and across tasks.

- **NB-301 (DARTS space):** 8 operation types (vs. 5 in NB-101). Tests whether FOI pair gating and the conceptor mechanism scale to 64 pair interactions. Uses surrogate predictions.

- **TransNAS (7 tasks):** Same architectures evaluated on classification, autoencoding, segmentation, etc. Tests whether operation-pair interactions transfer across tasks — if conv3x3->maxpool is "good" for classification, is it also "good" for segmentation?

Both gracefully skip if the benchmark data isn't available.

---

## Experiment 8: "Less is More" Feature Comparison

**Purpose:** Rigorously test whether minimal op-only features (5d one-hot) outperform richer full features (11d, including degree, position, path counts) across data regimes.

**Design:** Compare op-only (5d) vs. full features (11d) at 4 training sizes (0.1%, 0.5%, 1%, 5%) with 20 seeds each. All other variables held constant (same model, same training protocol, same splits).

**Why it matters:** The "less is more" finding — that structural features hurt rather than help — is counterintuitive. If it holds across training sizes, it validates a core design insight: the GNN's message passing already captures structural information from topology, making hand-crafted structural features redundant or even harmful. This has practical implications for the NAS prediction community: simpler feature engineering is not just easier but genuinely better.

---

## What Every Experiment Produces

Each experiment saves:
- **Raw JSON** with per-run data: model name, training size, seed, all metrics (KT, Spearman, MSE, top-k precision), wall-clock training time, parameter count
- **LaTeX tables** with mean +/- std, bold best, significance markers
- **PDF+PNG figures** at 300 DPI
- **Statistical tests** as JSON (Wilcoxon, Bonferroni-corrected)

All results support resume — if an experiment crashes at seed 37 of 50, it picks up at seed 38 on restart.

---

## Reading the Results Honestly

### What the results SHOW
- FORGE+VN beats GATES on fair, identical-protocol comparison
- Each FORGE component contributes independently (measurable via ablation)
- The adaptive gate adapts as theory predicts (conceptor alpha scales with N)

### What the results do NOT show
- A large gap over GATES (it's ~0.008 KT — real but modest)
- That the conceptor gate alone is a game-changer (+0.001-0.002 KT empirically)
- That virtual node is FORGE-specific (GATES+VN also improves)

### What makes these experiments trustworthy
- 50 seeds per configuration (statistical significance)
- Seed-paired Wilcoxon tests with Bonferroni correction
- GATES reimplemented from official source with documented deviations
- Identical data splits, training protocol, and evaluation for all models
- Every design choice tested in isolation (10-variant ablation)

**Next:** [Module 12 — What's Next](12_whats_next.md)
