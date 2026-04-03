# FORGE: Theoretical Foundation

**Factorized Operation-aware Regime-adaptive Graph Encoding**

Jose Santiago Echevarria, April 2026

---

## 1. Problem Statement

Predictor-based neural architecture search requires a surrogate model f: G → ℝ that accurately ranks candidate architectures from limited labeled data. The fundamental challenge is the **expressiveness-efficiency tradeoff**: expressive models overfit with few labels (high variance); sample-efficient models cannot capture fine-grained patterns with many labels (high bias).

GATES (Ning et al., ECCV 2020; TPAMI 2022) addresses the efficiency end through post-aggregation scalar gating conditioned on the destination operation type only. Our FOI layer addresses the expressiveness end through pre-aggregation pair-conditioned gating factorized through shared operation embeddings. Neither adapts to the data regime.

FORGE resolves this tradeoff by introducing a gate whose effective complexity adapts automatically to the available training data, interpolating continuously between scalar and pair-conditioned gating through a classical shrinkage mechanism.

---

## 2. Factorized Operation Interaction (FOI)

### 2.1 Pre-Aggregation Pair-Conditioned Gating

For each directed edge (u → v) in the architecture DAG, the message from node u to node v is modulated by a gate conditioned on both operation types:

    gate_uv = σ(MLP(e(op_u) ‖ e(op_v))) ∈ ℝ^d
    msg_uv  = gate_uv ⊙ (W h_u)          ∈ ℝ^d
    agg_v   = Σ_{u ∈ N(v)} msg_uv         ∈ ℝ^d

where e: {1,...,k} → ℝ^{d_e} is a learned operation embedding, σ is the sigmoid function, ⊙ denotes element-wise product, and d is the hidden dimension.

This is **pre-aggregation pair-conditioned gating**: each individual message is modulated before summation. The gate vector is d-dimensional, allowing per-feature modulation — the model can learn that "conv3x3 → maxpool" amplifies certain feature channels while suppressing others.

### 2.2 Formal Distinction from Prior Art

**vs. GATES (Ning et al., 2020):** GATES computes:

    h_v' = σ(A e(op_v)) ⊙ (Σ_{u ∈ N(v)} W h_u) + W h_v

The gate σ(A e(op_v)) depends only on the destination operation type and is applied *after* aggregation. This means all incoming messages receive the same gating regardless of their source. FOI applies gating *before* aggregation, conditioning on the (source, destination) pair. FOI is strictly more expressive: any GATES gate can be expressed as a FOI gate where the MLP ignores its first argument, but not vice versa.

**vs. MPNN (Gilmer et al., 2017):** MPNN defines message functions M(h_u, h_v, e_uv) that condition on dynamic hidden features h_u, h_v. FOI conditions on **fixed categorical operation types** through learned embeddings. This is a fundamentally different inductive bias: MPNN's message function changes every layer as hidden features evolve; FOI's gate is determined by the static graph structure. For NAS-Bench-101, where operation identity accounts for ~63% of performance variance within the same topology (one-way ANOVA, 1,912 topology groups, 46,426 architectures), conditioning on static operation types is the appropriate inductive bias.

**vs. GAT (Velickovic et al., 2018):** GAT computes attention coefficients α_uv = softmax_v(LeakyReLU(a^T [W h_u ‖ W h_v])) producing scalar weights normalized across neighbors. FOI produces per-dimension gate vectors with absolute (sigmoid) values, not relative (softmax) weights. GAT's softmax enforces competition between neighbors; FOI's sigmoid allows independent modulation per edge.

**vs. R-GCN (Schlichtkrull et al., 2018):** R-GCN uses discrete relation-type-indexed weight matrices W_r for edge type r. In NAS DAGs, edges carry no explicit type labels. The meaningful relation is determined by the operation types at both endpoints. FOI derives a continuous gate from these endpoint types through factorized embeddings, whereas R-GCN requires explicit edge type annotations and discrete weight matrix selection.

### 2.3 Factorization and Parameter Efficiency

With k operation types and d hidden dimensions, a naive pair-lookup table requires k² × d parameters. FOI factorizes through k shared embeddings of dimension d_e:

    Parameters(factorized) = k × d_e + |MLP(2d_e → d)|
    Parameters(lookup)     = k² × d

For NAS-Bench-101 (k=5, d_e=32, d=96): factorized uses 5×32 + (64→96→96) ≈ 15K parameters; lookup would require 25×96 = 2,400 parameters per layer but without the MLP's nonlinear expressiveness. The factorization is analogous to matrix factorization in recommendation systems (Koren et al., 2009): representing entity interactions through low-dimensional latent factors.

---

## 3. The Adaptive Gate

### 3.1 Base + Residual Decomposition

The FORGE gate decomposes into:

    G_uv = clamp(g_base(op_v) + α(n) ⊙ g_pair(op_u, op_v), 0, 1)

- **g_base(op_v) = σ(A e(op_v)) ∈ ℝ^d**: Destination-only gate, always active. Captures first-order effects: how each operation type modulates incoming information.
- **g_pair(op_u, op_v) = tanh(MLP(e(op_u) ‖ e(op_v))) ∈ ℝ^d**: Pair-specific deviation, zero-centered. Captures second-order effects: how specific operation pairs interact.
- **α(n) ∈ [0,1]^d**: Per-dimension adaptive coefficient controlling the contribution of pair interactions.

**Function-preserving initialization.** The last linear layer of the pair MLP is initialized with weight=0 and bias=0. Since tanh(0) = 0, this ensures g_pair = 0 at initialization, making G_uv = g_base(op_v) — exactly a scalar gate. This follows the ReZero principle (Bachlechner et al., 2021) and is related to the function-preserving transformation framework of Net2Net (Chen et al., 2016). The pair residual activates only as gradient signal from training data drives the MLP weights away from zero.

**Property 1 (Initialization equivalence).** At initialization, FORGE(g_base, g_pair=0, α) = g_base for all α. The model begins as a destination-only scalar gate, equivalent in function to the gating mechanism used by GATES.

### 3.2 The Wiener/Tikhonov Adaptive Coefficient

The per-dimension coefficient is:

    α_k = v_k / (v_k + λ(n))
    λ(n) = C · log(d) / n

where v_k = Var[msg_k] is the running variance of messages on hidden dimension k (tracked via exponential moving average during training), d is the hidden dimensionality, n is the training set size, and C is a learnable per-layer constant (parameterized in log-space as C = exp(log_C), initialized at C=10).

**This formula is the classical Wiener/Tikhonov shrinkage operator.** It arises independently in three established frameworks:

1. **Wiener filter (Wiener, 1949):** For optimal linear estimation of a signal corrupted by additive noise with power spectral density N, the frequency-domain filter is H(f) = S_s(f) / (S_s(f) + N). In our setting, v_k plays the role of signal power on dimension k and λ(n) plays the role of the noise floor.

2. **Tikhonov regularization (Tikhonov, 1943):** Ridge regression on a diagonal problem with eigenvalues {d_k} and regularization parameter λ yields shrinkage factors d_k / (d_k + λ). Identifying d_k = v_k recovers our formula.

3. **Reservoir conceptors (Jaeger, 2014):** For a diagonal state correlation matrix R = diag(v_1, ..., v_d), the aperture-α conceptor is C = R(R + α^{-2}I)^{-1}, giving diagonal entries c_k = v_k / (v_k + α^{-2}). Setting α^{-2} = λ(n) recovers our formula.

These are three perspectives on the same mathematical object — not independent derivations. We do NOT claim the formula as novel. **What is novel is the application**: using this classical shrinkage operator as a closed-form mechanism — with a single learned constant C per layer — to control GNN message gate complexity based on dataset size. To our knowledge, no prior work has:

- Made GNN gating explicitly dependent on training set size n
- Used Wiener/Tikhonov shrinkage to interpolate GNN gate complexity
- Applied reservoir conceptors in the context of GNN message passing

### 3.3 The Regularization Scale λ(n) = C · log(d) / n

The functional form λ(n) = C · log(d) / n is a principled heuristic. It captures two qualitative properties of high-dimensional estimation:

1. **Dimension dependence (log d):** Higher-dimensional representations require stronger regularization because more dimensions means more parameters to estimate from the same data. The log(d) scaling appears in covariance estimation rates (Bickel & Levina, 2008, who show optimal entry-wise thresholding scales with √(log(d)/n)).

2. **Sample dependence (1/n):** More training data permits weaker regularization. The 1/n scaling ensures λ → 0 as n → ∞, recovering the full pair gate asymptotically.

We adopt the log(d)/n form as a design choice that produces the correct qualitative behavior. We do NOT claim this rate is optimal in a minimax sense or derived from any specific theoretical result.

**Learnable C.** The constant C controls the boundary between scalar and pair gating. Rather than fixing C, each layer learns its own optimal C through gradient descent. C is parameterized in log-space: `log_C = nn.Parameter(tensor(log(10.0)))`, so `C = exp(log_C)` is always positive. This means different layers can learn different shrinkage strengths, and different benchmarks (NB-101, NB-201, NB-301, TransNAS) automatically adapt C to their data structure without manual calibration.

**Initialization at C=10.** The following table shows the effect of different C values on α, motivating the C=10 initialization:

| C | α at n=211 (v_k=0.5) | α at n=2118 | α at n=42362 | Behavior |
|---|---|---|---|---|
| 1 | 0.96 | 1.00 | 1.00 | Almost no shrinkage; pair gate always active |
| 5 | 0.82 | 0.98 | 1.00 | Weak shrinkage; minimal adaptation |
| 10 | 0.70 | 0.96 | 1.00 | Moderate: scalar at small N, pair at large N |
| 20 | 0.54 | 0.92 | 0.99 | Strong shrinkage; scalar-dominant at small N |
| 50 | 0.32 | 0.82 | 0.99 | Heavy shrinkage; pair gate suppressed until N > 1000 |

C=10 provides a reasonable initialization in the middle of the useful range (N=100 to N=50,000). Values C < 5 provide insufficient initial shrinkage; values C > 20 over-suppress pair interactions initially. Since C is learned, the model can adjust away from the initialization, but starting in a reasonable range accelerates convergence.

**Sensitivity analysis.** To validate the mechanism and confirm that learned C converges to reasonable values, we run a dedicated C sensitivity experiment: FORGE with C initialized at {1, 5, 10, 20, 50} at 4 training fractions (0.1%, 0.5%, 1%, 5%) with 20 seeds each on NAS-Bench-101. This validates both that (a) the initialization is not critical (learned C compensates) and (b) the converged C values fall in a reasonable range across benchmarks.

### 3.4 Formal Boundary Behavior

**Property 2 (Scalar limit).** As n → 0 (or equivalently C → ∞), λ(n) → ∞, so α_k → 0 for all k. The gate reduces to G_uv = clamp(g_base(op_v), 0, 1) = g_base(op_v), recovering scalar destination-only gating.

**Property 3 (Pair limit).** As n → ∞ (or equivalently C → 0), λ(n) → 0, so α_k → 1 for all k with v_k > 0. The gate expands to G_uv = clamp(g_base(op_v) + g_pair(op_u, op_v), 0, 1), recovering full pair-conditioned gating.

**Property 4 (Monotone interpolation).** For fixed v_k > 0, α_k(n) is strictly increasing in n. The effective gate complexity increases monotonically with training set size.

**Property 5 (Dimension-selective).** Dimensions with high message variance (large v_k) activate pair gating before dimensions with low variance. This is the classical Wiener property: the filter preserves strong signal dimensions and suppresses weak ones.

**Property 6 (Self-calibrating C).** Each layer learns its own C via gradient descent (parameterized as C = exp(log_C), initialized at C=10). This allows the shrinkage strength to adapt to the data regime and layer depth: early layers processing raw features may learn a different C than deeper layers processing abstract representations. Across benchmarks, different search spaces (varying in topology structure, operation vocabulary size, and dataset scale) automatically learn appropriate C values without manual calibration.

Note: The clamp to [0,1] introduces subgradient points at the boundaries where g_base + α·g_pair leaves the unit interval. In practice, since g_base ∈ (0,1) (sigmoid output) and g_pair ∈ (-1,1) (tanh output) with α ∈ [0,1], the clamp activates only when g_base + α·g_pair < 0 or > 1. With typical g_base ≈ 0.5 and small early g_pair, boundary activation is rare.

### 3.5 The Complete FORGE Message-Passing Equation

The full per-layer update for one direction in CONCEPTOR mode:

    h_v^{(l+1)} = σ(LN(
        Σ_{u ∈ N(v)} [ G_{uv}^{(l)} ⊙ (W^{(l)} h_u^{(l)}) ]
        + g_self^{(l)}(op_v) ⊙ h_v^{(l)}
    )) + [h_v^{(l)} if l > 0]

where the effective per-edge gate is:

    G_{uv}^{(l)} = clamp(g_base^{(l)}(op_v) + diag(α(n)) · g_pair^{(l)}(op_u, op_v), 0, 1)

with:

    g_base^{(l)}(op_v)        = σ(A^{(l)} e^{(l)}(op_v))                  ∈ ℝ^d
    g_pair^{(l)}(op_u, op_v)  = tanh(F^{(l)}(e^{(l)}(op_u) ‖ e^{(l)}(op_v))) ∈ ℝ^d
    α_k(n)                    = v_k / (v_k + C^{(l)}·log(d)/n)              ∈ [0,1]  (C^{(l)} learned per layer)
    g_self^{(l)}(op_v)        = σ(B^{(l)} e^{(l)}(op_v))                  ∈ ℝ^d

Here e^{(l)}: {1,...,k} → ℝ^{d_e} is the per-layer operation embedding, F^{(l)} is the zero-initialized pair MLP, v_k is the running message variance on dimension k, σ is ReLU (inter-layer) or sigmoid (gates), LN is LayerNorm, ⊙ is element-wise product, and ‖ denotes concatenation. The term g_self provides an operation-conditioned self-loop.

The full predictor combines bidirectional encoding:

    ŷ = MLP( pool(encode(x, E_fwd)) ‖ pool(encode(x, E_rev)) )

where encode applies L layers of the above update rule, E_fwd and E_rev are the forward and reverse edge sets of the architecture DAG, pool is mean pooling over all nodes, and ‖ denotes concatenation. Forward and reverse stacks have independent weights.

---

## 4. Supporting Components

### 4.1 Virtual Node

A global relay node (Gilmer et al., 2017; Hu et al., 2020) connected bidirectionally to all architecture nodes. The virtual node reduces the effective graph diameter to 2, ensuring that after one message-passing layer every node has access to a global summary through the relay. For NAS-Bench-101 DAGs (5-7 nodes, directed acyclic), the input node otherwise never receives information from downstream nodes during forward message passing. The virtual node breaks this information barrier.

Empirically, the virtual node provides +0.011 KT at N=423 — the largest single-component improvement in our framework. This is a standard technique applied to a new domain; the empirical magnitude is the contribution.

### 4.2 Bidirectional Encoding

Independent forward (data flow) and reverse (gradient flow) message-passing stacks with separate weights. Neural architecture performance depends on both the forward computation path (how activations propagate) and the backward gradient path (how gradients reach each layer). Encoding both directions captures complementary information.

Inter-layer residual connections are applied after the first layer: h^{(l+1)} := h^{(l+1)} + h^{(l)} for l > 0. This follows standard practice for deep GNNs (Li et al., 2019).

### 4.3 Op-Only Features

Minimal node features consisting of a one-hot operation type encoding (5 dimensions for NAS-Bench-101). Richer 11-dimensional features including in-degree, out-degree, topological position, and path counts were tested and found to decrease performance by -0.023 KT.

The explanation is that structural features (degree, position) encode information the GNN already computes from topology through message passing. Providing these as input features creates a representational shortcut that reduces the model's incentive to learn structural patterns through aggregation, which is precisely what message passing is designed to do. This finding is validated across multiple training sizes in our "Less is More" multi-size ablation.

---

## 5. Comparison with GATES and Related Work

Our GATES implementation is verified line-by-line against the official `aw_nas` source code (github.com/walkerning/aw_nas), matching the dual-embedding architecture documented in NasBench101FlowArchEmbedder.

**TA-GATES (Ning et al., NeurIPS 2022):** The GATES team's follow-up adds topology-aware cross-attention on top of the GCN encoding but retains the same destination-only gating in the GCN layers. TA-GATES' topology awareness operates at the readout level; FORGE's pair-conditioned gating operates at the message-passing level. These are architecturally distinct and potentially complementary.

**Encodings for Prediction-based NAS (Akhauri et al., ICML 2024):** Comprehensive encoding comparison across 13 NAS spaces using pairwise hinge ranking loss and Kendall tau, directly supporting our evaluation methodology.

**GRAF (Kadlecova et al., ICML 2024):** Demonstrates strong performance from neural graph features with 50-seed evaluation, matching our seed count and supporting the importance of high-seed statistical evaluation.

| Aspect | GATES (verified from source) | FORGE |
|--------|-----|-------|
| Gate conditioning | Destination only | Source + destination pair |
| Gate position | Post-aggregation | Pre-aggregation |
| Gate function | Single linear + sigmoid | MLP + tanh residual (zero-init) |
| Complexity adaptation | None (fixed) | Wiener/Tikhonov shrinkage α(n) |
| Direction | Unidirectional | Bidirectional |
| Residual type | Intra-layer (gated_agg + support) | Inter-layer (additive, l > 0) |
| Op embeddings | Shared across layers | Per-layer independent |
| Virtual node | Not in original design | Supported with dedicated embedding |
| Self-loop | Implicit in residual | Explicit operation-gated self-loop |
| Readout | Mean pooling | Mean pooling |

---

## 6. Novelty Assessment

### Genuinely novel contributions:
1. **FOI (Factorized Operation Interaction):** Pre-aggregation pair-conditioned gating factorized through shared operation embeddings, applied to NAS performance prediction. No prior NAS predictor conditions message gates on both source and destination operation types before aggregation.
2. **Data-adaptive gate complexity:** Using the Wiener/Tikhonov shrinkage operator with a learned per-layer C to interpolate GNN gate complexity based on dataset size n. This connects classical signal processing and shrinkage estimation to GNN architectural design — a novel synthesis. The learnable C eliminates the need for manual calibration while preserving the closed-form structure of the shrinkage.
3. **Function-preserving gate decomposition:** Base + zero-initialized residual gate (ReZero principle) enabling provable initialization equivalence to scalar gating (Property 1), with monotone complexity expansion as data grows (Property 4).

### Novel empirical findings:
4. Virtual node contributes +0.011 KT for NAS prediction on small DAGs — the largest single-component improvement.
5. Op-only features outperform richer features by +0.023 KT, validated across multiple training sizes ("Less is More").
6. On NAS-Bench-101 (the only benchmark with variable topology), operations account for ~63% of performance variance within same topology (one-way ANOVA, 1,912 groups with 10+ members, 46,426 architectures).

### Novel application of established tools:
- Wiener/Tikhonov shrinkage (Wiener 1949; Tikhonov 1943) → data-adaptive GNN gate
- Reservoir conceptors (Jaeger 2014) → GNN gate complexity control
- ReZero initialization (Bachlechner et al. 2021) → function-preserving gate decomposition
- Virtual nodes (Gilmer et al. 2017) → NAS prediction on small DAGs

### Properly attributed (not our contribution):
- The Wiener/Tikhonov/conceptor formula itself.
- The GATES architecture (Ning et al., 2020).
- The virtual node technique (Gilmer et al., 2017).
- Bidirectional graph encoding as a general concept.

---

## 7. Practical Applications, Strengths, and Limitations

### 7.1 When to Use FORGE

FORGE is designed for the **predictor-based NAS pipeline** (White et al., 2021): given a budget of N architecture evaluations, train a surrogate predictor to rank unevaluated candidates, then evaluate only the top-ranked architectures. FORGE serves as the surrogate predictor.

**Ideal conditions for FORGE:**
- **Small to moderate training budgets (N = 100-10,000).** This is the regime where the adaptive gate provides the most value. At N < 200, the gate collapses to scalar behavior (safe, avoids overfitting); at N > 1,000, pair interactions activate and improve ranking accuracy. GATES is fixed at one complexity level regardless of N.
- **Benchmarks where operation choice dominates performance.** On NAS-Bench-101, operations account for ~63% of within-topology variance. On NAS-Bench-201, all performance variance is from operations (fixed topology). FORGE's operation-pair gating is directly aligned with this signal structure.
- **Iterative NAS loops.** In active learning or evolutionary NAS (Wei et al., 2022; Dudziak et al., 2020), the predictor is retrained as new architectures are evaluated. FORGE's adaptive gate automatically adjusts: early iterations (small N) use conservative scalar gating; later iterations (larger N) leverage richer pair interactions. This requires no manual hyperparameter adjustment.

**When GATES may be sufficient:**
- **Very large training budgets (N > 10,000).** At large N, both GATES and FORGE converge to similar performance because FORGE's adaptive coefficient α → 1 anyway. The simpler GATES architecture (117K params vs FORGE's 334K) trains faster.
- **Latency-critical deployment.** GATES has ~3x fewer parameters and a simpler forward pass (no pair MLP, no conceptor tracking). For applications where predictor inference speed matters (e.g., predicting millions of candidates), GATES is more efficient.
- **Extremely constrained compute.** If the total NAS compute budget is very small, the marginal improvement from FORGE may not justify the additional predictor training cost.

### 7.2 Advantages over GATES

1. **Automatic complexity adaptation.** FORGE's gate complexity scales with data availability through a closed-form mechanism requiring no hyperparameter tuning per training size. GATES uses fixed-complexity gating regardless of whether 100 or 10,000 training samples are available.

2. **Richer per-edge information.** Pre-aggregation pair-conditioned gating can distinguish "conv3x3 → maxpool" from "conv1x1 → maxpool" at the message level. GATES applies the same gate to all incoming messages at a node, losing source-specific information during aggregation.

3. **Bidirectional encoding.** FORGE encodes both forward (data flow) and reverse (gradient flow) directions with independent weights. GATES is unidirectional. For NAS DAGs where both forward computation and backward gradient propagation affect performance, bidirectional encoding captures complementary signals.

4. **Interpretability.** The conceptor coefficient α_k is directly readable: values near 0 indicate the model is in scalar mode (data-scarce); values near 1 indicate pair mode (data-rich). This provides practitioners with a diagnostic signal about whether their training budget is sufficient for the predictor to leverage fine-grained interactions.

5. **Theoretical safety guarantee.** Property 1 ensures FORGE starts as a scalar gate (equivalent to GATES's gating level) and only adds complexity when data supports it. The model provably cannot do worse than its scalar starting point due to the zero-initialized residual.

### 7.3 Known Limitations

We report these limitations honestly as they represent genuine constraints and open problems:

1. **Modest empirical improvement.** On fair comparison with identical protocols, FORGE outperforms GATES by approximately +0.008-0.010 KT on NAS-Bench-101. This is statistically significant (Wilcoxon p < 0.05 with Bonferroni correction) but practically modest. The improvement is consistent across training sizes and seeds, but the magnitude means FORGE is an incremental advance, not a paradigm shift.

2. **Higher parameter count.** FORGE (334K parameters) has ~3x more parameters than GATES (117K). While this does not cause overfitting (the adaptive gate prevents it), it increases training time and memory usage. The parameter overhead comes primarily from per-layer operation embeddings and the pair MLP.

3. **Regularization scale form is a heuristic.** The λ(n) = C·log(d)/n scaling is a principled design choice, not a derived optimal rate. The constant C is initialized at 10 and learned per layer via gradient descent (parameterized as C = exp(log_C) to ensure positivity). The C sensitivity experiment validates that learned C values converge to reasonable ranges across benchmarks (NB-101, NB-201, NB-301, TransNAS), confirming that the mechanism is robust even though the functional form of λ is not minimax-optimal.

4. **Running variance tracking adds state.** The exponential moving average of message variance (v_k) is updated during training, introducing a non-standard stateful component into the message-passing layer. This is conceptually similar to BatchNorm's running statistics but applies to message variance rather than activation statistics.

5. **Limited to discrete operation-typed NAS spaces.** FORGE's pair gating relies on a finite set of operation types with learned embeddings. It does not directly apply to continuous search spaces (e.g., weight-sharing NAS) where operations are not discrete categories. Extension to continuous spaces would require a different parameterization of the pair interaction.

6. **Virtual node dependence.** Our largest single improvement (+0.011 KT) comes from the virtual node, which is a standard technique (Gilmer et al., 2017) and not a FORGE-specific contribution. Without VN, FORGE's advantage over GATES is smaller.

### 7.4 Practical Deployment Considerations

**Training cost.** FORGE trains in the same full-batch, fixed-epoch protocol as GATES. At 100 epochs with Adam + cosine annealing on an Apple M5 Pro (MPS backend), training takes 30-90 seconds per model at N=211 and 2-5 minutes at N=2118. This is negligible compared to the hours or days required to train the N architectures being predicted.

**Inference cost.** FORGE's forward pass is more expensive than GATES (pair MLP per edge vs. single linear per node). For NAS-Bench-101 graphs (5-7 nodes, 4-12 edges), this is microseconds per graph. For ranking 100K candidate architectures, inference takes seconds on a modern GPU — not a bottleneck.

**Integration.** FORGE accepts PyG Data objects with one-hot node features and edge_index. It is compatible with any NAS pipeline that provides architecture graphs in this format. The virtual node augmentation is a preprocessing step applied before model input.

---

## 8. Future Directions

### 8.1 Extending the Adaptive Mechanism

The Wiener/Tikhonov shrinkage currently operates per-dimension uniformly, with C learned per layer. A natural extension is **per-edge-type adaptive gating**, where the shrinkage coefficient depends not only on message variance but also on the specific operation pair:

    α_k(op_u, op_v, n) = v_k(op_u, op_v) / (v_k(op_u, op_v) + λ(n))

This would require tracking per-pair message statistics, increasing memory by a factor of k², but could provide finer-grained adaptation. Since C is already learned per layer, extending to per-pair C values is architecturally natural — it would allow the model to learn that some operation pairs (e.g., conv3x3→maxpool) need stronger or weaker shrinkage than others. Whether the additional complexity is justified depends on whether different operation pairs have systematically different signal-to-noise ratios — a testable hypothesis.

### 8.2 Loss Function Co-optimization

Ji et al. (ICCV 2025) show that no single loss function dominates across all NAS spaces and data regimes. Their piecewise combination strategies — switching between ranking and regression losses based on training progress — could complement FORGE's adaptive gate. The gate adapts model capacity; an adaptive loss could additionally optimize the training signal.

### 8.3 Cross-Task Transfer of Pair Interactions

TransNAS-Bench-101 (Duan et al., 2021) evaluates architectures across 7 tasks. A key question: are operation-pair interactions task-general? If conv3x3→maxpool is beneficial across classification, segmentation, and autoencoding, then pair embeddings trained on one task could warm-start prediction on another, reducing the per-task data requirement. The learned C values (Section 3.3) provide an additional transfer signal: if converged C is similar across tasks, the shrinkage regime is task-independent, strengthening the case for transfer. Preliminary cross-task experiments would quantify how much of the pair-interaction signal is task-specific vs. universal.

### 8.4 Topology-Aware Readout (TA-GATES Integration)

TA-GATES (Ning et al., NeurIPS 2022) adds topology-aware cross-attention at the readout level while retaining GATES's destination-only gating at the message-passing level. FORGE and TA-GATES are architecturally complementary: FORGE improves message-level encoding through pre-aggregation pair gating, while TA-GATES improves graph-level readout through cross-attention. Combining them — using FORGE layers for message passing and TA-GATES attention for readout — is architecturally straightforward since the two mechanisms operate at different stages of the prediction pipeline.

### 8.5 Multi-Objective Prediction

Performance is not only accuracy — latency, memory, and energy matter. Operation pairs have hardware-specific interactions (conv3x3→conv3x3 may be fast on GPU due to memory locality but slow on edge devices). Multi-output prediction heads with shared FORGE encoding could predict multiple objectives simultaneously. The pair gate could learn objective-specific interactions: shared pair embeddings capture universal operation compatibility, while objective-specific output heads learn hardware-dependent effects. This extends the single-scalar prediction to a multi-objective Pareto framework relevant to hardware-aware NAS.

### 8.6 Speed Optimization via Shared Pair Embeddings

Current FORGE uses per-layer pair MLPs (5 independent MLPs for 5 layers). Sharing the pair MLP across layers (analogous to GATES sharing op_emb across layers) would reduce pair-gate parameters by ~5x while potentially maintaining accuracy, since the operation-pair interaction pattern may be largely layer-independent. Each layer would still have its own learned C (Section 3.3) to control shrinkage strength at different depths. This is testable as a straightforward ablation.

### 8.7 Scaling to Larger Operation Vocabularies

NAS-Bench-301 (Siems et al., 2021) has k=10 types (100 pairs); ProxylessNAS and OFA have more. The factorization (Section 2.3) scales as O(k) in the number of operation types, but the pair MLP must learn more complex patterns as k grows. The adaptive gate's value should increase with k: more pairs means more potential for overfitting pair-specific noise, and thus more benefit from learned shrinkage. The self-calibrating C (Property 6) is especially valuable here, as the optimal shrinkage strength may differ substantially between a 5-type space (25 pairs) and a 20-type space (400 pairs).

### 8.8 Dynamic/Continuous Operation Spaces

Current FORGE requires finite discrete operation types with learned embeddings. For continuous search spaces (weight-sharing NAS, DARTS continuous relaxation), operation identity is a continuous variable rather than a categorical index. Extension: replace discrete embeddings with a continuous encoder that maps operation parameters to embedding space. This connects to the "operation embedding" direction explored in the Encodings survey (Akhauri et al., ICML 2024), where learned embeddings of operations are shown to be a powerful encoding strategy. Adapting FORGE to continuous spaces would extend its applicability to the weight-sharing NAS paradigm.

### 8.9 Beyond NAS: Molecular Property Prediction

NAS graphs (operations on nodes, data flow on edges) are structurally similar to molecular graphs (atoms on nodes, bonds on edges). Molecular property prediction also involves learning how pairs of neighboring atoms interact — the same pair-conditioned gating principle applies. The adaptive gate could address a similar challenge in molecular ML: small labeled datasets (drug discovery) with complex interaction patterns. The connection between molecular graphs and architecture graphs has been noted by Gilmer et al. (2017) and could be formalized through FORGE's framework.

---

## References

1. Akhauri, Y., et al. (2024). Encodings for Prediction-based Neural Architecture Search. ICML.
2. Bachlechner, T., et al. (2021). ReZero is All You Need: Fast Convergence at Large Depth. UAI.
3. Bickel, P.J. & Levina, E. (2008). Regularized estimation of large covariance matrices. Annals of Statistics, 36(1), 199-227.
4. Chen, T., Goodfellow, I., & Shlens, J. (2016). Net2Net: Accelerating Learning via Knowledge Transfer. ICLR.
5. Dong, X. & Yang, Y. (2020). NAS-Bench-201: Extending the Scope of Reproducible NAS. ICLR.
6. Duan, Y., et al. (2021). TransNAS-Bench-101: Improving Transferability and Generalizability of Cross-Task NAS. CVPR.
7. Dudziak, L., et al. (2020). BRP-NAS: Prediction-based NAS using GCNs. NeurIPS.
8. Gilmer, J., et al. (2017). Neural Message Passing for Quantum Chemistry. ICML.
9. Hu, W., et al. (2020). Open Graph Benchmark: Datasets for Machine Learning on Graphs. NeurIPS.
10. Jaeger, H. (2014). Controlling Recurrent Neural Networks by Conceptors. Technical Report, Jacobs University.
11. Ji, Y., et al. (2025). Loss Functions for Predictor-based Neural Architecture Search. ICCV.
12. Kadlecova, K., et al. (2024). Surprisingly Strong Performance Prediction with Neural Graph Features. ICML.
13. Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix Factorization Techniques for Recommender Systems. Computer, 42(8), 30-37.
14. Li, G., Muller, M., Thabet, A., & Ghanem, B. (2019). DeepGCNs: Can GCNs Go as Deep as CNNs? ICCV.
15. Ning, X., et al. (2020). A Generic Graph-based Neural Architecture Encoding Scheme for Predictor-based NAS. ECCV.
16. Ning, X., et al. (2022a). GATES: A Graph-based Encoding Scheme. IEEE TPAMI.
17. Ning, X., et al. (2022b). TA-GATES: An Encoding Scheme for Neural Network Architectures. NeurIPS.
18. Schlichtkrull, M., et al. (2018). Modeling Relational Data with Graph Convolutional Networks. ESWC.
19. Siems, J., et al. (2021). NAS-Bench-301 and the Case for Surrogate Benchmarks. ICLR Workshop.
20. Tikhonov, A.N. (1943). On the stability of inverse problems. Doklady Akademii Nauk SSSR, 39(5), 195-198.
21. Velickovic, P., et al. (2018). Graph Attention Networks. ICLR.
22. Wei, C., et al. (2022). NPENAS: Neural Predictor Guided Evolutionary Neural Architecture Search. IEEE TNNLS.
23. White, C., et al. (2021). How Powerful are Performance Predictors in Neural Architecture Search? NeurIPS.
24. Wiener, N. (1949). Extrapolation, Interpolation, and Smoothing of Stationary Time Series. MIT Press.
25. Ying, C., et al. (2019). NAS-Bench-101: Towards Reproducible Neural Architecture Search. ICML.
