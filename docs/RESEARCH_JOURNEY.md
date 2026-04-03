# Research Journey: The Complete Story of FORGE

**Jose Santiago Echevarria**
April 2026

This document records the complete research journey behind the FORGE framework — every major decision, every failed experiment, every breakthrough, and the reasoning that connected them. It is written as a first-person narrative because research is a human process, not just a results table.

---

## Phase 1: Rebuilding the Foundation

### Starting point
I started this project in September 2025, building a GNN-based NAS prediction framework from scratch. The initial codebase included baseline models (GIN, GAT, GCN), a data pipeline for NAS-Bench-101, and basic training infrastructure. Due to computational constraints, the project was paused and later resumed in early 2026 with access to better hardware. Upon resuming, the codebase required significant stabilization — multiple components had accumulated issues from the initial rapid development phase: BatchNorm failures with batch_size=1, dimension mismatches in VIB regularization, NaN values from unclamped eigenvalues, and TensorFlow 1.x compatibility issues with the NAS-Bench-101 reader.

### The first week: stabilization
Before any research could begin, I spent the first week fixing critical bugs:
- **BatchNorm1d with batch_size=1** in the MLPHead after graph pooling. After mean pooling, the batch dimension equals the number of graphs, which can be 1. Replaced with LayerNorm.
- **VIB dimension mismatch**: The Variational Information Bottleneck assumed hidden_dim input, but JK-concatenation produced hidden_dim * num_layers. Fixed by adding a dedicated VIB MLP.
- **Spectral regularization NaN**: Unclamped eigenvalues could be negative. Added `torch.clamp(min=1e-8)`.
- **TF2 compatibility**: The NAS-Bench-101 reader used TF1 APIs that broke on TF2. Created a centralized compatibility module.
- **pin_memory=True on MPS**: Apple Silicon's MPS backend doesn't support memory pinning. Made it conditional on CUDA availability.

These fixes consumed significant time but were necessary. A broken codebase cannot produce trustworthy results.

### The core question emerges
With the codebase stable, I ran baseline experiments. GIN achieved KT ~0.67 on NAS-Bench-101 with 2000 training samples. GAT achieved ~0.66. GCN achieved ~0.63. The question was: can we do better by making the GNN aware of what operations the nodes represent?

---

## Phase 2: The FOI Innovation — Pair-Conditioned Gating

### The insight
Standard GNNs treat all edges identically. A message from a conv3x3 to a maxpool is processed the same as a message from a conv1x1 to a maxpool. But in real neural architectures, the interaction between operations matters. I performed a variance decomposition analysis on NAS-Bench-101, grouping 1,912 topology groups (architectures with the same wiring but different operations) with 10+ members each. The result: **operations account for approximately 63% of performance variance within the same topology**. This meant the operation choice signal was dominant, and a model that explicitly captures operation interactions should outperform operation-agnostic GNNs.

### Designing the FOI layer
The Factorized Operation Interaction layer gates each message by a learned function of both the source and destination operation types:

```
gate = sigmoid(MLP(emb[op_src] || emb[op_dst]))
msg = gate * (W * h_src)
```

The key design choice was **factorization**: instead of learning 25 independent gate vectors (one per operation pair), I shared 5 operation embeddings (one per type) and computed pair gates from concatenated embeddings through an MLP. This is analogous to matrix factorization in recommendation systems — representing user-item interactions through low-dimensional embeddings.

I also made the encoding **bidirectional**: separate forward (data flow) and reverse (gradient flow) message passing stacks with independent weights. The intuition was that both the forward computation and backward gradient propagation affect neural architecture performance.

### The "less is more" discovery
I tested two feature sets: 5-dim op-only (one-hot operation type) and 11-dim full features (op-only + degree + position + path counts). Counterintuitively, op-only won by +0.023 KT. The extra structural features (degree, position) encode information that the GNN already computes from topology through message passing. Providing them as input created a shortcut that prevented the model from learning the deeper structural relationships.

This finding has practical value for the NAS prediction community: simpler features can be better because they force the GNN to do what it's designed to do.

### Results
The FOI-Predictor (which I initially called SSAAPredictor) achieved KT 0.697 at N=2118 on NAS-Bench-101 with 50 seeds, consistently beating GIN (+0.026), GAT (+0.037), and GCN (+0.063). FOI pair gating was validated as a genuine improvement.

---

## Phase 3: The GATES Gap — Months of Investigation

### The apparent problem
GATES (Ning et al., ECCV 2020; TPAMI 2022) reported KT 0.763 with just 191 training samples and 0.843 at ~1906 samples. Our best FOI achieved 0.599 at N=211 and 0.697 at N=2118. The gap of ~0.14 KT seemed enormous.

This gap drove months of investigation. I systematically tested every approach I could think of:

| Approach | Result | What I learned |
|----------|--------|----------------|
| GATES output-node readout | -0.023 KT | Incompatible with bidirectional encoding — in our bidir setup, no single node has all info |
| GATES zero initialization | Hurt | Breaks our BatchNorm/LayerNorm statistics when most features are zero |
| GATES highway residual | -0.02 KT | Competes with our existing residual paths, confusing the model |
| Semi-supervised pretraining on 381K unlabeled graphs | No help on strong model | The model was already learning from topology through message passing |
| GCN normalization | Worse | Degree normalization is redundant with our operation-aware gating |
| Cross-attention between nodes | Worse | Too many parameters for small graphs, not enough data |
| Pairwise comparison training | Worse | Noisy gradients from pair sampling |
| Semantic operation features | Marginal | The learned embeddings already captured operation semantics |

Every GATES component hurt when grafted onto our framework. I eventually understood why: GATES' three components (zero initialization + highway residual + output readout) form a mutually supporting system. Zero-init forces information to flow through the highway; the highway carries raw operation identity to the head; output readout captures the accumulated signal at the sink. Remove any one piece and the others don't work. Our framework has a fundamentally different information flow pattern (bidirectional with rich initial features), making individual GATES components incompatible.

### The multi-agent investigation
In a last attempt to close the gap, I launched five parallel research investigations:
1. **Geometric spaces**: Could alternative feature representations help?
2. **GATES forensic analysis**: What computationally distinguishes GATES from our approach?
3. **Cross-disciplinary ideas**: What can we borrow from outside ML?
4. **Overlooked obvious things**: What simple change might we be missing?
5. **NAS-Bench-201 analysis**: Does the gap exist on a different benchmark?

All five independently converged on the same two recommendations: semantic operation features and residual bypass. Both had already been tested. Both didn't help. This was perhaps the most illuminating moment — five independent investigations confirming that the gap was fundamental to the design philosophy, not a missing component.

---

## Phase 4: The Adaptive Gate — A Cross-Disciplinary Breakthrough

### The realization
The problem wasn't gate expressiveness — our pair gate was provably more expressive than GATES' scalar gate. The problem was that FOI has **fixed complexity regardless of data availability**. At N=200, pair interactions are statistical noise that the model overfits to. At N=4000, they're genuine signal. I needed a gate that adapts.

### Cross-disciplinary research
I investigated 40+ concepts across four domains, searching for mechanisms that automatically adjust complexity based on data quality:

**Electronics:**
- Automatic Gain Control (AGC): circuits that adjust amplification based on signal strength
- Impedance matching: matching complexity to the signal regime
- Phase-locked loops: systems that lock onto the right operating point

**Neuroscience:**
- Homeostatic plasticity: neurons scaling their sensitivity based on activity
- Gain modulation: multiplicative scaling controlled by context
- Predictive coding: precision-weighted prediction errors

**Signal processing:**
- Wiener filtering: optimal denoising as sigma/(sigma + noise)
- Compressive sensing: sparse recovery from limited measurements
- Water-filling: allocating capacity to channels above a noise threshold

**ML:**
- Concrete dropout: learnable dropout rates via variational inference
- Bayesian ARD: automatic relevance determination
- Information bottleneck: compressing representations to match data

### The convergence
All four domains pointed to the same mathematical formula:

```
g_k = sigma_k^2 / (sigma_k^2 + lambda(n))
```

where sigma_k is the signal power per dimension and lambda(n) = C * log(d) / n is the noise floor set by the training set size.

This formula IS the Wiener filter (1949). It IS Tikhonov/ridge regression shrinkage (1943). It IS the diagonal case of Jaeger's reservoir conceptors (2014). These are different names for the same well-known mathematical object — not four independent discoveries converging, but one classical result with multiple interpretations. I want to be honest about this: the formula is textbook. What is novel is **applying it as a closed-form gate mechanism in GNN message passing, with a single learned C per layer** — a connection that had not been made before.

### Implementation
I decomposed the gate as: g = g_base + alpha(n) * g_residual

- **g_base**: scalar gate conditioned on destination operation (like GATES). Always active.
- **g_residual**: pair-specific deviation. Initialized to OUTPUT ZERO via Net2Net/ReZero zero-initialization.
- **alpha(n)**: the conceptor-Wiener coefficient, computed from running message variance and training set size.

At initialization, g_residual = 0, so the model starts as a scalar gate (like GATES). Pair interactions only activate when training data provides sufficient gradient signal. This is a formal safety guarantee: the model can never do worse than its simpler starting point.

### Testing 6 gate modes
I implemented 6 variants: scalar, interpolated (learned alpha), concrete dropout, conceptor (closed-form), neuromodulated (conceptor + divisive normalization + AGC), and original FOI. At 10 seeds and 4 training sizes, the base+residual decomposition consistently improved over vanilla FOI by +0.002-0.003 KT. The conceptor adaptation contributed +0.001-0.002 on top. Modest but real.

### Making C learnable
Initially C was fixed at 10 across all layers and benchmarks. The C sensitivity experiment showed the mechanism was robust — performance didn't collapse at nearby C values — but also that the optimal C varied somewhat across training sizes. This suggested letting the model decide. I reparameterized C in log-space (`log_C = nn.Parameter(tensor(log(10.0)))`, so `C = exp(log_C)` is always positive) and made it a per-layer learnable parameter, optimized jointly with everything else. This eliminated the last manual calibration step: each layer and each benchmark now self-calibrates its own C. The sensitivity experiment remains valuable — it validates that the learned C converges to values in the reasonable range the experiment explored.

### A bug that taught me something
During the neuromod gate development, I found it underperforming at small N. The diagnosis: the divisive normalization was using sum(g^2) across all 96 hidden dimensions, producing a denominator of ~6.2 that crushed all gate values to ~0.08. The Carandini & Heeger (2012) normalization model uses *mean*, not *sum*. Fixing to mean(g^2) resolved the issue. This taught me to always verify theoretical implementations against the actual source material, not just the equation.

Another bug: the conceptor was initially tracking pair residual variance. Since Net2Net init starts the residual at zero, the variance was near-zero, making the conceptor permanently closed (chicken-and-egg problem). The fix was to track message variance instead, which is always informative. The conceptor then uses this to decide whether each hidden dimension carries enough signal for pair conditioning.

---

## Phase 5: Virtual Node — The Biggest Single Improvement

### The test
I tested a standard virtual node (Gilmer et al. 2017, Hu et al. 2020) — a single node connected bidirectionally to all real nodes, acting as a global information relay. This is a standard technique in modern GNN practice but I had never tested it in our framework.

### The result
+0.011 KT at N=423 (5 seeds, every seed better). This was 3x larger than anything else I'd tried. The VN works because NAS-Bench-101 DAGs are small (5-7 nodes) but directed. In a DAG, the input node never receives information from downstream nodes during forward message passing. The VN breaks this barrier — after a single message passing layer, every node has a summary of the entire graph through the virtual node.

### Why I didn't test it sooner
Honestly: I was focused on the sophisticated (adaptive gates, neuroscience-inspired mechanisms) and overlooked the obvious. The VN is a one-line code change. The lesson: always test the simple things before the clever things.

I also tested post-aggregation gating (+0.003 alone) and sink-node readout (-0.023). Post-agg gating was redundant with VN (adding it on top gave +0.000). Sink-node readout hurt because in our bidirectional architecture, no single node contains all information.

---

## Phase 6: The GATES Ground Truth — The Most Important Discovery

### The initial shock
I reimplemented GATES in our framework and got KT 0.663 at N=2118 — far below the paper's 0.843. I thought this proved a massive "evaluation gap" and that our framework was actually competitive with GATES.

### The critical error
Verification against the official `aw_nas` repository revealed that my GATES reimplementation had **three critical errors**:
1. I used pre-aggregation pair gating (our FOI approach), not GATES' post-aggregation destination-only gating
2. I used a 2-layer MLP gate, not GATES' single linear layer
3. I used cross-layer residuals, not GATES' intra-layer residuals

My "GATES reimplementation" was actually a unidirectional version of our own architecture with the GATES name. The 0.663 number was meaningless as a GATES comparison.

### The correction
After correcting to match the official source exactly (post-agg, single linear gate, shared embeddings across layers, intra-layer residual, official hyperparameters: 4 layers, hidden=128, op_embed=48), GATES achieved **KT 0.694 at N=2118** on our splits. This is competitive with our FOI-Predictor (0.697) and below our FORGE+VN (0.702).

The "gap" to GATES' paper numbers (0.843) was never about architecture quality. It came from different data splits, evaluation protocols, and training procedures. On identical protocols, our framework beats GATES — but by ~0.008 KT, not ~0.14.

### What this taught me
**Fair comparison is the foundation of honest research.** Paper numbers from different labs cannot be directly compared. The only trustworthy comparison is reimplementation on identical protocols. This discovery changed the entire framing of our contribution — from "closing the GATES gap" to "demonstrating consistent improvements with theoretical grounding on fair comparison."

---

## Phase 7: Scientific Integrity — The Hard Choices

### Dropping the sheaf theory name
The original project used the name "SSAA: Spectral Sheaf Architecture Analysis," implying a connection to cellular sheaf theory (Leray 1946, Bodnar et al. 2022). Upon rigorous self-review, I determined that our FOI gate does NOT implement any sheaf-theoretic construction — no restriction maps, no stalk spaces, no sheaf Laplacian, no cocycle condition. The gate is a learned scalar modulation, not a sheaf morphism. Using "sheaf" in the name was unjustified.

I renamed the framework to FORGE (Factorized Operation-aware Regime-adaptive Graph Encoding) — a name that describes what the code actually does, not what it's inspired by.

### Dropping the LASSO claim
I initially described our adaptive gate formula as equivalent to "LASSO shrinkage." A verification review revealed this was wrong: our formula sigma^2/(sigma^2 + lambda) is ridge/Tikhonov shrinkage (L2, multiplicative), NOT LASSO (L1, soft-thresholding). These are different operations. The error came from confusing the scaling rate log(d)/n (which appears in both LASSO and covariance estimation theory) with the shrinkage operator itself.

### Dropping the "four derivations converge" framing
I initially presented the Wiener filter, reservoir conceptors, water-filling, and LASSO as "four independent derivations converging on the same formula." A verification review revealed that Wiener, Tikhonov, and conceptors are the same formula with different names — this convergence is textbook (Hastie, Tibshirani & Friedman, "Elements of Statistical Learning"). Water-filling is approximate (hard threshold vs our soft shrinkage). Presenting this as a discovery would damage credibility.

The honest framing: "We apply the classical Wiener/Tikhonov shrinkage formula as a closed-form GNN gate with a single learned constant C per layer. The formula is well-established; the application is novel."

### Adding missing citations
ReZero (Bachlechner et al., 2021) — our zero-initialized residual scaling is essentially ReZero applied to gate decomposition. I initially missed this citation. Added.

TA-GATES (Ning et al., NeurIPS 2022) — the GATES team's own follow-up adding topology-aware attention. Important related work I initially overlooked. Added.

---

## Phase 8: The Final Framework

### What stays and why
Every component in FORGE has independent theoretical or empirical justification:

| Component | Contribution | Justification | Verified By |
|-----------|-------------|---------------|-------------|
| FOI pair gating | Pre-agg pair-conditioned | Novel for NAS (no prior art found) | NB101 main comparison |
| Bidirectional encoding | Forward + reverse | Data + gradient flow | Ablation (no_bidir) |
| Virtual node | +0.011 KT at N=423 | Standard technique, empirically effective | VN vs no-VN comparison |
| Adaptive gate (conceptor) | +0.001-0.002 KT | Novel application of classical formula | Gate modes comparison |
| Net2Net zero-init | Safety guarantee | Chen 2016, Bachlechner 2021 | Ablation (no_net2net) |
| Op-only features | +0.023 over rich features | Forces GNN to learn structure | Ablation (full_features) |

### What was tested and rejected

| Component | Result | Why rejected |
|-----------|--------|-------------|
| Sink-node readout | -0.023 KT | Incompatible with bidirectional |
| Post-agg gating | +0.003 alone, +0.000 with VN | Redundant |
| Divisive normalization | Marginal | Adds complexity for minimal gain |
| AGC temperature | Needs tuning | Not robust enough |
| GATES component grafts | All hurt | Incompatible design philosophy |
| Semantic operation features | Marginal | Learned embeddings already capture this |
| Semi-supervised pretraining | No help | Model already strong |

---

## Lessons Learned

1. **Fair comparison is everything.** Our "gap to GATES" evaporated when we reimplemented correctly. Paper numbers from different labs are never directly comparable.

2. **Simple changes beat clever ones.** Virtual node (+0.011) contributed more than months of adaptive gate research (+0.002). Always test the obvious before the novel.

3. **Theory provides direction, not magnitude.** The Wiener/Tikhonov theory is elegant and the application is novel, but its empirical contribution is modest. Its value is in the guarantee (provable interpolation between scalar and pair gating) and the interpretability (you can read off the effective complexity from the conceptor values), not in the KT delta.

4. **Components must form systems.** GATES' components work together and fail when separated. Our components were designed independently and compose cleanly. This is a different engineering philosophy that enables the ablation study.

5. **Honest reporting matters more than big numbers.** We report all failures, all deltas, all rejected components, and all corrections transparently. A +0.008 advantage over GATES on fair comparison is modest. But it's real, it's verified, and every design choice is justified. This makes the contribution credible in a way that inflated numbers never could.

6. **Scientific integrity requires active effort.** The sheaf theory name, the LASSO claim, the "four derivations" framing — all were overclaims that I caught through deliberate self-review. A researcher must actively seek to disprove their own claims, not just validate them.

7. **Cross-disciplinary thinking opens doors.** The adaptive gate idea came from electronics (AGC), neuroscience (precision weighting), and signal processing (Wiener filtering). No single field would have led there. The formula was classical; the application was not. This is how novel contributions often work — not inventing new math, but connecting existing math to a new domain.
