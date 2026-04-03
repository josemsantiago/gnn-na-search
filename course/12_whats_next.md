# Module 12: What's Next

## Open Problems

### 1. Validated Across Four Benchmarks

FORGE has been validated across four benchmarks: NAS-Bench-101 (423K architectures, variable topology), NAS-Bench-201 (15,625 architectures, fixed topology, 3 datasets), NAS-Bench-301 (DARTS space, 8 operation types, surrogate labels), and TransNAS-Bench-101 (7 tasks, cross-task transfer). This establishes generality across search spaces with different topologies, operation vocabularies, and evaluation settings.

### 2. Even Larger Search Spaces

The current benchmarks have 5-8 operation types and cells with up to 7 nodes. Real-world architecture search involves much larger structures — transformer blocks with dozens of choices, or full network-level topology with hundreds of options. How does FORGE scale beyond the benchmarks we've tested?

The virtual node becomes more important in larger graphs (more nodes = more information flow bottlenecks). The adaptive gate becomes more important with more operation types (more pairs to model). Both our innovations should scale well, but this needs validation on search spaces larger than NB-301.

### 3. Deeper Transfer Across Tasks

TransNAS provides initial evidence on cross-task transfer (same architectures, 7 different tasks). The open question is whether operation interactions transfer across fundamentally different domains — if conv3x3->maxpool is "good" for image classification, does that hold for speech, time series, or scientific computing? This requires benchmarks beyond TransNAS.

### 4. Hardware-Aware Prediction

Performance isn't just accuracy — latency, memory, and energy matter too. A conv3x3->conv3x3 pair might be great for accuracy but terrible for latency on edge devices. Multi-objective prediction (accuracy AND latency AND memory) is a natural extension.

### 5. LLM Architecture Search

The transformer architecture space is enormous: attention types (MHA, GQA, MQA, sliding window), FFN types (standard, SwiGLU, MoE), normalization (pre/post, RMSNorm/LayerNorm), depth, width. These are discrete operation choices on a sequential DAG — exactly what FORGE processes.

The challenge: training a single LLM costs $100K+. If a predictor could rank 1,000 transformer variants from 100 trained examples, the ROI would be massive.

## What You Could Explore

If you're interested in contributing to this research, here are concrete next steps:

### For experimentalists:
- Run all four benchmark experiments (NB-101, NB-201, NB-301, TransNAS)
- Analyze how the learned C values (initialized at 10, optimized per layer via gradient descent) vary across benchmarks and training sizes
- Implement and test the neuromodulated gate mode with proper tuning
- Compare against other recent NAS prediction methods

### For theorists:
- Can we prove that the conceptor gate achieves the minimax-optimal complexity rate for pair-interaction estimation?
- What is the exact sample complexity for pair gating vs. scalar gating? Can we derive the crossover point?
- Can additional signal processing theory (e.g., spectral graph wavelets) provide structural constraints on the gate?

### For engineers:
- Build a real architecture search loop using FORGE as the surrogate
- Benchmark wall-clock speedup vs. training-based NAS methods
- Optimize the implementation for large-scale search spaces (batched inference on GPU)

## Key Concepts to Explore Further

If specific topics interest you, here are recommended readings:

| Topic | Start Here |
|-------|-----------|
| Graph neural networks | Xu et al., "How Powerful are Graph Neural Networks?" (ICLR 2019) |
| NAS survey | Elsken et al., "Neural Architecture Search: A Survey" (JMLR 2019) |
| Wiener filtering | Haykin, "Adaptive Filter Theory" (textbook, any edition) |
| Information theory | Cover & Thomas, "Elements of Information Theory" (textbook) |
| Reservoir computing | Lukoševičius & Jaeger, "Reservoir computing approaches to RNN training" (2009) |
| Predictive coding | Clark, "Whatever next? Predictive brains, situated agents" (2013) |
| DARTS | Liu et al., "DARTS: Differentiable Architecture Search" (ICLR 2019) |
| NAS-Bench-101 | Ying et al., "NAS-Bench-101" (ICML 2019) |

## Closing Thoughts

Neural Architecture Search is fundamentally about this question: **can we learn which architectures will work before training them?**

FORGE says yes — and it does so by recognizing that the amount of knowledge you can extract depends on how much data you have. With few labeled architectures, stick to the basics (which operations are present). With many, dig into the details (how operations interact).

This principle — matching model complexity to data quality — is not specific to NAS. It's a universal principle captured by classical Wiener/Tikhonov shrinkage from signal processing and statistics. Our contribution is applying this well-established mathematical principle to GNN gating for the first time, creating a practical framework that adapts automatically to the data regime.

The code is open, the experiments are reproducible, and every design choice is documented. We hope this framework serves as a foundation for future work in neural architecture prediction and beyond.

---

**Congratulations!** You've completed the course. You now understand:
- What NAS is and why performance prediction matters
- How graph neural networks process architecture DAGs
- How operation-aware gating captures the ~63% signal
- Why adaptive complexity is necessary and how closed-form shrinkage with learned C provides the solution
- What FORGE does across four benchmarks (NB-101, NB-201, NB-301, TransNAS), why each piece exists, and how to interpret the results

*Author: Jose Santiago Echevarria*
