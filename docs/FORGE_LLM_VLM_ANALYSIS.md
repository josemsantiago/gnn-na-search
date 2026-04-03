# FORGE for LLM and VLM Architecture Search: A Comprehensive Analysis

**Jose Santiago Echevarria, March 2026**

---

## Abstract

This document provides an exhaustive analysis of how the FORGE (Factorized Operation-aware Regime-adaptive Graph Encoding) framework's innovations could transfer to Large Language Model (LLM) and Vision-Language Model (VLM) architecture search and optimization. We examine each of FORGE's five core innovations---Factorized Operation Interaction, adaptive gate complexity via Wiener/Tikhonov shrinkage, virtual nodes, bidirectional encoding, and Net2Net zero-initialization---and assess their applicability to the qualitatively different architecture search spaces of modern foundation models. We propose concrete research directions, survey related work spanning 1943--2026, and provide an honest assessment of feasibility versus speculation.

---

## Table of Contents

1. [Part 1: The LLM Architecture Search Problem](#part-1-the-llm-architecture-search-problem)
2. [Part 2: The VLM Architecture Search Problem](#part-2-the-vlm-architecture-search-problem)
3. [Part 3: How FORGE Could Help](#part-3-how-forge-could-help)
4. [Part 4: Specific Research Directions](#part-4-specific-research-directions)
5. [Part 5: Related Work](#part-5-related-work)
6. [Part 6: The Broader Vision](#part-6-the-broader-vision)
7. [References](#references)

---

## Part 1: The LLM Architecture Search Problem

### 1.1 The Architectural Decision Space

Modern LLM architecture design involves a combinatorial space of decisions at multiple granularities. Below we catalog the primary axes.

#### 1.1.1 Attention Mechanisms

| Mechanism | Description | Models Using It | Key Trade-off |
|-----------|-------------|-----------------|---------------|
| **Multi-Head Attention (MHA)** | Independent Q, K, V projections per head (Vaswani et al., 2017) | GPT-2, GPT-3, BERT, OPT | Full expressiveness; O(n_heads) KV-cache memory |
| **Multi-Query Attention (MQA)** | Shared K, V across all heads (Shazeer, 2019) | PaLM, Falcon, StarCoder | 1/n_heads KV-cache; slight quality loss |
| **Grouped-Query Attention (GQA)** | K, V shared within groups of heads (Ainslie et al., 2023) | Llama 2 70B, Llama 3, Mistral | Interpolates MHA/MQA; tunable memory/quality |
| **Sliding Window Attention** | Local attention within a fixed window (Beltagy et al., 2020) | Mistral, Longformer | O(n*w) vs O(n^2); requires global tokens for long-range |
| **Multi-Head Latent Attention (MLA)** | Low-rank KV compression with learned latent vectors (DeepSeek-AI, 2024) | DeepSeek-V2, DeepSeek-V3 | Extreme KV-cache compression; more complex decoding |
| **Differential Attention** | Subtracts two attention maps to reduce noise (Ye et al., 2024) | DIFF Transformer | Improved signal-to-noise; doubled head parameters |
| **Linear Attention** | Kernel-based approximations removing softmax (Katharopoulos et al., 2020) | Various research models | O(n) complexity; reduced expressiveness |
| **Mixture of Attention Heads** | Different attention patterns per head, routed dynamically | Research prototypes | Per-query adaptive attention; routing overhead |

#### 1.1.2 Feed-Forward Networks

| FFN Type | Formulation | Models | Notes |
|----------|-------------|--------|-------|
| **Standard FFN** | ReLU(xW1 + b1)W2 + b2 | GPT-2, BERT | 2 linear layers, ReLU activation |
| **SwiGLU** | (Swish(xW1) * xV)W2 | Llama, PaLM, Mistral | Gated linear unit with Swish; ~13% more params at same d_ff (Shazeer, 2020) |
| **GeGLU** | (GELU(xW1) * xV)W2 | Some variants | GELU-gated variant |
| **Mixture of Experts (MoE)** | Router selects top-k of N experts | Mixtral, Switch Transformer, DeepSeek | Massive capacity with sparse compute; load balancing challenge |
| **Shared Expert + Routed** | Some experts always active, others routed | DeepSeek-V2/V3, Qwen-MoE | Hybrid fixed/dynamic capacity |

#### 1.1.3 Normalization

| Norm | Description | Models |
|------|-------------|--------|
| **Post-LayerNorm** | Norm after residual addition (Vaswani et al., 2017) | Original Transformer, BERT |
| **Pre-LayerNorm** | Norm before attention/FFN (Xiong et al., 2020) | GPT-2/3, most modern LLMs |
| **RMSNorm** | LayerNorm without mean subtraction (Zhang & Sennrich, 2019) | Llama, Mistral, Gemma |
| **DeepNorm** | Scaled residual + post-norm for deep models (Wang et al., 2022) | GLM-130B |
| **QK-Norm** | Normalize Q and K before attention (Henry et al., 2020; Dehghani et al., 2023) | ViT-22B, Gemma 2 |

#### 1.1.4 Positional Encoding

| Type | Description | Models |
|------|-------------|--------|
| **Absolute sinusoidal** | Fixed sine/cosine (Vaswani et al., 2017) | Original Transformer |
| **Learned absolute** | Trainable position embeddings | GPT-2, BERT |
| **RoPE** | Rotary position embeddings (Su et al., 2021) | Llama, Mistral, Qwen |
| **ALiBi** | Linear bias on attention scores (Press et al., 2022) | BLOOM, MPT |
| **YaRN / NTK-aware** | Extended RoPE for longer contexts (Peng et al., 2023) | Extended-context Llama variants |

#### 1.1.5 Macro-Architecture Parameters

- **Depth (L):** Number of transformer blocks (typically 32--128 for 7B--405B models)
- **Width (d_model):** Hidden dimension (typically 4096--16384)
- **Head count (n_heads):** Number of attention heads (32--128)
- **Head dimension (d_head):** Often 64 or 128; recently 128 is dominant
- **FFN intermediate dimension (d_ff):** Typically 4*d_model or (8/3)*d_model for SwiGLU
- **Vocabulary size:** 32K--256K tokens
- **Tied embeddings:** Whether input/output embeddings share weights

#### 1.1.6 Per-Layer Heterogeneity (Emerging Frontier)

Recent work has begun exploring non-uniform layer configurations:

- **Hybrid attention patterns:** Mixing sliding window and full attention across layers (Mistral uses alternating patterns; Jamba (Lieber et al., 2024) mixes Mamba SSM layers with attention layers)
- **Variable MoE density:** Some layers use MoE, others use dense FFN (DeepSeek-V2)
- **Layer pruning:** Removing entire layers post-training (Men et al., 2024)
- **Depth-varying width:** Different hidden dimensions per layer (research prototypes)

This per-layer heterogeneity is where FORGE's graph-based approach becomes most relevant, as we discuss in Part 3.

### 1.2 How Architecture Choices Are Currently Made

The current LLM architecture design process is a combination of:

**1. Manual expert design with incremental innovation.** Most LLM architectures are designed by experienced researchers making educated guesses informed by prior work. Llama (Touvron et al., 2023) adopted SwiGLU and RoPE based on PaLM's success. Mistral (Jiang et al., 2023) added sliding window attention based on Longformer. Each innovation is tested at small scale (1--7B parameters) and then scaled up if promising.

**2. Scaling laws as a proxy for NAS.** Kaplan et al. (2020) and Hoffmann et al. (2022, "Chinchilla") established empirical power-law relationships between compute budget, model size, and loss. These laws guide the allocation of a compute budget to depth vs. width vs. data quantity, but they do not address fine-grained architectural choices (attention type, FFN type, normalization). Clark et al. (2022) extended scaling laws to account for some architectural hyperparameters. The "Scaling Data-Constrained Language Models" work (Muennighoff et al., 2023) addressed data-limited regimes. Yang et al. (2022, muP) provided a principled framework for hyperparameter transfer across scales.

**3. Limited small-scale ablation.** When a team has a specific architectural question (e.g., "Should we use GQA or MQA for the 70B model?"), they typically run ablations at 1B or 7B scale and extrapolate. This is unreliable: the optimal architecture may differ across scales.

**4. Evolutionary heuristics at Google.** Google Brain/DeepMind has used evolutionary methods for architecture search at moderate scale. The "Primer" work (So et al., 2022) evolved a transformer variant that replaced some attention sublayers with depthwise convolutions, finding a 4x training efficiency improvement. However, this search was conducted at ~200M parameter scale and required significant compute.

### 1.3 The Cost of Wrong Choices

The economic argument for LLM architecture search is stark:

| Model Size | Approximate Training Cost | Duration | If Architecture is 10% Suboptimal |
|-----------|---------------------------|----------|----------------------------------|
| 7B | $100K--500K | 1--2 weeks | $10K--50K wasted |
| 13B | $300K--1M | 2--4 weeks | $30K--100K wasted |
| 70B | $2M--10M | 1--3 months | $200K--1M wasted |
| 405B | $50M--100M+ | 3--6 months | $5M--10M wasted |

These estimates are based on cloud GPU pricing circa 2024--2025. The 10% suboptimality figure is conservative: Hoffmann et al. (2022) showed that many models trained before Chinchilla were 2--5x suboptimally sized for their compute budget, implying wasted training costs in the tens of millions.

Beyond training cost, architecture choices affect:
- **Inference cost:** MQA vs. MHA changes KV-cache memory by 8--64x, directly affecting serving cost
- **Latency:** Sliding window attention changes the computational bottleneck
- **Maximum context length:** Positional encoding choice determines extrapolation capability
- **Hardware utilization:** Some operations map poorly to specific accelerators

### 1.4 Why NAS Has Not Been Applied to LLMs at Scale

**Compute barrier.** Classical NAS methods (Zoph & Le, 2017; Real et al., 2019) require training hundreds or thousands of candidate architectures. At LLM scale, training even one architecture costs $100K+. A NAS search over 1000 architectures at 7B scale would cost $100M---an absurd figure.

**Continuous vs. discrete spaces.** Many LLM architectural decisions are continuous (depth, width, head count) or hybrid (MoE with variable numbers of experts). Traditional NAS operates on discrete cell-based search spaces (e.g., NAS-Bench-101). The search space for LLMs does not decompose neatly into repeated cells.

**Scale-dependent optima.** The optimal architecture at 1B parameters may differ from the optimal at 70B. Standard NAS trains and evaluates at a single scale, but LLM practitioners need architectures that scale well. This requires either searching at the target scale (prohibitively expensive) or having a reliable way to predict cross-scale behavior.

**Lack of standardized benchmarks.** NAS-Bench-101 (Ying et al., 2019), NAS-Bench-201 (Dong & Yang, 2020), and NAS-Bench-301 (Zela et al., 2022) provide tabular benchmarks for cell-based search spaces. There is no equivalent for LLM architectures. Creating one would require training thousands of LLM variants---itself a massive undertaking.

**The transformer monopoly.** Unlike convolutional neural networks, where NAS discovered genuinely novel cell structures, the transformer architecture has proven remarkably robust. Most "innovations" are modifications to attention or FFN sublayers within the same overall structure. The search space is narrower, reducing the perceived need for automated search.

---

## Part 2: The VLM Architecture Search Problem

### 2.1 The Architectural Decision Space

Vision-Language Models compose multiple modules, each with its own design space, creating a combinatorial explosion that is arguably more complex than pure LLM design.

#### 2.1.1 Vision Encoder

| Encoder | Key Properties | Models Using It |
|---------|---------------|-----------------|
| **ViT-L/14 (CLIP)** | 304M params, 1024-dim, 256 tokens for 224px (Radford et al., 2021) | LLaVA, many VLMs |
| **ViT-G/14 (EVA-CLIP)** | 1B+ params, higher resolution support (Fang et al., 2023) | InternVL, some research VLMs |
| **SigLIP** | Sigmoid loss instead of softmax contrastive (Zhai et al., 2023) | PaLiGemma, LLaVA-NeXT |
| **DINOv2** | Self-supervised, no text alignment (Oquab et al., 2023) | Research VLMs (better spatial features) |
| **ConvNeXt** | CNN-based, different inductive biases (Liu et al., 2022) | Some hybrid approaches |
| **InternViT-6B** | Scaled ViT with progressive training (Chen et al., 2024) | InternVL 1.5/2.0 |

The choice of vision encoder determines the quality and type of visual features available to the language model. CLIP-trained encoders excel at semantic understanding but may lack fine-grained spatial detail. DINOv2 provides stronger local features but weaker semantic alignment.

#### 2.1.2 Vision-Language Interface (The Critical Bridge)

This is where the most impactful architectural choices lie:

| Interface | Mechanism | Models | Tokens to LLM |
|-----------|-----------|--------|---------------|
| **Linear projection** | Simple learned linear map from vision to text embedding space | LLaVA-1.0 (Liu et al., 2023) | 256--576 (all patches) |
| **MLP projection** | 2-layer MLP with GELU | LLaVA-1.5, LLaVA-NeXT | 256--2880 |
| **Q-Former** | Learned queries cross-attend to vision features (Li et al., 2023) | BLIP-2, InstructBLIP | 32 (fixed, compressed) |
| **Perceiver Resampler** | Latent array cross-attends to vision tokens (Jaegle et al., 2021) | Flamingo (Alayrac et al., 2022) | 64 (fixed) |
| **Cross-attention injection** | Cross-attention layers inserted into LLM decoder | Flamingo, Otter | N/A (fused) |
| **C-Abstractor** | CNN-based spatial feature compressor (Cha et al., 2024) | Honeybee | 64--144 (compressed) |
| **Spatial pooling + projection** | Average-pool patches then project | Various efficient VLMs | Reduced token count |
| **Dynamic resolution** | Multiple crops at different scales, concatenated (Liu et al., 2024b) | LLaVA-NeXT, InternVL 1.5 | 672--2880 (variable) |

The interface determines: (a) how many visual tokens the LLM must process (directly affecting inference cost), (b) how much visual information is preserved vs. compressed, and (c) whether the LLM can attend to fine spatial detail.

#### 2.1.3 Language Model Backbone

VLMs inherit all LLM architectural decisions (Section 1.1), plus:
- **Frozen vs. fine-tuned LLM:** LLaVA fine-tunes the full LLM; Flamingo keeps it frozen
- **Adapter injection points:** LoRA (Hu et al., 2022), prefix tuning (Li & Liang, 2021), or full fine-tuning
- **Interleaved vs. prepended vision tokens:** Where visual information enters the sequence

#### 2.1.4 Training Recipe

- **Stage 1:** Vision-language alignment (feature alignment, typically on image-caption pairs)
- **Stage 2:** Visual instruction tuning (on instruction-following data)
- **Optional Stage 0:** Pre-training the connector on large-scale noisy data
- **Resolution curriculum:** Training at progressively higher resolutions

### 2.2 What Determines VLM Quality?

Empirical findings from the 2023--2025 VLM explosion suggest the following impact hierarchy:

1. **LLM backbone quality** (highest impact): A stronger LLM almost always produces a stronger VLM. Switching Vicuna-7B to Llama-3-8B in LLaVA improves most benchmarks by 5--15%.
2. **Vision encoder quality and resolution:** Higher-resolution encoders (384px vs. 224px) and better pre-training (SigLIP vs. CLIP) give 3--10% gains on detail-dependent tasks.
3. **Visual token count and interface design:** Q-Former's aggressive compression (32 tokens) sacrifices fine-grained understanding. Dynamic resolution approaches that preserve spatial detail outperform fixed-resolution ones on OCR, chart, and document tasks.
4. **Training data quality and diversity:** The shift from caption-only to instruction-following data (Liu et al., 2023) was the single biggest quality leap for VLMs.
5. **Interface architecture:** The specific interface (MLP vs. Q-Former vs. Perceiver) matters less than the information preservation and token efficiency it achieves.

### 2.3 Why VLM Architecture Search is Harder Than LLM Search

- **Multi-module optimization:** Changes to the vision encoder, interface, and LLM interact non-trivially
- **Task diversity:** VLMs must perform visual QA, OCR, spatial reasoning, counting, chart understanding---each may favor different architectures
- **Training instability:** Multi-stage training with frozen/unfrozen components creates complex optimization landscapes
- **Evaluation complexity:** No single benchmark captures VLM quality; results on MMMU, MMBench, ChartQA, and DocVQA often disagree about which architecture is "better"

---

## Part 3: How FORGE Could Help

### 3.1 Representing LLM/VLM Architectures as Graphs

FORGE operates on Directed Acyclic Graphs (DAGs) where nodes represent operations and edges represent data flow. The first question is: what does the DAG look like for a transformer-based architecture?

#### 3.1.1 NAS-Bench-101 vs. Transformer Graphs: A Structural Comparison

| Property | NAS-Bench-101 | Transformer Block | Full Transformer (32 layers) |
|----------|---------------|-------------------|------------------------------|
| **Nodes** | 2--7 | 8--15 (depends on decomposition) | 200--500 |
| **Edges** | 1--9 | 10--25 | 500--2000 |
| **Operation types** | 5 (input, output, conv1x1, conv3x3, maxpool) | 10--30+ (see below) | Same as block |
| **Graph structure** | Variable (the search space) | Semi-fixed (skeleton is standard) | Repeated blocks with variation |
| **What varies** | Both topology and operations | Primarily operations and parameters | Per-layer operation choices |

#### 3.1.2 Defining Operations for Transformer Graphs

For FORGE to work on transformers, we need a vocabulary of "operation types" analogous to {conv1x1, conv3x3, maxpool3x3} in NAS-Bench-101. A natural vocabulary:

**Attention operations:**
- MHA(h, d_k) --- Multi-Head Attention with h heads, key dimension d_k
- GQA(h, g, d_k) --- Grouped-Query Attention with g groups
- MQA(h, d_k) --- Multi-Query Attention
- SlidingWindow(h, d_k, w) --- Sliding window with window size w
- MLA(h, d_c) --- Multi-Head Latent Attention with compression dimension d_c
- LinearAttn(h, d_k) --- Linear attention variant

**FFN operations:**
- FFN(d_ff, act) --- Standard with activation (ReLU, GELU)
- SwiGLU(d_ff) --- Gated with Swish activation
- MoE(N, k, d_ff) --- Mixture of N experts, top-k routing

**Normalization operations:**
- PreRMSNorm, PostRMSNorm, PreLayerNorm, PostLayerNorm, QKNorm

**Structural operations:**
- Residual, Embedding, Projection, PositionalEncoding(type)

**VLM-specific operations:**
- CrossAttention(vision), QFormer(n_queries), LinearAdapter, MLPAdapter, PerceiverResampler(n_latents)

This gives a vocabulary of approximately 15--30 discrete operation types, compared to 5 in NAS-Bench-101. The FORGE embedding dimension would need to scale accordingly (op_embed_dim of 64--128 vs. the current 32).

#### 3.1.3 Defining Edges

Edges represent data flow between operations. In a standard transformer block:
- Input -> LayerNorm -> Attention -> Residual Add -> LayerNorm -> FFN -> Residual Add -> Output
- Within attention: Input -> Q_proj, K_proj, V_proj -> Attention_compute -> Output_proj
- Residual connections create skip edges

For the full model, edges also connect layer L's output to layer L+1's input. In VLMs, additional edges connect vision encoder output to the interface module and interface module output to LLM input tokens.

### 3.2 Applying Each FORGE Innovation

#### 3.2.1 Factorized Operation Interaction (FOI)

**Core idea in FORGE:** For each edge (u -> v), the message gate depends on BOTH the source operation type op_u and destination operation type op_v, computed via `sigmoid(MLP(emb(op_u) || emb(op_v)))`. This is pre-aggregation pair-conditioned gating.

**Transfer to transformers:** The FOI mechanism would learn that certain operation pairs interact in architecturally meaningful ways. For example:

- **SwiGLU -> MoE:** The combination of gated FFN followed by mixture routing may have a specific quality signature (potentially redundant gating)
- **GQA -> SwiGLU vs. MHA -> SwiGLU:** The attention type affects what information the FFN receives, and thus the quality of the FFN's output
- **RMSNorm -> MHA vs. LayerNorm -> MHA:** Normalization choice affects attention pattern quality
- **CrossAttention -> RMSNorm vs. LinearAdapter -> RMSNorm:** In VLMs, the interface-to-normalization interaction affects feature adaptation

The key insight from FORGE is that **~63% of performance variance comes from operation identity within a fixed topology** (for NAS-Bench-101). If a similar dominance holds for transformers---where the macro-topology is relatively fixed but operation choices vary---then pair-conditioned gating on operation types would be the right inductive bias.

**Obstacle:** In NAS-Bench-101, operations are purely categorical (conv3x3 is conv3x3). In transformers, operations are parameterized (GQA with 4 groups vs. 8 groups). The operation embedding must encode both the type and its continuous parameters. Possible solutions:
- Discretize parameters into bins (GQA-4, GQA-8 as separate types)
- Use a hybrid embedding: categorical type embedding + continuous parameter embedding, concatenated

**Feasibility:** HIGH. The factorized embedding approach naturally extends to larger operation vocabularies. The MLP that computes pair gates can handle higher-dimensional embeddings without architectural changes.

#### 3.2.2 Adaptive Gate Complexity (Wiener/Tikhonov Shrinkage)

**Core idea in FORGE:** The gate decomposes as `g = g_base + alpha(n) * g_residual`, where `alpha_k = sigma_k^2 / (sigma_k^2 + lambda(n))` and `lambda(n) = C * log(d) / n`. With few training examples, pair interactions are suppressed; with many, they activate.

**Transfer to transformers:** This mechanism is critically relevant because **we will never have NAS-Bench-scale data for LLM architectures.** A hypothetical LLM-NAS-Bench might contain:
- ~100 architectures at 7B scale (each costing $100K+ to train)
- ~1000 architectures at 1B scale (each costing $5K--20K)
- ~10,000 architectures at 125M scale (each costing $100--500)

The adaptive gate would automatically calibrate:
- At n=100 (7B models): Nearly pure scalar gating. The model learns "SwiGLU is generally better than standard FFN" but cannot reliably learn pair-specific interactions.
- At n=1000 (1B models): Partial pair activation. The model begins to learn "SwiGLU after GQA is better than SwiGLU after MHA at this scale."
- At n=10,000 (125M models): Full pair gating. Rich interaction patterns become learnable.

**Multi-scale transfer application:** Train the predictor on many small-scale architectures (full pair gating), then use it to predict large-scale performance with appropriate lambda adjustment. The shrinkage coefficient could incorporate a scale-dependent noise term:

```
lambda(n, s) = C * log(d) / n + C_scale * |log(s/s_target)|
```

where s is the training scale and s_target is the prediction target scale, adding uncertainty for cross-scale extrapolation.

**Obstacle:** The lambda formula uses a learned C (initialized at 10) that self-calibrates per layer. For transformer architecture spaces with different variance characteristics, C would adapt automatically, though the functional form λ(n) = C·log(d)/n may itself need re-derivation for transformer-scale problems.

**Feasibility:** HIGH for the concept; MEDIUM for direct formula transfer. The principle of data-adaptive complexity is universally applicable. The specific formula may need re-derivation for transformer-scale problems.

#### 3.2.3 Virtual Node

**Core idea in FORGE:** A global relay node connected bidirectionally to all real nodes, reducing graph diameter to 2 and providing a global architecture summary. Contributed +0.011 KT on NAS-Bench-101.

**Transfer to transformers:** Transformer architecture graphs are much larger (200--500 nodes for a 32-layer model) than NAS-Bench-101 graphs (5--7 nodes). A single virtual node may be insufficient for summarizing such large graphs.

**Proposed adaptation---Hierarchical virtual nodes:**
- **Layer-level VN:** One virtual node per transformer block, summarizing that block's configuration
- **Section-level VN:** One virtual node per group of blocks (e.g., first 8 layers, middle 16, last 8)
- **Global VN:** One virtual node for the entire architecture

This creates a three-level hierarchy: operation nodes -> layer VNs -> section VNs -> global VN. The layer VNs would capture local patterns (e.g., "this block uses GQA + SwiGLU + RMSNorm"), section VNs would capture meso-scale patterns (e.g., "the middle section uses denser MoE"), and the global VN would capture the overall architecture signature.

**For VLMs specifically:** Separate virtual nodes for the vision encoder, interface module, and language model would provide module-level summaries, with a global VN connecting them. This aligns with the modular structure of VLMs.

**Obstacle:** Diminishing returns. Virtual nodes help most when graph diameter is large relative to message passing depth. With enough GNN layers, information can propagate without virtual nodes. The +0.011 KT gain on 7-node graphs may not scale to 500-node graphs.

**Feasibility:** MEDIUM. The concept transfers cleanly, but the benefit may be smaller for larger graphs where standard message passing already provides adequate information flow with sufficient layers.

#### 3.2.4 Bidirectional Encoding

**Core idea in FORGE:** Independent forward (data flow) and reverse (gradient flow) message passing stacks with separate weights. The forward direction captures "what information flows from earlier operations to later ones" and the reverse captures "how gradients propagate from the loss back through the architecture."

**Transfer to transformers:** This innovation is particularly well-suited to transformers because:

1. **Forward data flow matters:** In a transformer, the sequential processing from embedding through attention and FFN layers to the output logits defines the model's representational pathway. Operations early in the network (embedding, first few attention layers) set the stage for later processing. A forward pass through the architecture DAG captures this.

2. **Gradient flow matters even more:** The trainability of a transformer architecture depends critically on gradient flow. Residual connections, normalization placement (pre-norm vs. post-norm), and depth all affect gradient magnitude. Pre-norm transformers have more stable gradients than post-norm (Xiong et al., 2020), which is *why* they train better. The reverse message passing direction in FORGE could learn to predict gradient flow characteristics.

3. **For VLMs, bidirectional encoding captures both frozen and fine-tuned paths.** In a VLM with a frozen vision encoder and fine-tuned LLM, gradients only flow through the fine-tuned components. The reverse encoding would naturally learn that frozen components have zero gradient signal, encoding a crucial architectural property.

**Extension---Three-directional encoding for VLMs:**
- Forward: data flow from image pixels through vision encoder, interface, and LLM to output
- Reverse: gradient flow from loss back through trainable components
- Cross-modal: information flow between vision and language pathways (through cross-attention or adapter)

**Feasibility:** HIGH. This transfers directly with no modification to the core mechanism. The only change is using transformer-specific edge definitions.

#### 3.2.5 Net2Net Zero-Initialization

**Core idea in FORGE:** The pair gate residual is initialized to output zero (`nn.init.zeros_` on the last linear layer), making the model exactly equivalent to scalar (destination-only) gating at initialization. Pair interactions activate only when gradient signal justifies them.

**Transfer to transformers:** This principle enables a powerful training strategy for the architecture predictor:

1. **Start with a simple model.** At initialization, the predictor uses only destination-type gating: "SwiGLU nodes tend to increase quality" regardless of what feeds into them. This is learnable from very few examples.

2. **Gradually activate pair interactions.** As training data accumulates, the pair residual weights become non-zero, capturing interactions like "SwiGLU after GQA-4 is specifically better than SwiGLU after GQA-8 at 7B scale."

3. **Connection to progressive training.** This mirrors the progressive training strategy used in scaling law research: start with small models and simple observations, then refine with larger models and more detailed patterns.

**Extension for hierarchical architecture representation:** The Net2Net principle could be applied hierarchically:
- Level 0 (zero-init): Predict quality from operation frequency counts alone (e.g., "uses SwiGLU", "uses GQA")
- Level 1 (first to activate): Predict from local pair interactions within blocks
- Level 2 (last to activate): Predict from cross-block interaction patterns

This creates a natural curriculum where the predictor first learns coarse architecture quality signals and then refines with fine-grained structural patterns.

**Feasibility:** HIGH. The initialization strategy is architecture-agnostic and transfers directly.

### 3.3 Summary: Innovation Transfer Assessment

| FORGE Innovation | Transfers to LLM? | Transfers to VLM? | Modification Needed | Key Obstacle |
|-----------------|-------------------|-------------------|-------------------|-------------|
| FOI (pair gating) | Yes | Yes | Larger op vocabulary, parameterized ops | Discretizing continuous parameters |
| Adaptive complexity | Yes (critical) | Yes (critical) | Re-calibrate C, add scale term | Unknown variance characteristics |
| Virtual node | Partially | Yes (modular VNs) | Hierarchical VN structure | Diminishing returns on large graphs |
| Bidirectional encoding | Yes | Yes (extend to 3-dir) | Define forward/reverse/cross edges | Defining meaningful edge directions |
| Net2Net zero-init | Yes | Yes | No modification needed | None (direct transfer) |

---

## Part 4: Specific Research Directions

### Research Direction 1: FORGE-T -- Transformer Architecture Performance Prediction

**Problem statement:** Given a transformer architecture specification (attention type per layer, FFN type per layer, normalization, depth, width, head configuration), predict its training loss at a given compute budget without training it.

**How FORGE applies:** Represent the transformer as a DAG with FORGE's operation vocabulary (Section 3.1.2). Train the FORGE predictor on a dataset of transformer architectures trained at small scale. Use the adaptive gate to handle limited training data (perhaps only 100--500 architectures).

**Expected challenges:**
- Creating the training dataset requires training hundreds of transformer variants, even at small scale (125M--1B parameters). Cost: $50K--200K.
- Cross-scale prediction is unproven. An architecture that performs well at 125M may not be optimal at 7B.
- Transformer architecture spaces are less diverse than NAS cell spaces---most good transformers look similar.

**Feasibility:** 3/5. The core FORGE transfer is straightforward, but the data collection cost is substantial.

**Potential impact:** 5/5. A reliable transformer quality predictor would save millions in wasted compute on suboptimal architectures.

### Research Direction 2: Adaptive MoE Topology Prediction

**Problem statement:** For Mixture-of-Experts transformers, predict which layers should use MoE, how many experts to use, and what routing strategy works best, given a compute budget.

**How FORGE applies:** MoE architectures have a natural DAG structure: input -> router -> expert_1 / expert_2 / ... / expert_N -> combiner. FORGE's pair-conditioned gating could learn interactions between MoE configuration and surrounding operations. For example: "MoE(16 experts, top-2) after GQA-8 outperforms MoE(8 experts, top-2) after GQA-4."

The adaptive gate is crucial here because MoE design space is enormous (which of 32+ layers get MoE, how many experts per layer, routing strategy) but training data for MoE architectures is scarce (DeepSeek, Mixtral, Switch Transformer, and a handful of others).

**Expected challenges:**
- MoE architectures exhibit complex training dynamics (load balancing, expert collapse) that may not be predictable from architecture structure alone.
- The interaction between routing strategy and expert count is highly non-linear.

**Feasibility:** 3/5. The search space is well-defined, but MoE training dynamics add unpredictable variance.

**Potential impact:** 4/5. MoE is the dominant strategy for scaling beyond dense model limits; optimizing MoE topology could yield significant efficiency gains.

### Research Direction 3: VLM Interface Architecture Search

**Problem statement:** Given a vision encoder and LLM backbone (both fixed), find the optimal vision-language interface architecture (adapter type, token compression ratio, number of cross-attention layers, etc.).

**How FORGE applies:** The interface module is a small DAG (5--20 nodes) connecting vision features to language tokens. This is the closest analog to NAS-Bench-101's cell search. FORGE could be applied almost directly:
- Nodes: adapter operations (linear, MLP, cross-attention, pooling, etc.)
- Edges: data flow from vision features through adapter to LLM input
- FOI gating: learns which adapter operations interact well (e.g., "cross-attention before spatial pooling" vs. "spatial pooling before linear projection")

The adaptive gate handles the limited data regime: we can train perhaps 100--300 interface variants on a fixed vision encoder + LLM combination (each taking hours, not weeks).

**Expected challenges:**
- Interface quality interacts with training recipe (learning rate, stage 1 vs. stage 2 balance).
- Evaluation requires multiple benchmarks, making the target variable multi-dimensional.

**Feasibility:** 4/5. This is the most natural application of FORGE to VLMs.

**Potential impact:** 4/5. Interface design is the most active area of VLM research, and small improvements translate to better visual understanding.

### Research Direction 4: Cross-Scale Architecture Transfer with Adaptive Shrinkage

**Problem statement:** Train many architectures at 125M parameter scale, use FORGE to predict which architectures will perform best at 7B or 70B scale.

**How FORGE applies:** The adaptive shrinkage mechanism provides a principled way to handle the uncertainty of cross-scale prediction. When predicting for a target scale with no direct data at that scale, the effective lambda should be large, suppressing pair interactions and relying on simple operation-level signals that are more likely to transfer across scales. As direct data at the target scale becomes available (even a few points), lambda decreases and scale-specific patterns activate.

Formally, extend the lambda formula:

```
lambda(n, s) = C * log(d) / n_effective
n_effective = n_same_scale + gamma * n_different_scale
gamma = exp(-beta * |log(s_train / s_target)|)
```

where gamma discounts training data from different scales based on the scale gap.

**Expected challenges:**
- The gamma discount factor is unknown and must be estimated.
- Some architectural choices (MoE, attention type) may transfer across scales while others (depth/width ratio) may not.
- This requires training architectures at multiple scales, multiplying data collection cost.

**Feasibility:** 2/5. The theoretical framework is clean, but empirical validation requires enormous compute.

**Potential impact:** 5/5. Reliable cross-scale transfer would be a breakthrough in LLM design.

### Research Direction 5: Hardware-Aware LLM Architecture Prediction

**Problem statement:** Predict not only the quality of a transformer architecture but also its inference latency, memory usage, and throughput on specific hardware (A100, H100, TPU v5).

**How FORGE applies:** FORGE's graph representation naturally encodes information relevant to hardware efficiency. For example:
- MoE operations have all-to-all communication overhead on multi-GPU setups
- Sliding window attention has different memory patterns than full attention
- SwiGLU has 50% more parameters than standard FFN for the same d_ff

FORGE's pair-conditioned gating could learn hardware-specific operation interactions. For example, "MoE after GQA is slower than expected on 8xA100 due to memory bandwidth contention" --- a pattern that depends on BOTH operation types.

**Multi-task prediction:** Train FORGE with multiple output heads: one for quality (loss), one for latency, one for memory, one for throughput. The graph encoder is shared, but the prediction heads differ. The adaptive gate ensures that hardware prediction (which may have more training data from profiling) uses richer pair interactions than quality prediction (which has less data).

**Expected challenges:**
- Hardware performance depends on implementation details (kernel fusion, memory layout) not captured by the architecture DAG.
- Different hardware platforms have very different bottlenecks.

**Feasibility:** 3/5. Hardware profiling data is cheap to collect (just run inference, no training needed), but quality prediction remains data-limited.

**Potential impact:** 4/5. Hardware-aware architecture selection is increasingly important as model serving costs dominate.

### Research Direction 6: Progressive Architecture Refinement for LLMs

**Problem statement:** Use FORGE as a surrogate to guide iterative architecture refinement, starting from a baseline architecture and making incremental changes guided by the predictor.

**How FORGE applies:** Instead of searching a full architecture space, start with an existing architecture (e.g., Llama 3 architecture) and use FORGE to evaluate proposed modifications:
1. "What if we replace MHA with GQA in layers 1--16?"
2. "What if we add MoE to every 4th layer?"
3. "What if we use sliding window in the first 8 layers?"

FORGE predicts the quality delta for each proposed change. The Net2Net zero-initialization ensures the predictor starts with conservative predictions (small deltas from baseline) and only predicts large changes when data supports it.

**Expected challenges:**
- FORGE needs to predict quality CHANGES, not absolute quality. The prediction target is more nuanced.
- The space of possible modifications is still large.

**Feasibility:** 4/5. This is a practical, incremental approach that does not require a massive training data collection effort.

**Potential impact:** 3/5. Improvements would be incremental rather than transformative.

### Research Direction 7: LLM-Bench -- A Tabular Benchmark for Transformer Architectures

**Problem statement:** Create the transformer equivalent of NAS-Bench-101: a publicly available dataset of thousands of transformer architectures with their training losses at multiple scales.

**How FORGE applies:** FORGE would be both a consumer and a validation tool for this benchmark. The benchmark would enable:
- Fair comparison of architecture predictors (FORGE vs. baselines)
- Calibration of FORGE's adaptive shrinkage for transformers
- Community-wide progress on transformer architecture search

**Proposed design:**
- **Scale 1 (125M):** 5,000--10,000 architectures, ~$500K total training cost
- **Scale 2 (1B):** 500--1,000 architectures, ~$2M total training cost
- **Scale 3 (7B):** 50--100 architectures, ~$5M total training cost
- Each architecture varies attention type, FFN type, normalization, depth, width, and per-layer heterogeneity
- All trained on the same data (e.g., a fixed 100B token subset of common crawl)

**Expected challenges:**
- Cost: $5M--10M total, requiring institutional or industry funding.
- Staleness: Transformer design evolves rapidly; the benchmark may become outdated.
- Representativeness: Any finite search space misses future innovations.

**Feasibility:** 2/5. The cost barrier is severe, though it could be distributed across institutions.

**Potential impact:** 5/5. This would unlock an entire research subfield.

### Research Direction 8: Predicting Emergent Capabilities from Architecture

**Problem statement:** Can architectural properties predict whether a model will exhibit emergent capabilities (chain-of-thought reasoning, in-context learning, tool use) at sufficient scale?

**How FORGE applies:** If certain operation combinations or structural patterns correlate with emergent capabilities, FORGE's pair-conditioned gating could detect these patterns. For example, perhaps models with deeper attention stacks and shallower FFN blocks develop better in-context learning.

The adaptive gate is essential here because data on emergent capabilities is extremely scarce (perhaps 20--50 models with documented emergent behavior evaluations).

**Expected challenges:**
- Emergent capabilities may depend primarily on scale and data, not architecture.
- The definition of "emergent" is contested (Schaeffer et al., 2024 argue emergent abilities may be measurement artifacts).
- Extremely limited data makes any prediction unreliable.

**Feasibility:** 1/5. This is highly speculative with current data availability.

**Potential impact:** 5/5. If achievable, it would fundamentally change how we design and scale LLMs.

### Research Direction 9: FORGE for Compound AI System Topology

**Problem statement:** Modern AI systems are not single models but compositions of models, retrievers, tools, and code executors (Zaharia et al., 2024). Can FORGE predict the quality of a compound system from its topology?

**How FORGE applies:** A compound AI system (e.g., RAG pipeline, agent system, chain-of-thought with tool use) is naturally a DAG:
- Nodes: model calls (LLM, embedding model, reranker), retrieval operations, tool calls
- Edges: data flow between components
- Operation types: LLM(size, type), Retriever(type, top-k), Reranker, ToolCall, CodeExecutor

FORGE's pair-conditioned gating could learn that "Retriever -> Reranker -> LLM" outperforms "Retriever -> LLM" for knowledge-intensive tasks, or that "LLM -> CodeExecutor -> LLM" enables better mathematical reasoning than a single LLM call.

**Expected challenges:**
- System quality depends heavily on prompt engineering, not just topology.
- The number of possible compound system topologies is enormous.
- Evaluation is task-dependent and noisy.

**Feasibility:** 2/5. The abstraction is appealing, but the signal-to-noise ratio may be too low.

**Potential impact:** 4/5. Automated compound system design is a frontier problem.

### Research Direction 10: Distilling Scaling Laws into FORGE

**Problem statement:** Encode known scaling law relationships (Kaplan et al., 2020; Hoffmann et al., 2022; Clark et al., 2022) as priors in FORGE's architecture predictor.

**How FORGE applies:** Scaling laws provide strong priors on how depth, width, and parameter count relate to loss. These priors could be encoded in FORGE's base gate (g_base), while the pair residual (g_residual) captures deviations from scaling law predictions.

Concretely:
- g_base incorporates a scaling-law-derived quality estimate based on parameter count and FLOPs
- g_residual captures architecture-specific adjustments: "This specific configuration of GQA + SwiGLU + MoE at 7B scale performs 0.02 nats better than the scaling law predicts"

The adaptive shrinkage then controls how much the predictor deviates from scaling law predictions based on available data.

**Expected challenges:**
- Integrating continuous scaling law predictions with FORGE's discrete graph representation.
- Scaling laws are fit to specific training setups; they may not generalize across data distributions.

**Feasibility:** 3/5. The theoretical framing is elegant, and scaling laws provide genuine prior information.

**Potential impact:** 4/5. Combining scaling laws with architecture-specific prediction could provide the best of both worlds.

### Summary Table: Research Directions

| # | Direction | Feasibility | Impact | Compute Cost | Novelty |
|---|-----------|-------------|--------|-------------|---------|
| 1 | FORGE-T (Transformer predictor) | 3 | 5 | $50K--200K | Medium |
| 2 | MoE topology prediction | 3 | 4 | $100K--500K | High |
| 3 | VLM interface search | 4 | 4 | $10K--50K | Medium |
| 4 | Cross-scale transfer | 2 | 5 | $500K+ | High |
| 5 | Hardware-aware prediction | 3 | 4 | $10K--50K | Medium |
| 6 | Progressive refinement | 4 | 3 | $20K--100K | Low |
| 7 | LLM-Bench | 2 | 5 | $5M--10M | High |
| 8 | Emergent capability prediction | 1 | 5 | Unclear | Very High |
| 9 | Compound system topology | 2 | 4 | $5K--20K | High |
| 10 | Scaling law integration | 3 | 4 | $50K--200K | Medium |

**Recommended priority order:** 3 (VLM interface, highest feasibility-to-impact ratio) -> 6 (progressive refinement, practical and low-risk) -> 1 (FORGE-T, foundational) -> 5 (hardware-aware) -> 10 (scaling law integration) -> 2 (MoE topology).

---

## Part 5: Related Work

### 5.1 NAS for Transformers

**AutoFormer (Chen et al., ICLR 2022).** A one-shot NAS method for vision transformers. Uses weight sharing across a supernet that encodes depth, embedding dimension, head number, and MLP ratio as searchable dimensions. The supernet is trained once, and subnetworks are evaluated by inheriting weights. Applied to ViT for image classification, not language models. Key limitation: the weight-sharing supernet approach does not scale to LLM-sized models.

**S3 -- Searching for Sparse Structures (Chen et al., 2021).** Searches for structured sparsity patterns in transformers, finding that different layers benefit from different sparsity patterns. Relevant to per-layer heterogeneity in LLMs.

**HAT -- Hardware-Aware Transformers (Wang et al., NeurIPS 2020).** Uses NAS to find transformer architectures optimized for specific hardware latency constraints. Applied to machine translation (small transformers), not LLMs. Demonstrates that hardware-aware search can find architectures 3x faster than standard transformers at the same quality.

**Evolved Transformer (So et al., ICML 2019).** Uses evolutionary search to discover transformer blocks for machine translation. Found a variant with fewer parameters at the same quality, but the search itself required 250 GPU-years. The "Primer" follow-up (So et al., 2022) used a more efficient search strategy.

**NASViT (Gong et al., CVPR 2022).** Searches for vision transformer architectures using gradient-based NAS. The search discovers non-trivial depth and width configurations that outperform manual designs.

**AutoDistil (Xu et al., 2022).** Uses NAS to find optimal architectures for knowledge distillation from large to small transformers.

**LiteTransformerSearch (Wu et al., 2020).** Searches for efficient transformer variants for mobile deployment, combining attention with lightweight convolutions.

**UniNet (Liu et al., 2022b).** A unified search space for both CNN and Transformer architectures, allowing the search to blend convolutional and attention operations within a single network.

### 5.2 Efficient LLM Architecture Design (Non-NAS)

**Scaling Laws (Kaplan et al., 2020).** Established empirical power laws relating model size N, dataset size D, and compute C to language model loss: L(N) ~ N^{-0.076}, L(D) ~ D^{-0.095}. Crucially, these laws treat architecture as fixed (standard transformer) and only vary scale.

**Chinchilla / Training Compute-Optimal LLMs (Hoffmann et al., 2022).** Revised scaling laws showing that many large models were over-parameterized and under-trained. Chinchilla (70B params, 1.4T tokens) matched GPT-3 (175B params, 300B tokens) at much lower inference cost. The key insight: optimal allocation is roughly equal compute to model size and data size.

**muP -- Maximal Update Parameterization (Yang et al., 2022).** A principled framework for transferring hyperparameters (learning rate, initialization) from small models to large ones. Enables reliable small-scale ablation for LLM design decisions. Used by Cerebras and others for production LLM training.

**Scaling Laws for Downstream Tasks (Isik et al., 2024).** Extends scaling laws to predict downstream task performance from pre-training loss, enabling architecture decisions based on task-specific objectives.

**Beyond Chinchilla-Optimal (Sardana & Frankle, 2023).** Argues that when inference cost dominates, training smaller models on more data (beyond Chinchilla-optimal) is economically superior.

**Scaling Laws for MoE (Clark et al., 2022).** Extends scaling laws to Mixture-of-Experts models, finding that MoE scaling follows different exponents than dense models.

### 5.3 VLM Architecture Search and Optimization

**Honeybee (Cha et al., 2024).** Systematically compares vision-language interface designs (C-Abstractor, resampler, linear projection) and identifies key design principles: spatial feature preservation and flexible token compression.

**LLaVA-NeXT (Liu et al., 2024b).** Demonstrates that dynamic resolution (multiple crops at different scales) significantly outperforms fixed resolution, effectively searching the resolution/token-count design space.

**InternVL series (Chen et al., 2024).** Progressively scales the vision encoder (from ViT-L to InternViT-6B) and systematically explores vision-language interface designs, demonstrating that vision encoder scale matters more than interface complexity.

**MM1 (McKinzie et al., 2024).** An Apple research paper that systematically ablates VLM architecture choices: vision encoder, interface, image resolution, and token count. Finds that image resolution and token count matter more than the specific interface architecture.

**Cambrian-1 (Tong et al., 2024).** Evaluates VLM design across multiple axes with controlled experiments. Proposes a "Spatial Vision Aggregator" that combines features from multiple vision encoders.

### 5.4 Graph-Based Representation of Neural Architectures

**GATES (Ning et al., ECCV 2020; TPAMI 2022).** Represents neural architectures as DAGs and uses GCN with operation-type gating to predict performance. The direct predecessor of FORGE. GATES uses destination-only post-aggregation gating; FORGE extends to pair-conditioned pre-aggregation gating.

**TA-GATES (Ning et al., NeurIPS 2022).** Extends GATES with topology-aware cross-attention encoding. Adds a separate attention mechanism for capturing structural patterns beyond what GCN message passing captures.

**Arch2Vec (Yan et al., ICML Workshop 2020).** Uses variational autoencoders to learn unsupervised architecture embeddings from graph structure. The embeddings can be used for architecture search.

**NAR-Former / NAR-Former V2 (Yi et al., 2023, 2024).** Uses a transformer-based encoder (not GNN) to predict architecture performance, encoding the architecture as a sequence of operations. Achieves strong results on NAS-Bench-101/201 but does not use graph structure explicitly.

**NAAP (Xu et al., 2021).** Neural Architecture Attribute Prediction: predicts multiple architecture properties (accuracy, latency, memory) from graph representations.

**BRP-NAS (Dudziak et al., 2020).** Binary Relation Predictor for NAS: predicts which of two architectures is better (pairwise comparison). This ranking-focused approach aligns with FORGE's use of ranking loss.

### 5.5 Performance Prediction for Large Models

**Neural Scaling Laws (Henighan et al., 2020).** Extends scaling laws beyond language modeling to other modalities (images, video, math, games), suggesting universal scaling behavior.

**Broken Neural Scaling Laws (Caballero et al., 2023).** Identifies cases where simple power-law scaling breaks down, particularly for downstream tasks and when extrapolating far beyond the training regime. Proposes a "broken power law" with separate exponents for different scale regimes.

**Observational Scaling Laws (Ruan et al., 2024).** Proposes using existing models as observational data to predict the performance of new models, without controlled experiments. Relevant to FORGE's approach of learning from existing architecture evaluations.

**Skill-Mix Evaluation (Yu et al., 2024).** Proposes evaluating LLMs on combinatorial compositions of skills, providing a more fine-grained quality signal that could serve as a better prediction target for architecture predictors.

### 5.6 Hardware-Aware NAS for LLMs

**FlexiBERT (Tuli et al., 2022).** Searches for BERT architectures optimized for specific hardware, allowing attention head and FFN configurations to vary per layer.

**EfficientFormer (Li et al., 2022b).** Uses latency-aware NAS to find efficient ViT variants for mobile deployment. Discovers that a hybrid CNN-attention architecture optimally trades off latency and accuracy on mobile hardware.

**OFA -- Once-for-All (Cai et al., ICLR 2020).** Trains a single supernet that supports many sub-networks for different hardware constraints. Applied to CNNs and small transformers but could in principle extend to LLMs.

**SpAtten (Wang et al., 2021).** Proposes sparse attention patterns discovered via search to reduce inference cost on specific hardware accelerators.

**LLM-Viewer (Yuan et al., 2024).** Profiles LLM inference on various hardware, providing the kind of hardware performance data that a FORGE hardware-aware predictor would need.

### 5.7 Architecture Efficiency Beyond Search

**Mixture-of-Depths (Raposo et al., 2024).** Allows the model to dynamically skip layers for "easy" tokens, combining architectural design with dynamic inference.

**Layer Pruning (Men et al., 2024).** Shows that 25--50% of layers in trained LLMs can be removed with minimal quality loss, suggesting significant architectural redundancy.

**MatFormer (Devvrit et al., 2023).** Trains a single model that can be extracted at multiple sizes (via nested matrix structure), amortizing training cost across multiple deployment targets.

**Sheared Llama (Xia et al., 2023).** Prunes a trained Llama model to a smaller target architecture using structured pruning guided by data. Achieves strong performance at the target size with a fraction of the full training cost.

---

## Part 6: The Broader Vision

### 6.1 Could FORGE Become a General-Purpose Architecture Quality Predictor?

FORGE's core innovations are domain-agnostic:

- **FOI (pair-conditioned gating):** Any DAG with typed nodes can benefit from pair-aware message passing. The operation vocabulary changes (conv3x3 in CNNs vs. GQA in transformers vs. LSTM in sequence models) but the mechanism is the same.

- **Adaptive shrinkage:** The Wiener/Tikhonov formula is universal. Any prediction problem with limited data benefits from adaptive complexity control. The lambda(n) formula requires re-calibration (the constant C may differ) but the principle applies everywhere.

- **Net2Net zero-init:** Function-preserving initialization is a general principle applicable to any model with a base + residual decomposition.

**The obstacle to universality** is the operation vocabulary. Each domain (CNNs, transformers, RNNs, state-space models, graph neural networks) has a different set of operations. A truly universal predictor would need:
1. A meta-level operation embedding that encodes operation properties (parameter count, FLOPs, activation function type, receptive field) rather than operation identity
2. A way to handle parameterized operations (GQA-4 vs. GQA-8 vs. GQA-16)
3. Transfer learning across domains (e.g., pre-train on CNN architectures, fine-tune on transformer architectures)

This is achievable in principle. The operation embedding in FORGE (`nn.Embedding(num_ops, op_embed_dim)`) could be replaced with an operation encoder that takes operation properties as input and produces an embedding. The rest of the architecture (FOI gating, adaptive shrinkage, bidirectional encoding) would remain unchanged.

### 6.2 What Would a NAS-Bench for LLMs Look Like?

A useful LLM architecture benchmark would need:

**Minimum viable benchmark (MVB):**
- 1,000 transformer variants at 125M scale
- 100 variants at 1B scale
- 10 variants at 7B scale
- All trained on the same 50B--100B token dataset
- Evaluation on: perplexity, MMLU, HellaSwag, HumanEval, GSM8K
- Estimated cost: $500K--1M
- Release: architecture specs, training curves, final metrics, hardware profiles

**Comprehensive benchmark:**
- 10,000 variants at 125M, 1,000 at 1B, 100 at 7B, 10 at 70B
- Multiple data distributions (web, code, science)
- Multiple training recipes (constant LR, cosine, WSD)
- Estimated cost: $5M--10M

**Design constraints for the search space:**
- Fix the general structure (transformer with pre-norm, residual connections) and vary:
  - Attention type per layer (MHA, GQA-4, GQA-8, MQA, sliding-window-4096, sliding-window-8192)
  - FFN type per layer (standard, SwiGLU, MoE-8-top2, MoE-16-top2)
  - Norm type (RMSNorm, LayerNorm)
  - Head dimension (64, 128)
  - Per-layer width variation (+/- 25% from base)
- This gives approximately 6 * 4 * 2 * 2 * 3 = 288 possible configurations PER LAYER, and with 32 layers, the full combinatorial space is 288^32---astronomically large. Practical benchmarks would sample from this space using Latin hypercube or Sobol sequences.

**VLM extension:**
- 500 interface variants on a fixed ViT-L + Llama-3-8B backbone
- Varying: interface type, token count, resolution, training recipe
- Cost: $100K--500K (interfaces are cheap to train, O(hours) each)

### 6.3 How This Connects to the Future of AI Engineering

The trajectory from manual design to automated architecture search mirrors the broader evolution of software engineering:

**1950s--1990s:** Software written in assembly, then C, with manual optimization. Expert programmers made all architectural decisions.

**2000s--2020s:** Compilers, profilers, and auto-tuning tools (ATLAS, TVM, Halide) automated low-level optimization. Programmers focused on high-level architecture.

**2020s--2030s (projected):** AI model design follows the same pattern. Currently, expert ML researchers make architectural decisions manually. The next phase:
- Scaling laws automate compute allocation decisions (already happening)
- NAS/FORGE-style predictors automate fine-grained architecture decisions (this work)
- Hardware-aware optimization automates deployment decisions (partially happening)

FORGE's contribution to this trajectory is a principled predictor that:
1. Respects the graph structure of neural architectures (not just parameter counts)
2. Adapts its own complexity to available data (critical for expensive architecture evaluations)
3. Learns operation interactions (the most informative signal for architecture quality)

The ultimate vision is a design tool where an engineer specifies constraints (compute budget, latency requirement, target tasks, hardware) and the system returns a Pareto frontier of optimal architectures, ranked by FORGE-style predictors trained on accumulated community data (the LLM-Bench vision).

### 6.4 Honest Assessment: What Is Speculative vs. Grounded

**Grounded (high confidence):**
- FORGE's innovations transfer conceptually to transformer architecture representation
- The adaptive shrinkage mechanism is critically important for data-scarce LLM architecture prediction
- VLM interface search (Research Direction 3) is immediately feasible
- The pair-conditioned gating inductive bias is appropriate for transformer architectures where operation choice is a dominant quality signal

**Promising but unproven (medium confidence):**
- FORGE would achieve strong performance on a hypothetical LLM architecture benchmark
- Cross-scale transfer with adaptive lambda is mathematically sound but empirically untested
- Hardware-aware multi-task prediction would benefit from shared graph encoding
- The hierarchical virtual node structure would help for large transformer graphs

**Speculative (low confidence):**
- Predicting emergent capabilities from architecture alone
- Compound AI system topology prediction
- A single universal predictor working across CNN, transformer, and SSM architectures without re-training

---

## References

### NAS and Architecture Search
- Cai, H., Gan, C., Wang, T., Zhang, Z., & Han, S. (2020). Once-for-All: Train One Network and Specialize it for Efficient Deployment. ICLR.
- Chen, M., et al. (2022). AutoFormer: Searching Transformers for Visual Recognition. ICLR.
- Chen, S., et al. (2021). S3: Searching for Sparse Structures in Transformers.
- Dong, X. & Yang, Y. (2020). NAS-Bench-201: Extending the Scope of Reproducible NAS Research. ICLR.
- Dudziak, L., et al. (2020). BRP-NAS: Prediction-Based NAS using GCNs. NeurIPS.
- Gong, C., et al. (2022). NASViT: Neural Architecture Search for Efficient Vision Transformers. CVPR.
- Real, E., et al. (2019). Regularized Evolution for Image Classifier Architecture Search. AAAI.
- So, D., Le, Q., & Liang, C. (2019). The Evolved Transformer. ICML.
- So, D., Mane, W., & Le, Q. (2022). Primer: Searching for Efficient Transformers for Language Modeling. NeurIPS.
- Wang, H., et al. (2020). HAT: Hardware-Aware Transformers for Language Modeling. NeurIPS.
- Xu, J., et al. (2022). AutoDistil: Few-shot Task-Agnostic Neural Architecture Search for Distilling Large Language Models.
- Ying, C., et al. (2019). NAS-Bench-101: Towards Reproducible Neural Architecture Search. ICML.
- Zela, A., et al. (2022). NAS-Bench-301 and the Case for Surrogate Benchmarks for NAS. JMLR.
- Zoph, B. & Le, Q. (2017). Neural Architecture Search with Reinforcement Learning. ICLR.

### Architecture Encoders and Predictors
- Ning, X., et al. (2020). A Generic Graph-based Neural Architecture Encoding Scheme for Predictor-based NAS (GATES). ECCV.
- Ning, X., et al. (2022a). GATES. IEEE TPAMI.
- Ning, X., et al. (2022b). TA-GATES: An Encoding Scheme for Neural Network Architectures. NeurIPS.
- Xu, J., et al. (2021). Neural Architecture Attribute Prediction (NAAP).
- Yan, S., et al. (2020). Does Unsupervised Architecture Representation Learning Help NAS? (Arch2Vec). ICML Workshop.
- Yi, M., et al. (2023). NAR-Former: Neural Architecture Representation Transformer for Performance Prediction.
- Yi, M., et al. (2024). NAR-Former V2: Rethinking Neural Architecture Representation from a Multi-Objective Perspective.

### LLM Architecture and Scaling
- Ainslie, J., et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP.
- Beltagy, I., Peters, M., & Cohan, A. (2020). Longformer: The Long-Document Transformer.
- Clark, A., et al. (2022). Unified Scaling Laws for Routed Language Models. ICML.
- DeepSeek-AI (2024). DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.
- Dehghani, M., et al. (2023). Scaling Vision Transformers to 22 Billion Parameters (ViT-22B). ICML.
- Henry, A., Dachapally, P., Pawar, S., & Chen, Y. (2020). Query-Key Normalization for Transformers. EMNLP Findings.
- Hoffmann, J., et al. (2022). Training Compute-Optimal Large Language Models (Chinchilla). NeurIPS.
- Jiang, A., et al. (2023). Mistral 7B.
- Kaplan, J., et al. (2020). Scaling Laws for Neural Language Models.
- Katharopoulos, A., et al. (2020). Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. ICML.
- Lieber, O., et al. (2024). Jamba: A Hybrid Transformer-Mamba Language Model.
- Men, X., et al. (2024). ShortGPT: Layers in Large Language Models are More Redundant Than You Expect.
- Muennighoff, N., et al. (2023). Scaling Data-Constrained Language Models. NeurIPS.
- Press, O., Smith, N., & Lewis, M. (2022). Train Short, Test Long: Attention with Linear Biases Enables Input Length Generalization (ALiBi). ICLR.
- Sardana, N. & Frankle, J. (2023). Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws.
- Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need (MQA).
- Shazeer, N. (2020). GLU Variants Improve Transformer.
- Su, J., et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. Neurocomputing.
- Touvron, H., et al. (2023). LLaMA: Open and Efficient Foundation Language Models. ICML.
- Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS.
- Wang, H., et al. (2022). DeepNet: Scaling Transformers to 1000 Layers. (DeepNorm)
- Xiong, R., et al. (2020). On Layer Normalization in the Transformer Architecture. ICML.
- Yang, G., et al. (2022). Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (muP).
- Ye, Z., et al. (2024). Differential Transformer.
- Zhang, B. & Sennrich, R. (2019). Root Mean Square Layer Normalization. NeurIPS.

### VLM Architecture
- Alayrac, J.-B., et al. (2022). Flamingo: a Visual Language Model for Few-Shot Learning. NeurIPS.
- Cha, J., et al. (2024). Honeybee: Locality-Enhanced Projector for Multimodal LLM. CVPR.
- Chen, Z., et al. (2024). InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks. CVPR.
- Fang, Y., et al. (2023). EVA-CLIP: Improved Training Techniques for CLIP at Scale. ICML.
- Hu, E., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR.
- Jaegle, A., et al. (2021). Perceiver: General Perception with Iterative Attention. ICML.
- Li, J., et al. (2023). BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. ICML.
- Li, X. & Liang, P. (2021). Prefix-Tuning: Optimizing Continuous Prompts for Generation. ACL.
- Liu, H., et al. (2023). Visual Instruction Tuning (LLaVA). NeurIPS.
- Liu, H., et al. (2024b). LLaVA-NeXT: Improved Reasoning, OCR, and World Knowledge.
- McKinzie, B., et al. (2024). MM1: Methods, Analysis & Insights from Multimodal LLM Pre-training.
- Oquab, M., et al. (2023). DINOv2: Learning Robust Visual Features without Supervision.
- Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML.
- Tong, S., et al. (2024). Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs.
- Zhai, X., et al. (2023). Sigmoid Loss for Language Image Pre-Training (SigLIP). ICCV.

### Scaling Laws and Performance Prediction
- Caballero, E., et al. (2023). Broken Neural Scaling Laws. ICLR.
- Henighan, T., et al. (2020). Scaling Laws for Autoregressive Generative Modeling.
- Isik, B., et al. (2024). Scaling Laws for Downstream Task Performance of Large Language Models.
- Peng, B., et al. (2023). YaRN: Efficient Context Window Extension of Large Language Models.
- Ruan, Y., et al. (2024). Observational Scaling Laws.
- Schaeffer, R., Miranda, B., & Koyejo, S. (2024). Are Emergent Abilities of Large Language Models a Mirage? NeurIPS.
- Yu, D., et al. (2024). Skill-Mix: A Flexible and Expandable Family of Evaluations for AI Models.

### Efficiency and Architecture Optimization
- Devvrit, F., et al. (2023). MatFormer: Nested Transformer for Elastic Inference.
- Li, Y., et al. (2022b). EfficientFormer: Vision Transformers at MobileNet Speed. NeurIPS.
- Liu, Z., et al. (2022). A ConvNet for the 2020s (ConvNeXt). CVPR.
- Raposo, D., et al. (2024). Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models.
- Tuli, S., et al. (2022). FlexiBERT: Are Current Transformer Architectures too Homogeneous and Rigid?
- Wang, H., et al. (2021). SpAtten: Efficient Sparse Attention Architecture with Cascade Token and Head Pruning. HPCA.
- Wu, Z., et al. (2020). Lite Transformer with Long-Short Range Attention. ICLR.
- Xia, M., et al. (2023). Sheared LLaMA: Accelerating Language Model Pre-training via Structured Pruning. ICLR.
- Yuan, Y., et al. (2024). LLM-Viewer: A Tool for Analyzing and Visualizing Large Language Models.

### Compound AI Systems
- Zaharia, M., et al. (2024). The Shift from Models to Compound AI Systems.

### FORGE Theoretical Foundations
- Bachlechner, T., et al. (2021). ReZero is All You Need. UAI.
- Bickel, P.J. & Levina, E. (2008). Regularized Estimation of Large Covariance Matrices. Annals of Statistics.
- Chen, T., Goodfellow, I., & Shlens, J. (2016). Net2Net: Accelerating Learning via Knowledge Transfer. ICLR.
- Gilmer, J., et al. (2017). Neural Message Passing for Quantum Chemistry. ICML.
- Hu, W., et al. (2020). Open Graph Benchmark: Datasets for Machine Learning on Graphs. NeurIPS.
- Jaeger, H. (2014). Controlling Recurrent Neural Networks by Conceptors. Jacobs University.
- Rampasek, L., et al. (2022). Recipe for a General, Powerful, Scalable Graph Transformer (GPS). NeurIPS.
- Tikhonov, A.N. (1943). On the Stability of Inverse Problems. Doklady Akademii Nauk SSSR.
- Wiener, N. (1949). Extrapolation, Interpolation, and Smoothing of Stationary Time Series. MIT Press.

---

*This document was prepared as a research analysis for the FORGE project. It reflects the state of the field as of March 2026 and draws on the author's training knowledge through May 2025, supplemented by documented developments through early 2026.*
