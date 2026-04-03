# Module 10: Putting It All Together

## The Complete FORGE Pipeline

Let's trace a complete prediction from raw architecture to performance score.

### Input: An Architecture

```
Node 0: input
Node 1: conv3x3
Node 2: conv1x1
Node 3: conv3x3
Node 4: maxpool
Node 5: conv3x3
Node 6: output

Edges: 0->1, 0->2, 1->3, 2->4, 3->5, 4->5, 5->6
```

### Step 1: Graph Construction

Convert to a PyTorch Geometric Data object with one-hot node features:
```python
x = [[1,0,0,0,0],   # input
     [0,0,1,0,0],   # conv3x3
     [0,1,0,0,0],   # conv1x1
     [0,0,1,0,0],   # conv3x3
     [0,0,0,1,0],   # maxpool
     [0,0,1,0,0],   # conv3x3
     [0,0,0,0,1]]   # output
edge_index = [[0,0,1,2,3,4,5], [1,2,3,4,5,5,6]]
```

### Step 2: Add Virtual Node

A new node (type 5 = "virtual") is added, connected bidirectionally to all 7 real nodes. This adds 14 edges and 1 node:
```python
# Node 7: virtual node, features = [0,0,0,0,0,1]
# New edges: 7->0, 7->1, ..., 7->6, 0->7, 1->7, ..., 6->7
```

Now every node is at most 2 hops from every other node (through the VN).

### Step 3: Input Projection

Each node's 6-dim one-hot feature is projected to 96 dimensions:
```python
h = LayerNorm(ReLU(Linear(6, 96)(x)))  # shape: [8, 96]
```

### Step 4: Forward AFOI Encoding (5 layers)

For each layer, for each edge (u -> v):
1. Compute message: `msg = W * h[u]`
2. Compute base gate: `g_base = sigmoid(linear(emb(op[v])))`
3. Compute pair residual: `g_res = tanh(MLP(emb(op[u]) || emb(op[v])))`
4. Compute conceptor: `c_k = sigma_k / (sigma_k + C*log(96)/n_train)` where C is learned per layer (init 10)
5. Final gate: `gate = clamp(g_base + c_k * g_res, 0, 1)`
6. Apply: `gated_msg = gate * msg`

Aggregate all gated messages at each node. Add residual from previous layer (for layers 2-5).

### Step 5: Reverse AFOI Encoding (5 layers)

Same as Step 4, but edges are reversed (6->5, 5->4, 5->3, etc.). The reverse stack has its own independent weights. This captures gradient flow direction.

### Step 6: Mean Pooling

Average all node representations (including VN) for each direction:
```python
fwd_graph = mean(fwd_h[0], fwd_h[1], ..., fwd_h[7])  # 96-dim
rev_graph = mean(rev_h[0], rev_h[1], ..., rev_h[7])  # 96-dim
```

### Step 7: Prediction

Concatenate forward and reverse representations, pass through MLP:
```python
combined = concat(fwd_graph, rev_graph)  # 192-dim
prediction = Linear(96, 1)(ReLU(LayerNorm(Linear(192, 96)(combined))))
```

Output: a single number (predicted accuracy, e.g., 0.923).

## The Evolutionary Model Comparison

Our experiments compare 9 models that tell the story of each design decision:

| # | Model | What it tests | ~Params |
|---|-------|---------------|---------|
| 1 | GCN | Spectral baseline (no gating) | 143K |
| 2 | GIN | Standard GNN (WL-equivalent) | 245K |
| 3 | GAT | Attention baseline | 144K |
| 4 | **GATES** | SOTA: post-agg, dst-only gating | 118K |
| 5 | **FOI-Predictor** | Our first: pair gating, bidirectional | 302K |
| 6 | FORGE (scalar) | + base/residual decomposition, scalar only | 334K |
| 7 | FORGE | + adaptive pair blending via Wiener/Tikhonov | 334K |
| 8 | **FORGE + VN** | + virtual node (full framework) | 335K |
| 9 | GATES + VN | Fair VN comparison on GATES | 118K |

The progression from model 1 to model 8 shows exactly what each design choice contributes.

## Training Details

All models are trained identically:
- **Optimizer:** Adam (lr=0.001, no weight decay)
- **LR schedule:** Cosine annealing (T_max=100)
- **Epochs:** 100 fixed (no early stopping)
- **Batch size:** Full-batch (all training samples per step)
- **Loss:** Hinge ranking loss with margin 0.1
- **Gradient clipping:** max_norm=1.0
- **Validation split:** None — all N training samples used for training
- **Seeds:** 50 per configuration for statistical significance

This matches the community standard (White et al., NeurIPS 2021; NASLib) and is applied uniformly to ALL models including GATES.

## What Makes This a System, Not Component Soup

Every piece has a clear, independent reason to exist:

1. **Pair gating** exists because operations account for ~63% of variance, and pair interactions are the next-order effect.
2. **Bidirectional encoding** exists because both data flow and gradient flow affect performance.
3. **Virtual node** exists because DAGs restrict information flow and small graphs benefit from global relay.
4. **Adaptive gate** exists because the optimal model complexity depends on data size, using closed-form Wiener/Tikhonov shrinkage with learned C applied to GNN gating for the first time.
5. **Net2Net init** exists as a safety guarantee: the model can never do worse than the simpler version.

Remove any piece and you lose something specific and measurable. Add anything beyond these and it doesn't help (we tested: post-agg gating, sink readout, divisive normalization — all redundant or harmful).

## Summary

The complete FORGE system:
```
Architecture DAG
  -> Add Virtual Node (global relay)
  -> Op-Only Features (5+1 dim one-hot)
  -> Input Projection (LayerNorm, not BatchNorm)
  -> 5 AFOI Layers (forward)
       Gate = base(dst) + conceptor(n) * residual(src, dst)
       Net2Net zero init on residual
       Additive inter-layer residual
  -> 5 AFOI Layers (reverse, independent weights)
  -> Mean Pooling (per direction)
  -> MLP Head (concat fwd+rev -> hidden -> prediction)
  -> Scalar performance prediction
```

**Next:** [Module 11 — Reading the Experiments](11_experiments_and_results.md)
