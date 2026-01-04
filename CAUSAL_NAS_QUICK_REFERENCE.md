# Causal NAS Quick Reference Guide

**Quick lookup for causal inference concepts in Neural Architecture Search**

---

## Causal Frameworks at a Glance

| Framework | What It Does | When to Use | Difficulty |
|-----------|-------------|-------------|-----------|
| **NOTEARS** | Discovers causal DAG from data | Unknown causal relationships | Medium |
| **CASTLE** | Jointly learns neural network + causal graph | Want regularization + discovery | Medium |
| **CARL** | Separates causal from spurious features | Need interpretability + generalization | Medium |
| **IRM** | Learns invariant representations | Multiple environments/datasets | High |
| **Do-Calculus** | Answers interventional queries | "What if we change X?" | High |
| **SCM** | Full generative causal model | Need all 3 levels of causality | Very High |
| **Counterfactuals** | "What would have happened?" | Architecture comparisons | High |
| **IV Regression** | Handles hidden confounders | Confounded benchmarks | High |

---

## Pearl's Three-Level Causal Hierarchy

### Level 1: Association (Seeing)
**Question**: What is?
```
P(accuracy | depth=10)
"What's the accuracy of 10-layer networks?"
```
**Method**: Standard machine learning, correlation
**Your current GNN predictor**: HERE ✓

---

### Level 2: Intervention (Doing)
**Question**: What if?
```
P(accuracy | do(depth=10))
"What if we SET depth to 10?"
```
**Method**: Do-calculus, backdoor/frontdoor adjustment, RCTs
**Requires**: Causal graph, adjustment sets

---

### Level 3: Counterfactuals (Imagining)
**Question**: What would have been?
```
P(accuracy_depth=10 | depth=5, accuracy=0.94)
"Given 94% accuracy with depth 5, what if it had been depth 10?"
```
**Method**: SCM, twin networks, abduction-action-prediction
**Requires**: Full structural causal model

---

## Quick Decision Tree

```
START: What's your goal?
│
├─ "Discover which features causally affect performance"
│  └─→ Use NOTEARS or CASTLE (Causal Discovery)
│
├─ "Improve generalization to new datasets"
│  └─→ Use IRM or CARL (Invariant Learning)
│
├─ "Answer 'what if' questions about architectures"
│  └─→ Use Do-Calculus + Backdoor Adjustment
│
├─ "Compare architectures that don't exist"
│  └─→ Use Counterfactual Reasoning (SCM)
│
├─ "Handle confounded benchmark data"
│  └─→ Use Instrumental Variables (IV)
│
└─ "Full causal understanding of architectures"
   └─→ Build complete SCM (Advanced)
```

---

## Key Causal Concepts (30-second explanations)

### Confounding
```
Hidden variable affects both treatment and outcome

Dataset Difficulty (hidden)
    ↓              ↓
Depth → Accuracy

Result: Correlation between depth and accuracy is BIASED
```

### Backdoor Criterion
```
Block confounding paths by conditioning

Adjust for: All common causes of treatment and outcome
Formula: P(Y|do(X)) = Σ_Z P(Y|X,Z)·P(Z)
```

### Frontdoor Criterion
```
Use mediator when can't measure confounders

X → [M] → Y  (M = observable mediator)
   ↑     ↑
   └─ U ─┘  (U = hidden confounder)

Can still estimate causal effect through M!
```

### Instrumental Variable
```
Variable that affects treatment but not outcome (except through treatment)

Z (instrument) → X (treatment) → Y (outcome)
                 ↑               ↑
                 └──── U ────────┘ (confounder)

Z must be independent of U
```

### Structural Causal Model (SCM)
```
Complete causal description:
1. Causal graph (DAG)
2. Structural equations (mechanisms)
3. Noise distributions

Enables answering ALL causal queries
```

---

## Common Pitfalls

### Pitfall 1: Confusing Correlation with Causation
```
❌ "Skip connections correlate with high accuracy"
    → Might be confounded by network depth

✓ "Skip connections CAUSE improved gradient flow"
   → Use do-calculus to verify
```

### Pitfall 2: Invalid Instrumental Variables
```
❌ Using weak or invalid instruments
    → Can AMPLIFY bias instead of reducing it

✓ Test instrument validity:
   - Relevance: F-statistic > 10
   - Exclusion: Domain knowledge
   - Exogeneity: Sensitivity analysis
```

### Pitfall 3: Ignoring Selection Bias
```
❌ "NAS-Bench-101 is representative of all architectures"
    → It's a selected sample!

✓ Account for selection:
   - Model selection mechanism
   - Use weighting or IV methods
```

### Pitfall 4: Over-interpreting Causal Graphs
```
❌ "This edge means A causes B"
    → Graph shows associations under assumptions

✓ "Under assumptions X, Y, Z, this graph implies A→B"
   - Always state assumptions
   - Test with refutations
```

---

## Estimation Methods Quick Reference

### For Causal Discovery
```python
# NOTEARS (Continuous Optimization)
from notears import notears_linear
W = notears_linear(X, lambda1=0.1)

# PC Algorithm (Constraint-based)
from cdt.causality.graph import PC
pc = PC()
graph = pc.predict(data)

# GES (Score-based)
from cdt.causality.graph import GES
ges = GES()
graph = ges.predict(data)
```

### For Causal Effect Estimation
```python
# DoWhy (Backdoor Adjustment)
import dowhy
model = CausalModel(data, treatment, outcome, graph)
estimand = model.identify_effect()
estimate = model.estimate_effect(estimand,
                                 method_name="backdoor.linear_regression")

# EconML (Meta-learners)
from econml.metalearners import TLearner
model = TLearner(models=RandomForestRegressor())
model.fit(Y, T, X)
effect = model.effect(X_test)
```

### For Counterfactuals
```python
# Twin Networks
def counterfactual(scm, observed, intervention):
    # 1. Abduction: infer noise
    noise = scm.infer_noise(observed)

    # 2. Action: apply intervention
    intervened = {**observed, **intervention}

    # 3. Prediction: forward with intervened values + original noise
    return scm.forward(intervened, noise)
```

---

## Diagnostics and Validation

### Check 1: Causal Graph Validity
```python
# Test with refutations
refutation = model.refute_estimate(estimand, estimate,
                                   method_name="random_common_cause")

# Should NOT find significant effect
```

### Check 2: Instrument Strength
```python
# F-statistic for first stage
from scipy import stats
F_stat = (RSS_restricted - RSS_unrestricted) / RSS_unrestricted * df

# Rule of thumb: F > 10 for strong instrument
```

### Check 3: Invariance
```python
# Test if representation is invariant across environments
for env in environments:
    pred_env = model(X[env])
    loss_env = loss_fn(pred_env, Y[env])

    # Gradient should be close to zero (already optimal)
    grad = autograd.grad(loss_env, classifier.parameters())
    invariance_penalty += sum(g.pow(2).sum() for g in grad)

# Low penalty = good invariance
```

### Check 4: Conditional Independence
```python
# Test if X ⊥ Y | Z (for backdoor criterion)
from scipy.stats import chi2_contingency

contingency = pd.crosstab(data['X'], data['Y'], data['Z'])
stat, p_value, dof, expected = chi2_contingency(contingency)

# High p-value (>0.05) = conditional independence holds
```

---

## Code Snippets

### Minimal Causal Discovery
```python
import pandas as pd
from causalnex.structure import notears

# Load architecture-performance data
df = pd.read_csv('arch_performance.csv')

# Discover causal graph
graph = notears.from_pandas(df, max_iter=100)

# Visualize
from causalnex.plots import plot_structure
plot_structure(graph)
```

### Minimal Causal Effect Estimation
```python
import dowhy

# Create causal model
model = dowhy.CausalModel(
    data=df,
    treatment='skip_connections',
    outcome='accuracy',
    common_causes=['depth', 'width']
)

# Estimate effect
estimand = model.identify_effect()
estimate = model.estimate_effect(estimand)

print(f"Effect: {estimate.value:.4f}")
```

### Minimal Counterfactual
```python
# Given: architecture achieved 94% with depth=5
# Question: What if depth had been 10?

# Simple approach (assumes linear model)
baseline_acc = 0.94
baseline_depth = 5
counterfactual_depth = 10

# Estimate from causal model
depth_effect = 0.01  # per layer (from causal estimation)
counterfactual_acc = baseline_acc + (counterfactual_depth - baseline_depth) * depth_effect

print(f"Counterfactual accuracy: {counterfactual_acc:.2%}")
```

---

## Recommended Reading Order

1. **Start**: Pearl's "The Book of Why" (popular science)
2. **Foundation**: Hernán & Robins "Causal Inference" (free online)
3. **Advanced**: Pearl "Causality" (technical)
4. **Practical**: "Causal Inference for The Brave and True" (Python examples)
5. **State-of-art**: Recent papers on causal machine learning

---

## When to Use Each Approach

### Use Causal Discovery When:
- Don't know causal relationships
- Have lots of data (>1000 samples)
- Want to generate hypotheses
- Need interpretability

### Use Do-Calculus When:
- Know causal graph
- Want to answer "what if" questions
- Have interventional or observational data
- Need precise effect estimates

### Use Counterfactuals When:
- Need to compare architectures
- Want retrospective analysis
- Have full SCM
- Need individual-level predictions

### Use Instrumental Variables When:
- Have unmeasured confounders
- Can find valid instrument
- Have enough data (IV needs larger samples)
- Care about unbiased estimates

### Use Invariant Learning When:
- Have multiple environments/datasets
- Want out-of-distribution generalization
- Can define meaningful environments
- Prioritize robustness

---

## Integration with Your GNN-NAS Project

### Current Status
```
Architecture → Graph → GNN → Performance Prediction
                        ↓
                  Correlational
```

### Add Causal Layer
```
Architecture → Graph → GNN → [Causal Module] → Causal Prediction + Explanation
                        ↓           ↓
                  Correlational  Causal
```

### Minimal Addition (1-2 weeks)
1. Extract causal variables from NAS-Bench-101
2. Run NOTEARS to discover causal graph
3. Visualize and interpret findings
4. → Workshop paper or appendix

### Medium Addition (1-2 months)
1. Implement CARL-style feature disentanglement
2. Train with IRM-style invariance penalty
3. Evaluate on out-of-distribution search spaces
4. → Conference paper

### Full Integration (3-6 months)
1. Build complete SCM for architectures
2. Implement counterfactual search algorithm
3. Create causal explanation module
4. → Top-tier conference paper

---

## Resources

### Software
- **DoWhy**: https://github.com/py-why/dowhy
- **CausalNex**: https://causalnex.readthedocs.io
- **EconML**: https://econml.azurewebsites.net
- **Causal Discovery Toolbox**: https://github.com/FenTechSolutions/CausalDiscoveryToolbox

### Courses
- **Brady Neal's Course**: https://www.bradyneal.com/causal-inference-course
- **Stanford CS234**: https://web.stanford.edu/class/cs234/

### Books (Free)
- **Causal Inference Book**: https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/
- **Causal Inference for The Brave**: https://matheusfacure.github.io/python-causality-handbook/

### Papers
- See full reference list in main research document

---

**Quick Reference Version 1.0**
**Last Updated**: 2026-01-04
