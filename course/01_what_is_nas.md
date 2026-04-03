# Module 1: What is Neural Architecture Search?

## The Problem

Deep learning works extraordinarily well — but only when you pick the right architecture. A neural network for image classification might use convolutions, pooling layers, skip connections, and batch normalization. But how many layers? Which operations? In what order? Connected how?

For decades, these choices were made by human experts through intuition and trial-and-error. This is **neural architecture design**, and it's slow, expensive, and limited by human creativity.

**Neural Architecture Search (NAS)** automates this: instead of a human designing the network, an algorithm searches through thousands or millions of possible architectures to find the best one.

## Why It's Hard

Here's the catch: to know if an architecture is good, you normally have to **train it from scratch** — which takes hours or days on a GPU. If your search space has 400,000 possible architectures (like NAS-Bench-101), training them all would take centuries of GPU time.

This creates a search problem: how do you find the best architecture without training all of them?

## Three Approaches

### 1. Train Everything (Brute Force)
NAS-Bench-101 (Ying et al., 2019) actually did this — they trained all 423,624 architectures in their search space and published the results. This took millions of GPU hours. It created an invaluable benchmark, but it's a one-time effort that can't scale to larger search spaces.

### 2. Efficient Search (Smarter Exploration)
Methods like DARTS (Liu et al., 2019) use continuous relaxation to make the search differentiable. Instead of evaluating discrete architectures one at a time, you optimize a continuous mixture of operations using gradient descent. This is clever but still requires substantial compute.

### 3. Performance Prediction (Our Approach)
Instead of training architectures, **predict their performance** from their structure. Train a cheap model (a few seconds per prediction) on a small set of actually-trained architectures, then use it to rank the rest. This is what FORGE does.

## The Performance Prediction Pipeline

```
Step 1: Get labeled data
   Take a small random sample of architectures (say 1,000 out of 423,624)
   Actually train these 1,000 (expensive, but done once)
   Now you have: architecture -> accuracy pairs

Step 2: Train a predictor
   Feed architecture structures to a graph neural network
   The GNN learns: "architectures with this structure tend to perform well"
   Training takes minutes, not months

Step 3: Predict the rest
   Score all 423,624 architectures in seconds
   Pick the top-ranked ones for actual training
   Only train 10-50 architectures instead of 423,624
```

## What Makes a Good Predictor?

We don't need the predictor to get the exact accuracy right. We need it to **rank** architectures correctly: if architecture A is better than B, the predictor should score A higher than B.

The metric we use is **Kendall's tau (KT)**, which measures how well two rankings agree:
- KT = 1.0: perfect agreement (predictor ranks everything correctly)
- KT = 0.0: random (predictor is no better than guessing)
- KT = -1.0: perfectly reversed (predictor ranks everything backwards)

State-of-the-art predictors achieve KT around 0.70-0.71 on NAS-Bench-101 with 2,000 labeled architectures. Our FORGE achieves this.

## Why Architecture Structure Matters

Consider two architectures:

**Architecture A:**
```
input -> conv3x3 -> conv3x3 -> conv3x3 -> output
```

**Architecture B:**
```
input -> conv3x3 -> maxpool -> conv1x1 -> output
         \--> skip connection to output ---/
```

Architecture B has a skip connection, uses diverse operations, and likely performs better. The **structure** — which operations are used and how they connect — determines performance. This is why we use graph neural networks: they can directly process the topology and operations of an architecture.

## Our Benchmarks

We evaluate FORGE on four public NAS benchmarks:

**NAS-Bench-101** (our primary testbed): 423,624 neural architectures, each fully trained on CIFAR-10. Each architecture is a small cell (subgraph) with:
- 2 to 7 nodes
- 5 operation types: input, conv1x1, conv3x3, maxpool3x3, output
- Variable connectivity (directed acyclic graph)

Every architecture has a known test accuracy, so we can measure exactly how well our predictor ranks them.

**NAS-Bench-201:** 15,625 architectures with fixed topology (4 nodes, 6 edges), operations on edges, evaluated on CIFAR-10, CIFAR-100, and ImageNet-16-120.

**NAS-Bench-301:** DARTS-style continuous search space with 8 operation types and surrogate performance labels.

**TransNAS-Bench-101:** Same architectures evaluated across 7 different tasks (classification, autoencoding, segmentation, etc.), enabling cross-task transfer analysis.

## Summary

| Concept | What It Means |
|---------|---------------|
| NAS | Automating neural network design |
| Performance prediction | Cheap ranking of architectures by structure |
| Kendall's tau | How well the predictor's ranking matches reality |
| Benchmarks | NB-101, NB-201, NB-301, TransNAS (4 benchmarks) |
| Our goal | High KT from few labeled architectures |

**Next:** [Module 2 — Graphs and Why They Matter](02_graphs_everywhere.md)
