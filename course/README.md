# GNN-NAS Foundations Course

## A Complete Guide to Understanding Graph Neural Networks for Neural Architecture Search

**Author**: Jose Santiago Echevarria
**Version**: 1.0
**Prerequisites**: Basic mathematics (algebra, calculus concepts), basic programming, basic algorithms

---

## Course Overview

This course provides a comprehensive foundation for understanding Graph Neural Network-based Neural Architecture Search (GNN-NAS). Starting from fundamental concepts, we build up to the cutting-edge techniques used in this project.

### Who Is This For?

- Computer science students wanting to understand modern ML research
- Software engineers transitioning to machine learning
- Researchers new to graph-based methods
- Anyone curious about automated machine learning

### What You'll Learn

By the end of this course, you will understand:

1. How graphs mathematically represent structures and relationships
2. How neural networks learn from data
3. How Graph Neural Networks process graph-structured data
4. How Neural Architecture Search automates ML model design
5. How topological features capture structural patterns
6. How spectral methods reveal hidden graph properties
7. How information theory quantifies knowledge and uncertainty
8. How all these concepts combine in state-of-the-art NAS systems

---

## Course Structure

### Part I: Foundations (Modules 1-3)
Build the mathematical and computational foundations.

| Module | Title | Topics |
|--------|-------|--------|
| 1 | Graph Theory Fundamentals | Vertices, edges, paths, DAGs, adjacency matrices |
| 2 | Linear Algebra for Graphs | Matrices, eigenvalues, Laplacians |
| 3 | Neural Networks Basics | Perceptrons, backpropagation, deep learning |

### Part II: Core Concepts (Modules 4-5)
Understand the main technologies.

| Module | Title | Topics |
|--------|-------|--------|
| 4 | Graph Neural Networks | Message passing, GCN, GAT, GIN |
| 5 | Neural Architecture Search | Search spaces, evaluation, optimization |

### Part III: Advanced Theory (Modules 6-8)
Master the theoretical innovations.

| Module | Title | Topics |
|--------|-------|--------|
| 6 | Topological Data Analysis | Homology, Betti numbers, persistence |
| 7 | Spectral Graph Theory | Laplacian spectrum, Fiedler value, Cheeger constant |
| 8 | Information Theory | Entropy, mutual information, information bottleneck |

### Part IV: Integration (Module 9)
Bring everything together.

| Module | Title | Topics |
|--------|-------|--------|
| 9 | Advanced Topics & Integration | NTK theory, ranking losses, UART framework |

---

## How to Use This Course

### Recommended Path

1. **Complete beginner**: Start from Module 1, proceed sequentially
2. **Know basic ML**: Start from Module 4
3. **Know GNNs**: Start from Module 5 or 6
4. **Reference use**: Jump to specific modules as needed

### Each Module Contains

- **Conceptual explanations** with intuitive examples
- **Mathematical formulations** with step-by-step derivations
- **Code examples** showing practical implementations
- **Exercises** to test your understanding
- **Connections** to the GNN-NAS project

### Time Estimate

| Part | Modules | Estimated Time |
|------|---------|----------------|
| Foundations | 1-3 | 6-8 hours |
| Core Concepts | 4-5 | 4-6 hours |
| Advanced Theory | 6-8 | 8-10 hours |
| Integration | 9 | 3-4 hours |
| **Total** | **1-9** | **21-28 hours** |

---

## Quick Reference: Key Concepts

### Symbols Used Throughout

| Symbol | Meaning |
|--------|---------|
| G = (V, E) | Graph with vertices V and edges E |
| A | Adjacency matrix |
| D | Degree matrix |
| L | Graph Laplacian (L = D - A) |
| λᵢ | Eigenvalue |
| h | Node feature/embedding |
| θ | Model parameters |
| ∇ | Gradient operator |

### Key Equations Preview

**Graph Laplacian**:
```
L = D - A
```

**GNN Message Passing**:
```
h_v^(k+1) = UPDATE(h_v^(k), AGGREGATE({h_u^(k) : u ∈ N(v)}))
```

**Betti Numbers**:
```
β₀ = connected components
β₁ = independent cycles
```

**Spectral Gap**:
```
γ = λₙ - λ₂
```

---

## Getting Started

Begin with [Module 1: Graph Theory Fundamentals](modules/01_graph_theory.md)

Or, if you prefer, browse the [Examples](examples/) directory for hands-on code.

---

## Project Connection

Throughout this course, we'll reference how each concept applies to the GNN-NAS project:

```
gnn-na-search/
├── gnn_nas/
│   ├── data/
│   │   ├── graph_converter.py      ← Module 1 concepts
│   │   └── advanced_features.py    ← Modules 6, 7, 8 concepts
│   ├── models/
│   │   ├── gin.py                  ← Module 4 concepts
│   │   └── multiscale_gin.py       ← Module 4, 9 concepts
│   └── training/
│       └── losses.py               ← Module 9 concepts
└── course/                         ← You are here!
```

---

*Let's begin the journey into Graph Neural Networks for Neural Architecture Search!*
