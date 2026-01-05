# Module 3: Neural Networks Basics

## Learning Objectives

By the end of this module, you will be able to:
- Understand what a neural network is and how it learns
- Implement a perceptron from scratch
- Explain backpropagation intuitively
- Build simple neural networks with PyTorch
- Understand key concepts: layers, activations, loss functions, optimizers

---

## 3.1 From Linear Models to Neural Networks

### The Limitation of Linear Models

A linear model makes predictions using a weighted sum:

```
y = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

**Problem**: Many real-world relationships are non-linear!

```
Example: XOR Problem

Input      Output
(0, 0)  →    0
(0, 1)  →    1
(1, 0)  →    1
(1, 1)  →    0

No single line can separate 0s from 1s!
```

### The Solution: Composition + Non-linearity

Neural networks solve this by:
1. **Stacking layers** (composition)
2. **Adding non-linear functions** (activations)

```
Input → Linear → Non-linear → Linear → Non-linear → Output
        (weights)  (activation)  (weights)  (activation)
```

---

## 3.2 The Perceptron

### Biological Inspiration

A neuron receives signals, processes them, and fires if the combined signal exceeds a threshold:

```
                  ┌─────────┐
Input 1 ─────w₁──→│         │
                  │  Σwᵢxᵢ  │──→ Activation ──→ Output
Input 2 ─────w₂──→│   + b   │
                  └─────────┘
```

### Mathematical Definition

A perceptron computes:

```
output = activation(w₁x₁ + w₂x₂ + ... + wₙxₙ + b)
       = activation(w · x + b)
```

### Python Implementation

```python
import numpy as np

class Perceptron:
    """Single perceptron (artificial neuron)."""

    def __init__(self, n_inputs):
        # Initialize weights randomly
        self.weights = np.random.randn(n_inputs) * 0.01
        self.bias = 0.0

    def forward(self, x):
        """Compute output for input x."""
        # Weighted sum
        z = np.dot(self.weights, x) + self.bias
        # Activation (step function)
        return 1 if z > 0 else 0

    def train(self, x, target, learning_rate=0.1):
        """Update weights based on prediction error."""
        prediction = self.forward(x)
        error = target - prediction

        # Update rule
        self.weights += learning_rate * error * x
        self.bias += learning_rate * error

# Example: Learning AND gate
perceptron = Perceptron(2)
training_data = [
    (np.array([0, 0]), 0),
    (np.array([0, 1]), 0),
    (np.array([1, 0]), 0),
    (np.array([1, 1]), 1),
]

# Train for 100 epochs
for epoch in range(100):
    for x, target in training_data:
        perceptron.train(x, target)

# Test
for x, target in training_data:
    print(f"{x} → {perceptron.forward(x)} (expected {target})")
```

---

## 3.3 Activation Functions

### Why Activations?

Without activations, stacking linear layers gives... another linear layer:

```
f(g(x)) = (W₂)(W₁x + b₁) + b₂ = W₂W₁x + W₂b₁ + b₂ = Wx + b
```

Activations introduce non-linearity, enabling learning complex patterns.

### Common Activation Functions

#### 1. Sigmoid

```
σ(z) = 1 / (1 + e^(-z))
```

- **Range**: (0, 1)
- **Use**: Binary classification output
- **Problem**: Vanishing gradients for large |z|

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Plot
z = np.linspace(-5, 5, 100)
plt.plot(z, sigmoid(z))
plt.title("Sigmoid")
```

#### 2. ReLU (Rectified Linear Unit)

```
ReLU(z) = max(0, z)
```

- **Range**: [0, ∞)
- **Use**: Hidden layers (most common)
- **Advantage**: Fast, avoids vanishing gradient
- **Problem**: "Dead neurons" (output always 0)

```python
def relu(z):
    return np.maximum(0, z)
```

#### 3. Tanh

```
tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))
```

- **Range**: (-1, 1)
- **Use**: Hidden layers, zero-centered
- **Problem**: Vanishing gradients at extremes

```python
def tanh(z):
    return np.tanh(z)
```

#### 4. Softmax

For multi-class classification, converts logits to probabilities:

```
softmax(zᵢ) = e^zᵢ / Σⱼ e^zⱼ
```

- **Range**: (0, 1) for each element
- **Property**: Outputs sum to 1

```python
def softmax(z):
    exp_z = np.exp(z - np.max(z))  # Numerical stability
    return exp_z / exp_z.sum()

# Example
logits = np.array([2.0, 1.0, 0.1])
probs = softmax(logits)
print(probs)  # [0.659, 0.242, 0.099], sums to 1
```

### Visual Comparison

```
Sigmoid:              ReLU:                 Tanh:
    1 ─────────           /                 1 ─────────
   /                     /                  /
  │                     /                  /
  │              ──────+                  0
  │                    0                  /
   \                                     /
    0 ─────────                    -1 ─────────
```

---

## 3.4 Multi-Layer Networks

### Architecture

```
Input Layer      Hidden Layer(s)      Output Layer
    ○                 ○                    ○
    ○─────────────────○────────────────────○
    ○                 ○                    ○
    ○                 ○

   [x₁]              [h₁]                 [y]
   [x₂]      W₁      [h₂]       W₂
   [x₃]  ────────→   [h₃]   ────────→
   [x₄]              [h₄]
```

### Forward Pass

For a 2-layer network:

```
Layer 1: h = activation(W₁x + b₁)
Layer 2: y = activation(W₂h + b₂)
```

### Python Implementation

```python
import numpy as np

class TwoLayerNetwork:
    """Simple 2-layer neural network."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        # Xavier initialization
        self.W1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2/input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2/hidden_dim)
        self.b2 = np.zeros(output_dim)

    def forward(self, x):
        """Forward pass through the network."""
        # Layer 1
        self.z1 = self.W1 @ x + self.b1
        self.h = np.maximum(0, self.z1)  # ReLU

        # Layer 2
        self.z2 = self.W2 @ self.h + self.b2
        self.y = 1 / (1 + np.exp(-self.z2))  # Sigmoid

        return self.y

# Create network
net = TwoLayerNetwork(input_dim=4, hidden_dim=8, output_dim=1)

# Forward pass
x = np.random.randn(4)
output = net.forward(x)
print(f"Output: {output}")
```

---

## 3.5 Loss Functions

### What is a Loss Function?

A loss function measures how wrong our predictions are:

```
Loss = f(prediction, target)
```

**Goal**: Minimize the loss by adjusting weights.

### Common Loss Functions

#### 1. Mean Squared Error (MSE)

For regression:

```
MSE = (1/n) Σ (yᵢ - ŷᵢ)²
```

```python
def mse_loss(predictions, targets):
    return np.mean((predictions - targets) ** 2)

# Example
preds = np.array([2.5, 0.0, 2.1])
targets = np.array([3.0, -0.5, 2.0])
print(f"MSE: {mse_loss(preds, targets):.4f}")  # 0.1433
```

#### 2. Binary Cross-Entropy

For binary classification:

```
BCE = -(1/n) Σ [yᵢ log(ŷᵢ) + (1-yᵢ) log(1-ŷᵢ)]
```

```python
def binary_cross_entropy(predictions, targets, eps=1e-7):
    # Clip for numerical stability
    preds = np.clip(predictions, eps, 1 - eps)
    return -np.mean(targets * np.log(preds) + (1 - targets) * np.log(1 - preds))
```

#### 3. Cross-Entropy (Multi-class)

```
CE = -Σ yᵢ log(ŷᵢ)
```

For one-hot encoded targets, simplifies to:

```
CE = -log(ŷ_correct_class)
```

```python
def cross_entropy(predictions, target_class):
    return -np.log(predictions[target_class] + 1e-7)

# Example
probs = np.array([0.1, 0.7, 0.2])  # Predicted probabilities
target = 1  # Correct class
print(f"CE Loss: {cross_entropy(probs, target):.4f}")  # 0.3567
```

### Loss Landscape Intuition

```
Loss
  │
  │    ╱╲
  │   ╱  ╲    ╱╲
  │  ╱    ╲  ╱  ╲
  │ ╱      ╲╱    ╲
  │╱                ╲____← Global minimum (goal)
  └─────────────────────── Weights
```

---

## 3.6 Backpropagation

### The Key Insight

To minimize loss, we need gradients: ∂Loss/∂weight

**Chain rule** lets us compute these efficiently:

```
∂Loss/∂w = ∂Loss/∂y × ∂y/∂z × ∂z/∂w
```

### Visual Explanation

```
Forward:  x ──→ z=wx+b ──→ y=σ(z) ──→ Loss

Backward: x ←── ∂L/∂w ←── ∂L/∂z ←── ∂L/∂y ←── Loss
          ∂z/∂w        ∂y/∂z        ∂L/∂y
```

### Step-by-Step Example

For a single neuron with sigmoid activation:

```
Forward:
z = wx + b
y = σ(z) = 1/(1 + e^(-z))
L = (y - t)² (MSE loss with target t)

Backward (applying chain rule):
∂L/∂y = 2(y - t)
∂y/∂z = σ(z)(1 - σ(z)) = y(1-y)
∂z/∂w = x
∂z/∂b = 1

∂L/∂w = ∂L/∂y × ∂y/∂z × ∂z/∂w = 2(y-t) × y(1-y) × x
∂L/∂b = ∂L/∂y × ∂y/∂z × ∂z/∂b = 2(y-t) × y(1-y) × 1
```

### Python Implementation

```python
class NeuronWithBackprop:
    """Single neuron with backpropagation."""

    def __init__(self):
        self.w = np.random.randn()
        self.b = 0.0

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def forward(self, x):
        self.x = x
        self.z = self.w * x + self.b
        self.y = self.sigmoid(self.z)
        return self.y

    def backward(self, target):
        # Gradient of loss w.r.t. output
        dL_dy = 2 * (self.y - target)

        # Gradient of sigmoid
        dy_dz = self.y * (1 - self.y)

        # Chain rule
        dL_dz = dL_dy * dy_dz

        # Gradients w.r.t. parameters
        dL_dw = dL_dz * self.x
        dL_db = dL_dz

        return dL_dw, dL_db

    def update(self, dL_dw, dL_db, lr=0.1):
        self.w -= lr * dL_dw
        self.b -= lr * dL_db

# Training example
neuron = NeuronWithBackprop()

for epoch in range(1000):
    x, target = 1.0, 1.0

    # Forward
    output = neuron.forward(x)
    loss = (output - target) ** 2

    # Backward
    dw, db = neuron.backward(target)

    # Update
    neuron.update(dw, db)

print(f"Final output: {neuron.forward(1.0):.4f}")  # Should be close to 1.0
```

---

## 3.7 Gradient Descent Optimizers

### Basic Gradient Descent

Update rule:
```
θ = θ - α × ∂L/∂θ
```

Where α is the learning rate.

**Problem**: Can be slow, gets stuck in local minima.

### Stochastic Gradient Descent (SGD)

Use random mini-batches instead of full dataset:

```python
def sgd_update(params, grads, lr=0.01):
    for param, grad in zip(params, grads):
        param -= lr * grad
```

### SGD with Momentum

Add "velocity" to escape local minima:

```
v = β × v - α × ∂L/∂θ
θ = θ + v
```

```python
class SGDMomentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = {}

    def update(self, params, grads):
        for i, (param, grad) in enumerate(zip(params, grads)):
            if i not in self.velocity:
                self.velocity[i] = np.zeros_like(param)

            self.velocity[i] = self.momentum * self.velocity[i] - self.lr * grad
            param += self.velocity[i]
```

### Adam (Adaptive Moment Estimation)

Combines momentum with adaptive learning rates:

```python
class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}  # First moment
        self.v = {}  # Second moment
        self.t = 0   # Time step

    def update(self, params, grads):
        self.t += 1
        for i, (param, grad) in enumerate(zip(params, grads)):
            if i not in self.m:
                self.m[i] = np.zeros_like(param)
                self.v[i] = np.zeros_like(param)

            # Update moments
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad ** 2)

            # Bias correction
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # Update parameters
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
```

---

## 3.8 Building Networks with PyTorch

### PyTorch Basics

```python
import torch
import torch.nn as nn

# Tensors (like numpy arrays, but with GPU support and autograd)
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])
z = x + y
print(z)  # tensor([5., 7., 9.])

# Automatic differentiation
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2 + 3 * x + 1  # y = x² + 3x + 1
y.backward()            # Compute gradients
print(x.grad)           # tensor([7.]) because dy/dx = 2x + 3 = 7 at x=2
```

### Building a Neural Network

```python
import torch
import torch.nn as nn
import torch.optim as optim

class SimpleNet(nn.Module):
    """Simple feedforward neural network."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x

# Create model
model = SimpleNet(input_dim=10, hidden_dim=32, output_dim=1)

# Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(100):
    # Sample data
    x = torch.randn(32, 10)  # Batch of 32, 10 features
    y = torch.randn(32, 1)   # Targets

    # Forward pass
    predictions = model(x)
    loss = criterion(predictions, y)

    # Backward pass
    optimizer.zero_grad()  # Clear old gradients
    loss.backward()        # Compute gradients
    optimizer.step()       # Update weights

    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
```

### Using nn.Sequential

For simple architectures:

```python
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

# Works the same way
x = torch.randn(8, 10)
output = model(x)
print(output.shape)  # torch.Size([8, 1])
```

---

## 3.9 Important Training Concepts

### Batch Size

- **Batch**: Subset of training data processed together
- **Smaller batches**: More noise, better generalization
- **Larger batches**: More stable, faster (with GPU)

```python
# DataLoader handles batching
from torch.utils.data import DataLoader, TensorDataset

X = torch.randn(1000, 10)
y = torch.randn(1000, 1)

dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

for batch_x, batch_y in dataloader:
    # Process batch
    pass
```

### Epochs

One epoch = one pass through entire training dataset

```python
num_epochs = 100

for epoch in range(num_epochs):
    for batch_x, batch_y in dataloader:
        # Training step
        pass
    print(f"Completed epoch {epoch + 1}")
```

### Regularization

Prevents overfitting (memorizing training data).

#### Dropout

Randomly "drops" neurons during training:

```python
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Dropout(p=0.5),  # Drop 50% of neurons
    nn.Linear(64, 1)
)

# During training: dropout active
model.train()
output1 = model(x)

# During evaluation: dropout disabled
model.eval()
output2 = model(x)
```

#### Weight Decay (L2 Regularization)

Penalizes large weights:

```python
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
```

### Learning Rate Scheduling

Decrease learning rate over time:

```python
from torch.optim.lr_scheduler import StepLR

scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

for epoch in range(100):
    train_one_epoch()
    scheduler.step()  # Reduce LR every 30 epochs
```

---

## 3.10 Connection to GNN-NAS Project

### Where These Concepts Appear

In `gnn_nas/models/multiscale_gin.py`:

```python
class MultiScaleGIN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()

        # Multiple GNN layers (like hidden layers)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            self.convs.append(GINConv(
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU()
                )
            ))

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Final prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
```

In `gnn_nas/training/losses.py`:

```python
class UnifiedNASLoss(nn.Module):
    """Combines multiple loss functions."""

    def __init__(self, mse_weight=0.3, ranking_weight=0.3, ...):
        # MSE for regression accuracy
        self.mse = nn.MSELoss()

        # Ranking losses for architecture ordering
        self.listmle = ListMLELoss()
        self.pairwise = PairwiseRankingLoss()
        self.ndcg = ApproxNDCGLoss()
```

### Why These Matter for GNN-NAS

| Concept | Application in GNN-NAS |
|---------|----------------------|
| Deep networks | Multi-layer GINs for expressive graph representations |
| Dropout | Uncertainty estimation via MC Dropout |
| Loss functions | Custom ranking losses for NAS |
| Adam optimizer | Training the performance predictor |
| Backpropagation | Learning from architecture-accuracy pairs |

---

## 3.11 Summary

### Key Concepts

| Concept | Description |
|---------|-------------|
| Perceptron | Single neuron: weighted sum + activation |
| Activation | Non-linear function (ReLU, sigmoid, etc.) |
| Loss function | Measures prediction error |
| Backpropagation | Computes gradients via chain rule |
| Gradient descent | Updates weights to minimize loss |
| Regularization | Prevents overfitting (dropout, weight decay) |

### Key Formulas

| Formula | Name | Use |
|---------|------|-----|
| y = σ(Wx + b) | Layer computation | Forward pass |
| ∂L/∂w = ∂L/∂y × ∂y/∂w | Chain rule | Backpropagation |
| w = w - α∇L | Gradient descent | Weight update |
| MSE = (1/n)Σ(y-ŷ)² | Mean Squared Error | Regression loss |

---

## Exercises

### Exercise 3.1: Manual Backprop
For f(x) = (2x + 1)², compute df/dx using the chain rule.

### Exercise 3.2: Build a Classifier
Using PyTorch, build a network that classifies points as inside or outside a circle.

### Exercise 3.3: Compare Optimizers
Train the same network with SGD, SGD+Momentum, and Adam. Plot the loss curves.

### Exercise 3.4: Regularization Effect
Train a network on small data with and without dropout. Compare train/test accuracy.

---

## Next Module

[Module 4: Graph Neural Networks →](04_graph_neural_networks.md)

Now that we understand neural networks, we'll see how to apply them to graph-structured data!
