# Neural Architecture Search Using Graph Neural Networks

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Using Graph Neural Networks to predict neural architecture performance WITHOUT training them, enabling faster architecture search.**

## Overview

This repository implements a state-of-the-art approach to Neural Architecture Search (NAS) that combines Graph Neural Networks (GNNs) with AutoML. Traditional NAS requires training thousands of candidate architectures, which is computationally prohibitive. Our approach uses GNNs to learn a performance predictor that can estimate architecture performance in milliseconds instead of hours.

### Key Features

- **Multiple GNN Architectures**: GIN, GAT, GCN implementations for performance prediction
- **Research-Grade Code**: Clean, well-documented, modular design
- **Comprehensive Metrics**: Ranking correlations (Spearman, Kendall), top-k accuracy, NDCG
- **Advanced Search**: Evolutionary and random search algorithms
- **Rich Visualization**: TensorBoard integration, matplotlib plots
- **Modern Training**: Z-score normalization, weighted MSE loss

## Architecture

```
Neural Architecture → Graph Representation → GNN Predictor → Performance Score
                                                    ↓
                                              Architecture Search
```

### How It Works

1. **Graph Representation**: Neural network architectures are represented as directed acyclic graphs (DAGs) where nodes are operations (convolutions, pooling) and edges represent data flow.

2. **GNN Training**: A Graph Neural Network learns to predict architecture performance by training on NAS-Bench-101, a dataset of 423,624 architectures with known performance.

3. **Fast Prediction**: Once trained, the GNN can predict performance for any architecture in milliseconds, enabling efficient exploration of the search space.

4. **Architecture Search**: Use evolutionary algorithms or other search strategies to find high-performing architectures guided by GNN predictions.

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.0+ (for GPU support)

### Quick Start

```bash
# Clone repository
git clone https://github.com/josemsantiago/gnn-na-search.git
cd gnn-na-search

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

### Download NAS-Bench-101 Dataset

```bash
# Create data directory
mkdir -p data/raw

# Download NAS-Bench-101 (1.6 GB)
cd data/raw
wget https://storage.googleapis.com/nasbench/nasbench_only108.tfrecord
cd ../..
```

## Usage

### Training a GNN Predictor

```bash
# Train with default configuration (GIN model)
python scripts/train.py

# Train GAT model with custom parameters
python scripts/train.py model=gat training.epochs=200 training.batch_size=128

# Train on specific GPU
python scripts/train.py experiment.device=cuda:0
```

### Architecture Search

```bash
# Evolutionary search with trained model
python scripts/search.py \
    --checkpoint experiments/nasbench101/checkpoints/gin_predictor.pt \
    --search_method evolutionary \
    --num_generations 50 \
    --population_size 100

# Random search baseline
python scripts/search.py \
    --checkpoint experiments/nasbench101/checkpoints/gin_predictor.pt \
    --search_method random \
    --num_samples 1000
```

### Python API

```python
from gnn_nas import GINPredictor, Trainer
from gnn_nas.data import create_data_loaders
from gnn_nas.search import EvolutionarySearch, ArchitecturePredictor

# Load data
train_loader, val_loader, test_loader, metadata = create_data_loaders(
    data_path='data/raw/nasbench_only108.tfrecord',
    batch_size=64,
)

# Create and train model
model = GINPredictor(input_dim=14, hidden_dim=128, num_layers=5)
trainer = Trainer(model, train_loader, val_loader, test_loader)
history = trainer.train(num_epochs=100)

# Architecture search
predictor = ArchitecturePredictor(model)
searcher = EvolutionarySearch(predictor, population_size=100)
best_arch, best_ops, best_fitness, history = searcher.search()
```

## Project Structure

```
gnn-na-search/
├── gnn_nas/                    # Main package
│   ├── data/                   # Data loading and preprocessing
│   │   ├── dataset.py         # NAS-Bench-101 dataset
│   │   ├── graph_converter.py # Architecture → graph conversion
│   │   └── loader.py          # Data loader utilities
│   ├── models/                 # GNN architectures
│   │   ├── base.py            # Base model class
│   │   ├── gin.py             # Graph Isomorphism Network
│   │   ├── gat.py             # Graph Attention Network
│   │   └── gcn.py             # Graph Convolutional Network
│   ├── training/               # Training infrastructure
│   │   ├── trainer.py         # Training loop
│   │   ├── losses.py          # Loss functions (Weighted MSE, etc.)
│   │   └── metrics.py         # Evaluation metrics
│   ├── search/                 # Architecture search
│   │   ├── predictor.py       # Performance predictor
│   │   ├── evolutionary.py    # Evolutionary search
│   │   └── random_search.py   # Random search baseline
│   ├── evaluation/             # Visualization and analysis
│   │   └── visualize.py       # Plotting utilities
│   └── utils/                  # Utilities
│       ├── config.py          # Configuration management
│       ├── logging.py         # Logging setup
│       └── model_utils.py     # Model utilities
├── configs/                    # Configuration files
│   ├── config.yaml            # Main config
│   ├── model/                 # Model configs
│   ├── data/                  # Data configs
│   ├── training/              # Training configs
│   └── search/                # Search configs
├── scripts/                    # Executable scripts
│   ├── train.py               # Training script
│   ├── search.py              # Search script
│   └── validate_cross_benchmark.py  # Cross-benchmark validation
├── notebooks/                  # Jupyter notebooks
├── experiments/                # Experiment outputs (organized by benchmark)
│   └── nasbench101/           # NAS-Bench-101 experiments
│       ├── checkpoints/       # Trained model: gin_predictor.pt
│       ├── results/           # Validation results and metrics
│       └── search_results/    # Architecture search outputs
├── data/                       # Data directory
│   ├── raw/                   # Raw NAS-Bench-101 data
│   ├── processed/             # Processed graphs
│   └── cache/                 # Cache files
├── requirements.txt            # Dependencies
├── setup.py                   # Package setup
└── README.md                  # This file
```

## Model Architectures

### Graph Isomorphism Network (GIN)

GIN is provably the most expressive GNN for graph classification tasks. It implements the Weisfeiler-Lehman graph isomorphism test.

**Features:**
- Maximally expressive among message-passing GNNs
- Sum aggregation with learnable epsilon
- MLP for node feature transformation

**Reference:** Xu et al., "How Powerful are Graph Neural Networks?" (ICLR 2019)

### Graph Attention Network (GAT)

GAT uses attention mechanisms to learn adaptive edge weights, allowing the model to focus on important neighbors.

**Features:**
- Multi-head attention
- Adaptive edge importance
- Suitable for heterogeneous graphs

**Reference:** Veličković et al., "Graph Attention Networks" (ICLR 2018)

### Graph Convolutional Network (GCN)

GCN is a classic baseline using spectral graph convolutions.

**Features:**
- Simple and efficient
- Normalized adjacency matrix
- Good baseline performance

**Reference:** Kipf & Welling, "Semi-Supervised Classification with GCNs" (ICLR 2017)

## Configuration

The project uses Hydra for configuration management. All configurations are in `configs/`:

```yaml
# configs/config.yaml
experiment:
  name: gnn_nas_experiment
  seed: 42
  device: auto

model:
  name: gin
  architecture:
    num_layers: 5
    hidden_dim: 128
    dropout: 0.1

training:
  epochs: 200
  batch_size: 64
  optimizer:
    name: adam
    lr: 0.001
    weight_decay: 1e-5

data:
  split:
    train_ratio: 0.8
    val_ratio: 0.1
    test_ratio: 0.1
```

Override configurations via command line:

```bash
python scripts/train.py model=gat training.epochs=300 experiment.seed=123
```

## Evaluation Metrics

### Regression Metrics
- **MSE/RMSE**: Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination

### Ranking Correlations (Most Important for NAS)
- **Spearman's ρ**: Rank correlation coefficient
- **Kendall's τ**: Rank correlation with tie handling
- **Pearson's r**: Linear correlation

### Ranking Quality
- **Top-k Accuracy**: Percentage of true top-k in predicted top-k
- **NDCG**: Normalized Discounted Cumulative Gain
- **MRR**: Mean Reciprocal Rank

## Results

### Performance Metrics

The model is trained and evaluated on NAS-Bench-101 (423,624 architectures):

| Model | Parameters | Test Spearman ρ | Test Kendall τ | Test Pearson r | Status |
|-------|------------|-----------------|----------------|----------------|--------|
| GIN   | 245,894    | **0.9865**      | **0.9014**     | 0.7293         | Trained |
| GAT   | ~300K      | -               | -              | -              | Not trained |
| GCN   | ~200K      | -               | -              | -              | Not trained |

**Validated Training Results (GIN Model)**:
- **Test Spearman Correlation**: 0.9865
- **Test Kendall Tau**: 0.9014
- **Test Pearson Correlation**: 0.7293
- Training Time: ~5 hours on CPU (17,908 seconds)
- Dataset Split: 338,899 train / 42,362 val / 42,363 test

**Top-k Accuracy (Test Set)**:
| Metric | Accuracy |
|--------|----------|
| Top-0.1% | 28.57% |
| Top-0.5% | 49.29% |
| Top-1% | 57.68% |
| Top-5% | 77.67% |
| Top-10% | 87.25% |

**Note on Metrics**: Spearman and Kendall correlations measure rank ordering (most important for NAS), while Pearson measures linear correlation. The lower Pearson (0.73) vs Spearman (0.99) indicates the model excels at ranking architectures but the absolute prediction values have some non-linearity. This is acceptable for NAS where ranking matters more than exact values.

**Training Configuration**:
- Loss: Weighted MSE with exponential weighting on ground truth
- Normalization: Z-score (targets centered at 0 with unit variance)
- Optimizer: AdamW with learning rate 0.001 and weight decay 1e-4
- Early stopping: Patience of 15 epochs

### Speedup Analysis

| Method | Time per Architecture |
|--------|----------------------|
| Traditional NAS (full training) | ~1-2 hours (varies by hardware) |
| GNN-Based Prediction | ~milliseconds |

*Note: The practical speedup depends on predictor accuracy and the specific NAS application. The predictor eliminates the need to train candidate architectures but requires initial training on a benchmark dataset.*

## Advanced Features

### Custom Node Features

The graph converter creates rich node features:
- One-hot operation encoding
- Positional features (DAG depth)
- Degree features (in/out degree)
- Path-based features (paths from input/to output)

### Multiple Pooling Strategies

- **Global Mean Pooling**: Average node embeddings
- **Global Sum Pooling**: Sum node embeddings
- **Global Max Pooling**: Max pooling over nodes
- **Attention Pooling**: Learnable attention weights

### Evolutionary Search

- Tournament selection
- Uniform crossover
- Multiple mutation operators (operation change, edge add/remove)
- NAS-Bench-101 constraint validation

## Citation

If you use this code in your research, please cite:

```bibtex
@software{gnn_nas_2025,
  author = {Jose Santiago Echevarria},
  title = {Neural Architecture Search Using Graph Neural Networks},
  year = {2025},
  url = {https://github.com/josemsantiago/gnn-na-search}
}
```

### Related Papers

```bibtex
@inproceedings{ying2019nasbench,
  title={NAS-Bench-101: Towards Reproducible Neural Architecture Search},
  author={Ying, Chris and Klein, Aaron and Christiansen, Eric and Real, Esteban and Murphy, Kevin and Hutter, Frank},
  booktitle={International Conference on Machine Learning},
  year={2019}
}

@inproceedings{xu2018gin,
  title={How Powerful are Graph Neural Networks?},
  author={Xu, Keyulu and Hu, Weihua and Leskovec, Jure and Jegelka, Stefanie},
  booktitle={International Conference on Learning Representations},
  year={2019}
}
```

## License

This project is licensed under the MIT License.

## Acknowledgments

- NAS-Bench-101 dataset by Google Research
- PyTorch Geometric library
- Hydra configuration framework

---

**Author: Jose Santiago Echevarria**

**GNN-based performance prediction for Neural Architecture Search**
