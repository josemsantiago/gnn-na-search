"""
GNN-NAS Constants and Configuration Defaults.

This module provides a single source of truth for all constants used throughout
the GNN-NAS codebase. Centralizing these values ensures consistency, makes
experimentation easier, and improves code maintainability.

Author: Jose Santiago Echevarria
"""

from typing import Dict, List, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum, auto


# =============================================================================
# NAS-Bench-101 Constants
# =============================================================================

class NASBench101:
    """Constants specific to NAS-Bench-101 benchmark."""

    # Operation vocabulary (order matters for encoding)
    OPERATIONS: List[str] = [
        'input',
        'conv1x1-bn-relu',
        'conv3x3-bn-relu',
        'maxpool3x3',
        'output'
    ]

    # Number of unique operations
    NUM_OPERATIONS: int = len(OPERATIONS)

    # Operation to index mapping
    OP_TO_IDX: Dict[str, int] = {op: idx for idx, op in enumerate(OPERATIONS)}

    # Index to operation mapping
    IDX_TO_OP: Dict[int, str] = {idx: op for idx, op in enumerate(OPERATIONS)}

    # Architecture constraints
    MAX_NODES: int = 7  # Maximum nodes in a cell (including input/output)
    MIN_NODES: int = 2  # Minimum nodes (input + output)
    MAX_EDGES: int = 9  # Maximum edges allowed

    # Training epochs in benchmark
    AVAILABLE_EPOCHS: Tuple[int, ...] = (4, 12, 36, 108)
    FINAL_EPOCH: int = 108  # Full training epoch

    # Number of repeated evaluations per architecture
    NUM_REPEATS: int = 3

    # Dataset statistics (from training run)
    TOTAL_ARCHITECTURES: int = 423624

    # Target metric statistics (validation accuracy)
    TARGET_MEAN: float = 0.9024691348274154
    TARGET_STD: float = 0.05862215365514773
    TARGET_MIN: float = 0.09475160141785939
    TARGET_MAX: float = 0.9505542318026224
    TARGET_MEDIAN: float = 0.9123263756434122

    # Data URL
    DATA_URL: str = 'https://storage.googleapis.com/nasbench/nasbench_only108.tfrecord'
    DEFAULT_DATA_PATH: str = 'data/raw/nb101/nasbench_only108.tfrecord'


class NASBench201:
    """Constants specific to NAS-Bench-201 / NATS-Bench benchmark."""

    # Operation vocabulary
    OPERATIONS: List[str] = [
        'none',
        'skip_connect',
        'nor_conv_1x1',
        'nor_conv_3x3',
        'avg_pool_3x3'
    ]

    NUM_OPERATIONS: int = len(OPERATIONS)
    OP_TO_IDX: Dict[str, int] = {op: idx for idx, op in enumerate(OPERATIONS)}

    # Cell structure
    NUM_NODES: int = 4  # Fixed cell structure
    NUM_EDGES: int = 6  # Fixed number of edges

    # Available datasets
    DATASETS: Tuple[str, ...] = ('cifar10', 'cifar100', 'ImageNet16-120')

    # Benchmark size
    TOTAL_ARCHITECTURES: int = 15625  # 5^6 possible architectures

    DEFAULT_DATA_PATH: str = 'data/raw/nb201/NATS-tss-v1_0-3ffb9-simple'


class NASBench301:
    """Constants specific to NAS-Bench-301 (surrogate benchmark)."""

    # DARTS search space operations
    OPERATIONS: List[str] = [
        'none',
        'max_pool_3x3',
        'avg_pool_3x3',
        'skip_connect',
        'sep_conv_3x3',
        'sep_conv_5x5',
        'dil_conv_3x3',
        'dil_conv_5x5'
    ]

    NUM_OPERATIONS: int = len(OPERATIONS)

    # Cell structure
    NUM_NODES: int = 4
    NUM_EDGES_PER_NODE: int = 2

    # Estimated search space size
    SEARCH_SPACE_SIZE: str = "~10^18"


# =============================================================================
# Model Architecture Defaults
# =============================================================================

@dataclass
class ModelDefaults:
    """Default hyperparameters for GNN models."""

    # Common defaults
    hidden_dim: int = 128
    output_dim: int = 1
    num_layers: int = 5
    dropout: float = 0.1

    # Output head defaults
    output_hidden_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    use_batch_norm: bool = True
    activation: str = 'relu'

    # Pooling defaults
    pooling: str = 'mean'
    attention_dim: int = 64

    # GIN-specific
    gin_eps: float = 0.0
    gin_train_eps: bool = True
    gin_mlp_layers: int = 2

    # GAT-specific
    gat_heads: int = 4
    gat_concat: bool = True
    gat_negative_slope: float = 0.2

    # GCN-specific
    gcn_improved: bool = True
    gcn_cached: bool = False


# =============================================================================
# Training Defaults
# =============================================================================

@dataclass
class TrainingDefaults:
    """Default training hyperparameters."""

    # Optimization
    optimizer: str = 'adamw'
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)

    # Scheduler
    scheduler: str = 'cosine'
    scheduler_t_max: int = 100
    scheduler_min_lr: float = 1e-6

    # Training loop
    epochs: int = 100
    batch_size: int = 64
    num_workers: int = 4

    # Early stopping
    early_stopping_patience: int = 15
    early_stopping_min_delta: float = 0.001

    # Regularization
    gradient_clip: float = 1.0

    # Loss function
    loss_function: str = 'weighted_mse'
    loss_weighting: str = 'exp_gt'
    loss_temperature: float = 0.5

    # Data split
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1


# =============================================================================
# Search Algorithm Defaults
# =============================================================================

@dataclass
class EvolutionarySearchDefaults:
    """Default parameters for evolutionary search."""

    population_size: int = 100
    num_generations: int = 50
    num_parents: int = 20
    num_offspring: int = 80

    mutation_rate: float = 0.3
    crossover_rate: float = 0.7

    tournament_size: int = 5
    elite_size: int = 5

    # Early stopping
    patience: int = 10
    min_improvement: float = 0.001


@dataclass
class RandomSearchDefaults:
    """Default parameters for random search."""

    num_samples: int = 1000
    batch_size: int = 100


# =============================================================================
# Metrics and Evaluation
# =============================================================================

class MetricNames:
    """Standard metric names used throughout the codebase."""

    # Regression metrics
    MSE: str = 'mse'
    RMSE: str = 'rmse'
    MAE: str = 'mae'
    R2: str = 'r2'

    # Correlation metrics
    PEARSON: str = 'pearson'
    SPEARMAN: str = 'spearman'
    KENDALL: str = 'kendall_tau'

    # Ranking metrics
    NDCG: str = 'ndcg'
    MRR: str = 'mrr'

    # Top-k percentages for accuracy computation
    TOP_K_PERCENTAGES: Tuple[float, ...] = (0.1, 0.5, 1.0, 5.0, 10.0)

    # Default metrics to compute
    DEFAULT_METRICS: List[str] = [
        'mse', 'mae', 'pearson', 'spearman', 'kendall_tau'
    ]


# =============================================================================
# Node Feature Configuration
# =============================================================================

class NodeFeatures:
    """Configuration for node feature engineering."""

    # Feature types available
    OPERATION_ENCODING: str = 'operation_type'
    POSITIONAL: str = 'position'
    STRUCTURAL: str = 'structural'
    PATH_BASED: str = 'path_based'

    # Default feature set
    DEFAULT_FEATURES: List[str] = [
        'operation_type',  # One-hot encoding of operation
        'position',        # Topological depth in DAG
    ]

    # Extended feature set (for ablation studies)
    EXTENDED_FEATURES: List[str] = [
        'operation_type',
        'position',
        'in_degree',
        'out_degree',
        'path_from_input',
        'path_to_output',
    ]

    # Feature dimensions
    @staticmethod
    def compute_feature_dim(benchmark: str, features: List[str]) -> int:
        """Compute total feature dimension for given feature set."""
        dim = 0

        if benchmark == 'nasbench101':
            ops = NASBench101.NUM_OPERATIONS
        elif benchmark == 'nasbench201':
            ops = NASBench201.NUM_OPERATIONS
        else:
            ops = 5  # Default

        for feature in features:
            if feature == 'operation_type':
                dim += ops
            elif feature in ['position', 'in_degree', 'out_degree',
                           'path_from_input', 'path_to_output']:
                dim += 1
            elif feature == 'structural':
                dim += 2  # in_degree + out_degree
            elif feature == 'path_based':
                dim += 2  # path_from_input + path_to_output

        return dim


# =============================================================================
# Numerical Constants
# =============================================================================

class NumericalConstants:
    """Numerical constants for stability and precision."""

    # Small epsilon for numerical stability
    EPS: float = 1e-8

    # Floating point comparison tolerance
    FLOAT_TOLERANCE: float = 1e-6

    # Maximum/minimum values for clipping
    MAX_LOSS_VALUE: float = 1e6
    MIN_PROBABILITY: float = 1e-10

    # Gradient clipping default
    MAX_GRADIENT_NORM: float = 1.0

    # Weight initialization bounds
    INIT_WEIGHT_BOUND: float = 0.1


# =============================================================================
# Logging and Output
# =============================================================================

class LoggingConfig:
    """Configuration for logging and output."""

    # Log levels
    DEBUG: str = 'DEBUG'
    INFO: str = 'INFO'
    WARNING: str = 'WARNING'
    ERROR: str = 'ERROR'

    # Default intervals
    LOG_INTERVAL: int = 100  # Batches between log messages
    EVAL_INTERVAL: int = 1   # Epochs between evaluations
    SAVE_INTERVAL: int = 10  # Epochs between checkpoint saves

    # Output formats
    DATE_FORMAT: str = '%Y-%m-%d %H:%M:%S'
    LOG_FORMAT: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'


# =============================================================================
# Paths and Files
# =============================================================================

class DefaultPaths:
    """Default directory and file paths."""

    # Data directories
    DATA_DIR: str = 'data'
    RAW_DATA_DIR: str = 'data/raw'
    PROCESSED_DATA_DIR: str = 'data/processed'
    CACHE_DIR: str = 'data/cache'

    # Experiment directories
    EXPERIMENTS_DIR: str = 'experiments'
    CHECKPOINTS_DIR: str = 'experiments/{benchmark}/checkpoints'
    RESULTS_DIR: str = 'experiments/{benchmark}/results'
    LOGS_DIR: str = 'experiments/{benchmark}/logs'

    # File patterns
    CHECKPOINT_PATTERN: str = '{model}_{epoch:04d}.pt'
    BEST_MODEL_NAME: str = 'best_model.pt'
    CONFIG_NAME: str = 'training_config.yaml'
    METADATA_NAME: str = 'training_metadata.json'


# =============================================================================
# Error Messages
# =============================================================================

class ErrorMessages:
    """Standardized error messages for better debugging."""

    # Data errors
    DATA_NOT_FOUND: str = "Data file not found at {path}. Please download from {url}"
    INVALID_SPLIT: str = "Split ratios must sum to 1.0, got {total}"
    EMPTY_DATASET: str = "Dataset is empty after filtering"

    # Model errors
    UNKNOWN_MODEL: str = "Unknown model type: {model}. Available: {available}"
    UNKNOWN_POOLING: str = "Unknown pooling method: {pooling}. Available: mean, sum, max, attention"
    UNKNOWN_ACTIVATION: str = "Unknown activation: {activation}. Available: relu, leaky_relu, elu"

    # Training errors
    NAN_LOSS: str = "NaN loss detected at epoch {epoch}, batch {batch}"
    EMPTY_LOADER: str = "{loader_name} is empty"

    # Search errors
    INVALID_ARCHITECTURE: str = "Generated architecture violates constraints: {reason}"
    NO_IMPROVEMENT: str = "No improvement for {patience} generations, stopping early"


# =============================================================================
# Version Information
# =============================================================================

VERSION: str = "0.3.0"
AUTHOR: str = "Jose Santiago Echevarria"
LICENSE: str = "MIT"


# =============================================================================
# Convenience Functions
# =============================================================================

def get_benchmark_constants(benchmark: str) -> type:
    """Get constants class for a specific benchmark."""
    benchmarks = {
        'nasbench101': NASBench101,
        'nasbench201': NASBench201,
        'nasbench301': NASBench301,
    }

    if benchmark not in benchmarks:
        raise ValueError(f"Unknown benchmark: {benchmark}. Available: {list(benchmarks.keys())}")

    return benchmarks[benchmark]


def get_default_config() -> Dict[str, Any]:
    """Get complete default configuration as dictionary."""
    return {
        'model': {
            'hidden_dim': ModelDefaults.hidden_dim,
            'num_layers': ModelDefaults.num_layers,
            'dropout': ModelDefaults.dropout,
            'pooling': ModelDefaults.pooling,
            'output_hidden_dims': ModelDefaults().output_hidden_dims,
        },
        'training': {
            'optimizer': TrainingDefaults.optimizer,
            'learning_rate': TrainingDefaults.learning_rate,
            'weight_decay': TrainingDefaults.weight_decay,
            'epochs': TrainingDefaults.epochs,
            'batch_size': TrainingDefaults.batch_size,
            'early_stopping_patience': TrainingDefaults.early_stopping_patience,
        },
        'search': {
            'population_size': EvolutionarySearchDefaults.population_size,
            'num_generations': EvolutionarySearchDefaults.num_generations,
            'mutation_rate': EvolutionarySearchDefaults.mutation_rate,
        },
    }
