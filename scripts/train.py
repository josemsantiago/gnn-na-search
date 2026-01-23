#!/usr/bin/env python3
"""
Training script for GNN-based architecture performance predictors.

Example usage:
    python scripts/train.py
    python scripts/train.py --config configs/custom_config.yaml
    python scripts/train.py model=gat training.epochs=100
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import hydra
from omegaconf import DictConfig, OmegaConf

from gnn_nas.data.loader import create_data_loaders
from gnn_nas.models import GINPredictor, GATPredictor, GCNPredictor
from gnn_nas.training import Trainer
from gnn_nas.utils import setup_logging


logger = logging.getLogger(__name__)


def create_model(config: DictConfig, input_dim: int) -> torch.nn.Module:
    """Create model based on configuration."""
    model_name = config.model.name.upper()

    # Common model configuration
    model_config = {
        'input_dim': input_dim,
        'hidden_dim': config.model.architecture.hidden_dim,
        'output_dim': config.model.architecture.output_dim,
        'num_layers': config.model.architecture.num_layers,
        'dropout': config.model.architecture.dropout,
        'pooling': config.model.architecture.pooling,
        'attention_dim': config.model.architecture.attention_dim,
        'output_hidden_dims': list(config.model.output_head.hidden_dims),
    }

    # Model-specific parameters
    if model_name == 'GIN':
        model_config.update({
            'eps': config.model.gin.eps,
            'train_eps': config.model.gin.train_eps,
            'mlp_layers': config.model.gin.mlp_layers,
        })
        model = GINPredictor(**model_config)

    elif model_name == 'GAT':
        model_config.update({
            'num_heads': config.model.gat.num_heads,
            'concat_heads': config.model.gat.concat_heads,
            'attention_dropout': config.model.gat.attention_dropout,
        })
        model = GATPredictor(**model_config)

    elif model_name == 'GCN':
        model_config.update({
            'improved': config.model.gcn.improved,
            'add_self_loops': config.model.gcn.add_self_loops,
            'normalize': config.model.gcn.normalize,
        })
        model = GCNPredictor(**model_config)

    else:
        raise ValueError(f"Unknown model: {model_name}")

    logger.info(f"Created {model_name} model with {model.count_parameters():,} parameters")

    return model


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig):
    """Main training function."""
    # Setup logging
    setup_logging(
        log_file=f"{config.paths.log_dir}/{config.experiment.name}/train.log",
        level=logging.INFO
    )

    logger.info("="*80)
    logger.info("GNN-NAS Training")
    logger.info("="*80)
    logger.info(f"Experiment: {config.experiment.name}")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")

    # Set random seed
    torch.manual_seed(config.experiment.seed)

    # Setup device
    if config.experiment.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = config.experiment.device

    logger.info(f"Using device: {device}")

    # Create data loaders
    logger.info("Loading data...")
    train_loader, val_loader, test_loader, metadata = create_data_loaders(
        data_path=config.data.dataset_path,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        target_metric=config.data.target.metric,
        cache_dir=config.paths.cache_dir,
        train_ratio=config.data.split.train_ratio,
        val_ratio=config.data.split.val_ratio,
        test_ratio=config.data.split.test_ratio,
        seed=config.experiment.seed,
        normalize_target=config.data.target.normalize,
    )

    logger.info(f"Data loaded: {metadata}")

    # Get input dimension from a sample
    sample = next(iter(train_loader))
    input_dim = sample.x.shape[1]
    logger.info(f"Input feature dimension: {input_dim}")

    # Create model
    model = create_model(config, input_dim)

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=config.training.optimizer.name,
        lr=config.training.optimizer.lr,
        weight_decay=config.training.optimizer.weight_decay,
        scheduler=config.training.scheduler.name,
        loss_fn=config.training.loss.name,
        device=device,
        checkpoint_dir=config.paths.checkpoint_dir,
        log_dir=config.paths.log_dir,
        experiment_name=config.experiment.name,
        save_interval=config.training.logging.save_interval,
        log_interval=config.training.logging.log_interval,
        eval_interval=config.training.logging.eval_interval,
        gradient_clip=config.training.regularization.gradient_clip,
        early_stopping_patience=config.training.early_stopping.patience if config.training.early_stopping.enabled else None,
        early_stopping_min_delta=config.training.early_stopping.min_delta,
        use_wandb=config.experiment.use_wandb,
        # Scheduler parameters
        scheduler_factor=config.training.scheduler.factor,
        scheduler_patience=config.training.scheduler.patience,
        min_lr=config.training.scheduler.min_lr,
        scheduler_t_max=config.training.scheduler.get('t_max', config.training.epochs),
        # Loss parameters for different loss functions
        huber_delta=config.training.loss.get('huber_delta', 0.1),
        # Weighted MSE parameters (recommended for GNN predictors per ICCV 2025)
        weighting=config.training.loss.get('weighting', 'exp_gt'),
        weight_temperature=config.training.loss.get('weight_temperature', 0.5),
        normalize_targets=config.training.loss.get('normalize_targets', True),
        # Ranking loss parameters
        margin=config.training.loss.get('margin', 0.1),
        # Legacy unified loss parameters (not recommended)
        mse_weight=config.training.loss.get('mse_weight', 0.4),
        ranking_weight=config.training.loss.get('ranking_weight', 0.4),
        pairwise_weight=config.training.loss.get('pairwise_weight', 0.1),
        ndcg_weight=config.training.loss.get('ndcg_weight', 0.1),
    )

    # Train
    logger.info("Starting training...")
    history = trainer.train(num_epochs=config.training.epochs)

    logger.info("Training completed!")
    logger.info(f"Best validation metric: {trainer.best_val_metric:.4f}")

    # Save final results
    results_dir = Path(config.paths.results_dir) / config.experiment.name
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration
    config_save_path = results_dir / 'config.yaml'
    OmegaConf.save(config, config_save_path)
    logger.info(f"Saved configuration to {config_save_path}")

    # Save metadata
    import json
    metadata_path = results_dir / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump({
            'data_metadata': metadata,
            'model_config': model.get_config(),
            'best_val_metric': float(trainer.best_val_metric),
            'total_time': history['total_time'],
        }, f, indent=2)
    logger.info(f"Saved metadata to {metadata_path}")

    logger.info("="*80)
    logger.info("Training pipeline completed successfully!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
