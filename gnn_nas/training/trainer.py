"""
Trainer class for GNN-based architecture performance predictors.

Handles training loop, validation, checkpointing, logging, and early stopping.
"""

import os
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Any, Callable
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
import numpy as np
from tqdm import tqdm

# Make tensorboard optional
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

from gnn_nas.training.metrics import compute_metrics


logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer for GNN performance predictors.

    Provides a complete training pipeline with:
    - Training and validation loops
    - Multiple loss functions
    - Learning rate scheduling
    - Early stopping
    - Checkpointing
    - TensorBoard logging
    - Comprehensive metrics tracking
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        optimizer: str = 'adam',
        lr: float = 0.001,
        weight_decay: float = 1e-5,
        scheduler: str = 'reduce_on_plateau',
        loss_fn: str = 'mse',
        device: str = 'auto',
        checkpoint_dir: str = 'experiments/checkpoints',
        log_dir: str = 'experiments/logs',
        experiment_name: str = 'gnn_nas',
        save_interval: int = 5,
        log_interval: int = 10,
        eval_interval: int = 1,
        gradient_clip: Optional[float] = 1.0,
        early_stopping_patience: Optional[int] = 20,
        early_stopping_min_delta: float = 0.0001,
        use_wandb: bool = False,
        **kwargs
    ):
        """
        Initialize trainer.

        Args:
            model: GNN model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Optional test data loader
            optimizer: Optimizer name ('adam', 'adamw', 'sgd')
            lr: Learning rate
            weight_decay: Weight decay for regularization
            scheduler: LR scheduler ('reduce_on_plateau', 'cosine', 'step', 'none')
            loss_fn: Loss function ('mse', 'mae', 'huber')
            device: Device to train on ('auto', 'cuda', 'cpu')
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for TensorBoard logs
            experiment_name: Name of the experiment
            save_interval: Save checkpoint every N epochs
            log_interval: Log metrics every N batches
            eval_interval: Evaluate on validation set every N epochs
            gradient_clip: Gradient clipping value (None to disable)
            early_stopping_patience: Patience for early stopping (None to disable)
            early_stopping_min_delta: Minimum improvement for early stopping
            use_wandb: Whether to use Weights & Biases logging
        """
        # Setup device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # Model and data
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # Training hyperparameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.gradient_clip = gradient_clip

        # Setup optimizer
        self.optimizer = self._create_optimizer(optimizer, lr, weight_decay)

        # Setup loss function
        self.loss_fn = self._create_loss_fn(loss_fn, **kwargs)

        # Setup learning rate scheduler
        self.scheduler = self._create_scheduler(scheduler, **kwargs)

        # Directories and logging
        self.checkpoint_dir = Path(checkpoint_dir) / experiment_name
        self.log_dir = Path(log_dir) / experiment_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Initialize TensorBoard writer if available
        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
        else:
            self.writer = None
            logger.warning("TensorBoard not available. Logging disabled.")
        self.experiment_name = experiment_name

        # Training settings
        self.save_interval = save_interval
        self.log_interval = log_interval
        self.eval_interval = eval_interval

        # Early stopping
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.early_stopping_counter = 0
        self.best_val_metric = float('inf')

        # Tracking
        self.current_epoch = 0
        self.global_step = 0
        self.train_history = defaultdict(list)
        self.val_history = defaultdict(list)

        # Weights & Biases
        self.use_wandb = use_wandb
        if use_wandb:
            try:
                import wandb
                self.wandb = wandb
            except ImportError:
                logger.warning("wandb not installed, disabling W&B logging")
                self.use_wandb = False

        logger.info(f"Trainer initialized for experiment: {experiment_name}")
        logger.info(f"Model has {model.count_parameters():,} parameters")

    def _create_optimizer(self, optimizer: str, lr: float, weight_decay: float) -> optim.Optimizer:
        """Create optimizer."""
        if optimizer.lower() == 'adam':
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer.lower() == 'adamw':
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer.lower() == 'sgd':
            return optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay,
                           momentum=0.9, nesterov=True)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")

    def _create_loss_fn(self, loss_fn: str, **kwargs) -> Callable:
        """Create loss function."""
        if loss_fn.lower() == 'mse':
            return nn.MSELoss()
        elif loss_fn.lower() == 'mae' or loss_fn.lower() == 'l1':
            return nn.L1Loss()
        elif loss_fn.lower() == 'huber':
            delta = kwargs.get('huber_delta', 0.1)
            return nn.HuberLoss(delta=delta)
        else:
            raise ValueError(f"Unknown loss function: {loss_fn}")

    def _create_scheduler(self, scheduler: str, **kwargs):
        """Create learning rate scheduler."""
        if scheduler.lower() == 'reduce_on_plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=kwargs.get('scheduler_factor', 0.5),
                patience=kwargs.get('scheduler_patience', 10),
                min_lr=kwargs.get('min_lr', 1e-6),
                verbose=True
            )
        elif scheduler.lower() == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=kwargs.get('scheduler_t_max', 100),
                eta_min=kwargs.get('min_lr', 1e-6)
            )
        elif scheduler.lower() == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=kwargs.get('scheduler_step_size', 30),
                gamma=kwargs.get('scheduler_gamma', 0.1)
            )
        elif scheduler.lower() == 'none':
            return None
        else:
            raise ValueError(f"Unknown scheduler: {scheduler}")

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0.0
        all_predictions = []
        all_targets = []

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, data in enumerate(pbar):
            data = data.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(data)
            loss = self.loss_fn(predictions, data.y)

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.gradient_clip
                )

            self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            all_predictions.append(predictions.detach())
            all_targets.append(data.y.detach())

            # Logging
            if batch_idx % self.log_interval == 0:
                pbar.set_postfix({'loss': loss.item()})

                if self.writer is not None:
                    self.writer.add_scalar(
                        'train/batch_loss',
                        loss.item(),
                        self.global_step
                    )

            self.global_step += 1

        # Compute epoch metrics
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        avg_loss = total_loss / len(self.train_loader)
        metrics = compute_metrics(all_predictions, all_targets, prefix='train_')
        metrics['train_loss'] = avg_loss

        return metrics

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, prefix: str = 'val') -> Dict[str, float]:
        """Evaluate on a dataset."""
        self.model.eval()

        total_loss = 0.0
        all_predictions = []
        all_targets = []

        for data in tqdm(loader, desc=f"Evaluating {prefix}"):
            data = data.to(self.device)

            predictions = self.model(data)
            loss = self.loss_fn(predictions, data.y)

            total_loss += loss.item()
            all_predictions.append(predictions)
            all_targets.append(data.y)

        # Compute metrics
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        avg_loss = total_loss / len(loader)
        metrics = compute_metrics(all_predictions, all_targets, prefix=f'{prefix}_')
        metrics[f'{prefix}_loss'] = avg_loss

        return metrics

    def train(self, num_epochs: int) -> Dict[str, Any]:
        """
        Train for multiple epochs.

        Args:
            num_epochs: Number of epochs to train

        Returns:
            Training history dictionary
        """
        logger.info(f"Starting training for {num_epochs} epochs")
        start_time = time.time()

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()

            # Log training metrics
            for key, value in train_metrics.items():
                self.train_history[key].append(value)
                if self.writer is not None:
                    self.writer.add_scalar(key, value, epoch)

            logger.info(
                f"Epoch {epoch}: "
                f"train_loss={train_metrics['train_loss']:.4f}, "
                f"train_spearman={train_metrics['train_spearman']:.4f}"
            )

            # Validate
            if epoch % self.eval_interval == 0:
                val_metrics = self.evaluate(self.val_loader, prefix='val')

                # Log validation metrics
                for key, value in val_metrics.items():
                    self.val_history[key].append(value)
                    if self.writer is not None:
                        self.writer.add_scalar(key, value, epoch)

                logger.info(
                    f"Epoch {epoch}: "
                    f"val_loss={val_metrics['val_loss']:.4f}, "
                    f"val_spearman={val_metrics['val_spearman']:.4f}"
                )

                # Learning rate scheduling
                if self.scheduler is not None:
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_metrics['val_loss'])
                    else:
                        self.scheduler.step()

                # Log learning rate
                current_lr = self.optimizer.param_groups[0]['lr']
                if self.writer is not None:
                    self.writer.add_scalar('lr', current_lr, epoch)

                # Early stopping check
                if self.early_stopping_patience is not None:
                    if self._check_early_stopping(val_metrics['val_loss']):
                        logger.info(f"Early stopping triggered at epoch {epoch}")
                        break

            # Save checkpoint
            if epoch % self.save_interval == 0 or epoch == num_epochs - 1:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt')

            # Weights & Biases logging
            if self.use_wandb:
                log_dict = {**train_metrics}
                if epoch % self.eval_interval == 0:
                    log_dict.update(val_metrics)
                self.wandb.log(log_dict, step=epoch)

        # Final evaluation on test set
        if self.test_loader is not None:
            logger.info("Evaluating on test set...")
            test_metrics = self.evaluate(self.test_loader, prefix='test')

            logger.info("Test metrics:")
            for key, value in test_metrics.items():
                logger.info(f"  {key}: {value:.4f}")

            # Log test metrics
            for key, value in test_metrics.items():
                if self.writer is not None:
                    self.writer.add_scalar(key, value, self.current_epoch)

            if self.use_wandb:
                self.wandb.log(test_metrics)

        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f}s")

        # Save final model
        self.save_checkpoint('final_model.pt', is_best=True)

        return {
            'train_history': dict(self.train_history),
            'val_history': dict(self.val_history),
            'test_metrics': test_metrics if self.test_loader else None,
            'total_time': total_time,
        }

    def _check_early_stopping(self, current_metric: float) -> bool:
        """Check if early stopping should be triggered."""
        if current_metric < self.best_val_metric - self.early_stopping_min_delta:
            self.best_val_metric = current_metric
            self.early_stopping_counter = 0
            return False
        else:
            self.early_stopping_counter += 1
            if self.early_stopping_counter >= self.early_stopping_patience:
                return True
            return False

    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename

        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_metric': self.best_val_metric,
            'train_history': dict(self.train_history),
            'val_history': dict(self.val_history),
            'model_config': self.model.get_config(),
        }

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")

        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model to {best_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_metric = checkpoint['best_val_metric']
        self.train_history = defaultdict(list, checkpoint['train_history'])
        self.val_history = defaultdict(list, checkpoint['val_history'])

        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        logger.info(f"Resuming from epoch {self.current_epoch}")
