"""
Loss Function Registry for GNN-NAS.

This module provides a unified registry and factory pattern for all loss functions,
ensuring consistent APIs and enabling easy discovery and configuration of loss functions.

Key Design Principles:
1. Consistent Interface: All losses implement the same forward() signature
2. Optional Component Tracking: Losses can return detailed component breakdowns
3. Configuration Validation: All parameters are validated at construction time
4. Documentation: Each loss includes references, use cases, and recommendations

Author: Jose Santiago Echevarria
"""

from typing import Dict, Type, Any, Optional, List, Callable, Tuple, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import logging

import torch
import torch.nn as nn

from gnn_nas.exceptions import ModelConfigurationError

logger = logging.getLogger(__name__)


# =============================================================================
# Loss Output Container
# =============================================================================

@dataclass
class LossOutput:
    """
    Standardized output container for all loss functions.

    Attributes:
        loss: The primary loss value (scalar tensor with grad)
        components: Dictionary of named loss components for logging
        metadata: Additional information about the loss computation
    """
    loss: torch.Tensor
    components: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Ensure loss value is also in components."""
        if 'total' not in self.components and self.loss is not None:
            self.components['total'] = self.loss.item() if self.loss.numel() == 1 else self.loss.mean().item()


# =============================================================================
# Base Loss Class
# =============================================================================

class BaseLoss(nn.Module, ABC):
    """
    Abstract base class for all NAS loss functions.

    All loss functions must inherit from this class and implement:
    1. forward(): Compute the loss
    2. get_config(): Return configuration dictionary

    This ensures a consistent interface across all losses.
    """

    # Class-level metadata
    _name: str = "base"
    _description: str = "Base loss function"
    _reference: str = ""
    _recommended_for: List[str] = []

    def __init__(self, return_components: bool = True):
        """
        Initialize base loss.

        Args:
            return_components: If True, forward() returns LossOutput with components.
                             If False, returns raw loss tensor for compatibility.
        """
        super().__init__()
        self.return_components = return_components

    @abstractmethod
    def _compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Internal loss computation method.

        Args:
            predictions: Predicted scores [batch_size]
            targets: Ground truth values [batch_size]

        Returns:
            Tuple of (loss_tensor, components_dict)
        """
        pass

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        **kwargs
    ) -> Union[torch.Tensor, LossOutput]:
        """
        Compute loss with standardized interface.

        Args:
            predictions: Predicted scores [batch_size] or [batch_size, 1]
            targets: Ground truth values [batch_size] or [batch_size, 1]
            **kwargs: Additional arguments passed to _compute_loss

        Returns:
            If return_components=True: LossOutput with loss and components
            If return_components=False: Raw loss tensor
        """
        # Standardize input shapes
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        # Validate inputs
        if len(predictions) != len(targets):
            raise ValueError(
                f"Predictions and targets must have same length. "
                f"Got {len(predictions)} vs {len(targets)}"
            )

        # Compute loss
        loss, components = self._compute_loss(predictions, targets, **kwargs)

        if self.return_components:
            return LossOutput(loss=loss, components=components)
        return loss

    def get_config(self) -> Dict[str, Any]:
        """Return loss configuration."""
        return {
            'name': self._name,
            'return_components': self.return_components,
        }

    @classmethod
    def get_info(cls) -> Dict[str, Any]:
        """Return class-level information about this loss."""
        return {
            'name': cls._name,
            'description': cls._description,
            'reference': cls._reference,
            'recommended_for': cls._recommended_for,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.get_config()})"


# =============================================================================
# Loss Registry
# =============================================================================

class LossRegistry:
    """
    Central registry for loss functions.

    The registry provides:
    - Registration of new loss types
    - Factory methods for loss creation
    - Loss discovery and enumeration
    - Default configuration management
    - Recommendation engine for selecting losses

    Example:
        >>> # Register a custom loss
        >>> @LossRegistry.register('my_loss')
        ... class MyLoss(BaseLoss):
        ...     pass

        >>> # Create a loss by name
        >>> loss = LossRegistry.create('weighted_mse', weighting='exp_gt')

        >>> # Get recommendations
        >>> recommended = LossRegistry.get_recommendations(
        ...     task='top_k_ranking', model='gin'
        ... )
    """

    _registry: Dict[str, Type[BaseLoss]] = {}
    _defaults: Dict[str, Dict[str, Any]] = {}
    _descriptions: Dict[str, str] = {}
    _tags: Dict[str, List[str]] = {}  # For recommendation filtering

    @classmethod
    def register(
        cls,
        name: str,
        default_config: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Callable:
        """
        Decorator to register a loss class.

        Args:
            name: Unique identifier for the loss
            default_config: Default configuration for this loss type
            description: Human-readable description
            tags: Tags for filtering (e.g., 'ranking', 'regression', 'gnn')

        Returns:
            Decorator function
        """
        def decorator(loss_class: Type[BaseLoss]) -> Type[BaseLoss]:
            if name in cls._registry:
                logger.warning(f"Loss '{name}' already registered, overwriting")

            cls._registry[name] = loss_class
            cls._defaults[name] = default_config or {}
            cls._descriptions[name] = description or loss_class._description or ""
            cls._tags[name] = tags or []

            # Also set on the class for introspection
            loss_class._name = name

            logger.debug(f"Registered loss: {name} -> {loss_class.__name__}")
            return loss_class

        return decorator

    @classmethod
    def register_loss(
        cls,
        name: str,
        loss_class: Type[BaseLoss],
        default_config: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> None:
        """Register a loss class directly (non-decorator version)."""
        if name in cls._registry:
            logger.warning(f"Loss '{name}' already registered, overwriting")

        cls._registry[name] = loss_class
        cls._defaults[name] = default_config or {}
        cls._descriptions[name] = description or loss_class._description or ""
        cls._tags[name] = tags or []

    @classmethod
    def create(
        cls,
        name: str,
        return_components: bool = True,
        **kwargs
    ) -> BaseLoss:
        """
        Create a loss instance by name.

        Args:
            name: Loss identifier (e.g., 'mse', 'weighted_mse', 'listmle')
            return_components: Whether to return detailed loss components
            **kwargs: Loss-specific configuration parameters

        Returns:
            Instantiated loss function

        Raises:
            ModelConfigurationError: If loss name is not registered
        """
        name_lower = name.lower()

        if name_lower not in cls._registry:
            raise ModelConfigurationError(
                parameter='loss_name',
                value=name,
                reason="Unknown loss type",
                valid_values=list(cls._registry.keys()),
            )

        loss_class = cls._registry[name_lower]

        # Merge default config with provided kwargs
        config = cls._defaults[name_lower].copy()
        config.update(kwargs)
        config['return_components'] = return_components

        logger.debug(f"Creating loss '{name}' with config: {config}")

        try:
            return loss_class(**config)
        except TypeError as e:
            raise ModelConfigurationError(
                parameter='loss_config',
                value=config,
                reason=f"Invalid configuration: {e}",
            )

    @classmethod
    def get_class(cls, name: str) -> Type[BaseLoss]:
        """Get loss class by name without instantiating."""
        name_lower = name.lower()
        if name_lower not in cls._registry:
            raise ModelConfigurationError(
                parameter='loss_name',
                value=name,
                reason="Unknown loss type",
                valid_values=list(cls._registry.keys()),
            )
        return cls._registry[name_lower]

    @classmethod
    def list_losses(cls) -> List[str]:
        """List all registered loss names."""
        return list(cls._registry.keys())

    @classmethod
    def get_description(cls, name: str) -> str:
        """Get description for a loss."""
        return cls._descriptions.get(name.lower(), "No description available")

    @classmethod
    def get_default_config(cls, name: str) -> Dict[str, Any]:
        """Get default configuration for a loss."""
        return cls._defaults.get(name.lower(), {}).copy()

    @classmethod
    def get_recommendations(
        cls,
        task: Optional[str] = None,
        model: Optional[str] = None,
        data_size: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get loss recommendations based on task requirements.

        Args:
            task: Task type ('regression', 'ranking', 'top_k_ranking')
            model: Model type ('gin', 'gat', 'gcn', 'mlp')
            data_size: Data size ('small', 'medium', 'large')

        Returns:
            List of recommended losses with reasons
        """
        recommendations = []

        for name, loss_class in cls._registry.items():
            tags = cls._tags.get(name, [])
            score = 0
            reasons = []

            # Task matching
            if task:
                if task.lower() in tags:
                    score += 10
                    reasons.append(f"Designed for {task}")
                if task == 'top_k_ranking' and 'top_k' in tags:
                    score += 5
                    reasons.append("Optimizes top-K ranking")

            # Model matching (GNN-specific recommendations)
            if model:
                if model.lower() in ['gin', 'gat', 'gcn'] and 'gnn' in tags:
                    score += 8
                    reasons.append(f"Optimized for GNN architectures")
                if model.lower() in tags:
                    score += 3
                    reasons.append(f"Specifically designed for {model.upper()}")

            # Data size considerations
            if data_size:
                if data_size == 'small' and 'few_shot' in tags:
                    score += 5
                    reasons.append("Works well with limited data")
                if data_size == 'large' and 'scalable' in tags:
                    score += 3
                    reasons.append("Scales well to large datasets")

            if score > 0:
                recommendations.append({
                    'name': name,
                    'score': score,
                    'reasons': reasons,
                    'description': cls._descriptions.get(name, ""),
                    'config': cls._defaults.get(name, {}),
                })

        # Sort by score
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        return recommendations

    @classmethod
    def get_info(cls) -> Dict[str, Dict[str, Any]]:
        """Get information about all registered losses."""
        return {
            name: {
                'class': loss_class.__name__,
                'description': cls._descriptions.get(name, ""),
                'defaults': cls._defaults.get(name, {}),
                'tags': cls._tags.get(name, []),
            }
            for name, loss_class in cls._registry.items()
        }

    @classmethod
    def clear(cls) -> None:
        """Clear all registrations (mainly for testing)."""
        cls._registry.clear()
        cls._defaults.clear()
        cls._descriptions.clear()
        cls._tags.clear()


# =============================================================================
# Convenience Functions
# =============================================================================

def create_loss(name: str, **kwargs) -> BaseLoss:
    """
    Convenience function to create a loss.

    This is a shortcut for LossRegistry.create().

    Args:
        name: Loss type ('mse', 'weighted_mse', 'listmle', etc.)
        **kwargs: Loss configuration

    Returns:
        Instantiated loss function
    """
    return LossRegistry.create(name, **kwargs)


def list_available_losses() -> List[str]:
    """
    List all available loss types.

    Returns:
        List of loss names
    """
    return LossRegistry.list_losses()


def get_recommended_loss(
    task: str = 'ranking',
    model: str = 'gin'
) -> str:
    """
    Get the recommended loss for a given task and model.

    Args:
        task: Task type
        model: Model type

    Returns:
        Name of recommended loss
    """
    recommendations = LossRegistry.get_recommendations(task=task, model=model)
    if recommendations:
        return recommendations[0]['name']
    return 'mse'  # Default fallback


# =============================================================================
# Register Built-in Losses
# =============================================================================

def _register_builtin_losses():
    """Register all built-in loss functions."""
    # Import implementations
    from gnn_nas.training.losses import (
        ListMLELoss,
        PairwiseRankingLoss,
        ApproxNDCGLoss,
        UnifiedNASLoss,
        WeightedMSELoss,
        HingeRankingLoss,
        TopKAccuracyLoss,
        CurriculumLoss,
    )

    # Create wrapper classes that inherit from BaseLoss
    # This allows existing losses to work with the registry

    @LossRegistry.register(
        'mse',
        default_config={},
        description="Standard Mean Squared Error loss. Simple baseline for regression.",
        tags=['regression', 'baseline', 'scalable'],
    )
    class MSELoss(BaseLoss):
        """Standard MSE Loss wrapped for registry compatibility."""
        _description = "Mean Squared Error - simple regression baseline"
        _reference = "Standard"
        _recommended_for = ['baseline', 'initial_experiments']

        def __init__(self, return_components: bool = True):
            super().__init__(return_components)
            self._loss = nn.MSELoss()

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'mse': loss.item()}

    @LossRegistry.register(
        'mae',
        default_config={},
        description="Mean Absolute Error loss. More robust to outliers than MSE.",
        tags=['regression', 'robust', 'scalable'],
    )
    class MAELoss(BaseLoss):
        """MAE Loss wrapped for registry compatibility."""
        _description = "Mean Absolute Error - robust to outliers"
        _reference = "Standard"
        _recommended_for = ['noisy_data', 'outlier_robustness']

        def __init__(self, return_components: bool = True):
            super().__init__(return_components)
            self._loss = nn.L1Loss()

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'mae': loss.item()}

    @LossRegistry.register(
        'huber',
        default_config={'delta': 0.1},
        description="Huber loss. Combines MSE and MAE for balanced robustness.",
        tags=['regression', 'robust', 'scalable'],
    )
    class HuberLoss(BaseLoss):
        """Huber Loss wrapped for registry compatibility."""
        _description = "Huber loss - balanced between MSE and MAE"
        _reference = "Huber, 'Robust Estimation of a Location Parameter' (1964)"
        _recommended_for = ['balanced_robustness']

        def __init__(self, delta: float = 0.1, return_components: bool = True):
            super().__init__(return_components)
            self.delta = delta
            self._loss = nn.HuberLoss(delta=delta)

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'huber': loss.item()}

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config['delta'] = self.delta
            return config

    @LossRegistry.register(
        'weighted_mse',
        default_config={
            'weighting': 'exp_gt',
            'temperature': 1.0,
            'normalize_targets': True,
        },
        description=(
            "Weighted MSE with EXP-GT strategy. Best for GNN-based NAS predictors. "
            "Based on ICCV 2025 research showing EXP-GT achieves best top-K precision."
        ),
        tags=['regression', 'ranking', 'top_k', 'gnn', 'gin', 'gat', 'gcn', 'recommended'],
    )
    class WeightedMSELossWrapped(BaseLoss):
        """Weighted MSE Loss for NAS predictor training."""
        _description = "Weighted MSE with exponential ground-truth weighting"
        _reference = "ICCV 2025: Loss Functions for Predictor-based NAS"
        _recommended_for = ['gnn_predictors', 'top_k_ranking', 'nas']

        def __init__(
            self,
            weighting: str = 'exp_gt',
            temperature: float = 1.0,
            normalize_targets: bool = True,
            return_components: bool = True
        ):
            super().__init__(return_components)
            self.weighting = weighting
            self.temperature = temperature
            self.normalize_targets = normalize_targets
            self._loss = WeightedMSELoss(
                weighting=weighting,
                temperature=temperature,
                normalize_targets=normalize_targets,
            )

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'weighted_mse': loss.item()}

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update({
                'weighting': self.weighting,
                'temperature': self.temperature,
                'normalize_targets': self.normalize_targets,
            })
            return config

    @LossRegistry.register(
        'listmle',
        default_config={'eps': 1e-10},
        description=(
            "ListMLE - Maximum Likelihood Estimation for listwise ranking. "
            "Directly optimizes for correct ranking order."
        ),
        tags=['ranking', 'listwise', 'scalable'],
    )
    class ListMLELossWrapped(BaseLoss):
        """ListMLE Loss for ranking optimization."""
        _description = "Listwise ranking via maximum likelihood estimation"
        _reference = "Xia et al., 'Listwise Approach to Learning to Rank' (ICML 2008)"
        _recommended_for = ['ranking', 'learning_to_rank']

        def __init__(self, eps: float = 1e-10, return_components: bool = True):
            super().__init__(return_components)
            self.eps = eps
            self._loss = ListMLELoss(eps=eps)

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'listmle': loss.item()}

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config['eps'] = self.eps
            return config

    @LossRegistry.register(
        'pairwise',
        default_config={'margin': 0.1, 'reduction': 'mean'},
        description=(
            "Pairwise ranking loss with margin. Ensures correct relative ordering "
            "between architecture pairs."
        ),
        tags=['ranking', 'pairwise'],
    )
    class PairwiseRankingLossWrapped(BaseLoss):
        """Pairwise Ranking Loss with margin."""
        _description = "Pairwise ranking with margin constraint"
        _reference = "Standard pairwise learning to rank"
        _recommended_for = ['ranking', 'relative_ordering']

        def __init__(
            self,
            margin: float = 0.1,
            reduction: str = 'mean',
            return_components: bool = True
        ):
            super().__init__(return_components)
            self.margin = margin
            self.reduction = reduction
            self._loss = PairwiseRankingLoss(margin=margin, reduction=reduction)

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'pairwise': loss.item()}

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update({'margin': self.margin, 'reduction': self.reduction})
            return config

    @LossRegistry.register(
        'hinge_ranking',
        default_config={'margin': 0.1},
        description=(
            "Hinge Ranking Loss. Shows stable advantages on overall ranking, "
            "especially with limited training data."
        ),
        tags=['ranking', 'pairwise', 'few_shot'],
    )
    class HingeRankingLossWrapped(BaseLoss):
        """Hinge Ranking Loss for NAS."""
        _description = "Hinge-based pairwise ranking loss"
        _reference = "ICCV 2025: Loss Functions for Predictor-based NAS"
        _recommended_for = ['few_shot', 'limited_data']

        def __init__(self, margin: float = 0.1, return_components: bool = True):
            super().__init__(return_components)
            self.margin = margin
            self._loss = HingeRankingLoss(margin=margin)

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'hinge_ranking': loss.item()}

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config['margin'] = self.margin
            return config

    @LossRegistry.register(
        'ndcg',
        default_config={'k': None, 'temperature': 1.0},
        description=(
            "Differentiable approximation of NDCG (Normalized Discounted Cumulative Gain). "
            "Optimizes for ranking quality with position-weighted relevance."
        ),
        tags=['ranking', 'listwise', 'ndcg'],
    )
    class ApproxNDCGLossWrapped(BaseLoss):
        """Approximate NDCG Loss."""
        _description = "Differentiable NDCG approximation"
        _reference = "Bruch et al., 'Revisiting Approximate Metric Optimization' (SIGIR 2019)"
        _recommended_for = ['ranking', 'search_relevance']

        def __init__(
            self,
            k: Optional[int] = None,
            temperature: float = 1.0,
            return_components: bool = True
        ):
            super().__init__(return_components)
            self.k = k
            self.temperature = temperature
            self._loss = ApproxNDCGLoss(k=k, temperature=temperature)

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'ndcg': loss.item()}

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update({'k': self.k, 'temperature': self.temperature})
            return config

    @LossRegistry.register(
        'top_k',
        default_config={'k': 10, 'temperature': 0.1},
        description=(
            "Differentiable Top-K accuracy loss. Directly optimizes for having "
            "true top-k architectures in predicted top-k."
        ),
        tags=['ranking', 'top_k', 'nas'],
    )
    class TopKAccuracyLossWrapped(BaseLoss):
        """Top-K Accuracy Loss."""
        _description = "Soft top-K accuracy optimization"
        _reference = "Custom implementation for NAS"
        _recommended_for = ['top_k_ranking', 'nas']

        def __init__(
            self,
            k: int = 10,
            temperature: float = 0.1,
            return_components: bool = True
        ):
            super().__init__(return_components)
            self.k = k
            self.temperature = temperature
            self._loss = TopKAccuracyLoss(k=k, temperature=temperature)

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            loss = self._loss(predictions, targets)
            return loss, {'top_k': loss.item()}

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update({'k': self.k, 'temperature': self.temperature})
            return config

    @LossRegistry.register(
        'unified',
        default_config={
            'mse_weight': 0.4,
            'ranking_weight': 0.4,
            'pairwise_weight': 0.1,
            'ndcg_weight': 0.1,
        },
        description=(
            "Unified NAS Loss combining MSE, ListMLE, Pairwise, and NDCG losses. "
            "Multi-objective optimization for both accuracy and ranking."
        ),
        tags=['multi_objective', 'ranking', 'regression', 'nas'],
    )
    class UnifiedNASLossWrapped(BaseLoss):
        """Unified multi-objective NAS loss."""
        _description = "Multi-objective loss combining regression and ranking"
        _reference = "Custom implementation"
        _recommended_for = ['multi_objective', 'balanced_optimization']

        def __init__(
            self,
            mse_weight: float = 0.4,
            ranking_weight: float = 0.4,
            pairwise_weight: float = 0.1,
            ndcg_weight: float = 0.1,
            return_components: bool = True
        ):
            super().__init__(return_components)
            self.mse_weight = mse_weight
            self.ranking_weight = ranking_weight
            self.pairwise_weight = pairwise_weight
            self.ndcg_weight = ndcg_weight
            self._loss = UnifiedNASLoss(
                mse_weight=mse_weight,
                ranking_weight=ranking_weight,
                pairwise_weight=pairwise_weight,
                ndcg_weight=ndcg_weight,
            )

        def _compute_loss(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            # UnifiedNASLoss already returns (loss, components)
            loss, components = self._loss(predictions, targets)
            return loss, components

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update({
                'mse_weight': self.mse_weight,
                'ranking_weight': self.ranking_weight,
                'pairwise_weight': self.pairwise_weight,
                'ndcg_weight': self.ndcg_weight,
            })
            return config


# Register losses when module is imported
_register_builtin_losses()
