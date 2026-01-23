"""
Model Registry for GNN-NAS.

This module provides a centralized registry for all GNN model architectures,
enabling easy model creation, discovery, and configuration management.

Author: Jose Santiago Echevarria
"""

from typing import Dict, Type, Any, Optional, List, Callable
import logging

from gnn_nas.models.base import BaseGNNPredictor
from gnn_nas.exceptions import ModelConfigurationError

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Central registry for GNN model architectures.

    The registry provides:
    - Registration of new model types
    - Factory methods for model creation
    - Model discovery and enumeration
    - Default configuration management

    Example:
        >>> # Register a custom model
        >>> @ModelRegistry.register('my_gnn')
        ... class MyGNNPredictor(BaseGNNPredictor):
        ...     pass

        >>> # Create a model by name
        >>> model = ModelRegistry.create('gin', input_dim=11, hidden_dim=128)

        >>> # List available models
        >>> print(ModelRegistry.list_models())
    """

    _registry: Dict[str, Type[BaseGNNPredictor]] = {}
    _defaults: Dict[str, Dict[str, Any]] = {}
    _descriptions: Dict[str, str] = {}

    @classmethod
    def register(
        cls,
        name: str,
        default_config: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> Callable:
        """
        Decorator to register a model class.

        Args:
            name: Unique identifier for the model
            default_config: Default configuration for this model type
            description: Human-readable description of the model

        Returns:
            Decorator function

        Example:
            >>> @ModelRegistry.register('gin', description='Graph Isomorphism Network')
            ... class GINPredictor(BaseGNNPredictor):
            ...     pass
        """
        def decorator(model_class: Type[BaseGNNPredictor]) -> Type[BaseGNNPredictor]:
            if name in cls._registry:
                logger.warning(f"Model '{name}' already registered, overwriting")

            cls._registry[name] = model_class
            cls._defaults[name] = default_config or {}
            cls._descriptions[name] = description or model_class.__doc__ or ""

            logger.debug(f"Registered model: {name} -> {model_class.__name__}")
            return model_class

        return decorator

    @classmethod
    def register_model(
        cls,
        name: str,
        model_class: Type[BaseGNNPredictor],
        default_config: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> None:
        """
        Register a model class directly (non-decorator version).

        Args:
            name: Unique identifier for the model
            model_class: The model class to register
            default_config: Default configuration for this model type
            description: Human-readable description
        """
        if name in cls._registry:
            logger.warning(f"Model '{name}' already registered, overwriting")

        cls._registry[name] = model_class
        cls._defaults[name] = default_config or {}
        cls._descriptions[name] = description or model_class.__doc__ or ""

    @classmethod
    def create(
        cls,
        name: str,
        **kwargs
    ) -> BaseGNNPredictor:
        """
        Create a model instance by name.

        Args:
            name: Model identifier (e.g., 'gin', 'gat', 'gcn')
            **kwargs: Model configuration parameters

        Returns:
            Instantiated model

        Raises:
            ModelConfigurationError: If model name is not registered
        """
        # Normalize name
        name_lower = name.lower()

        if name_lower not in cls._registry:
            raise ModelConfigurationError(
                parameter='model_name',
                value=name,
                reason=f"Unknown model type",
                valid_values=list(cls._registry.keys()),
            )

        model_class = cls._registry[name_lower]

        # Merge default config with provided kwargs
        config = cls._defaults[name_lower].copy()
        config.update(kwargs)

        logger.debug(f"Creating model '{name}' with config: {config}")

        try:
            return model_class(**config)
        except TypeError as e:
            raise ModelConfigurationError(
                parameter='model_config',
                value=config,
                reason=f"Invalid configuration: {e}",
            )

    @classmethod
    def get_class(cls, name: str) -> Type[BaseGNNPredictor]:
        """
        Get model class by name without instantiating.

        Args:
            name: Model identifier

        Returns:
            Model class

        Raises:
            ModelConfigurationError: If model not found
        """
        name_lower = name.lower()
        if name_lower not in cls._registry:
            raise ModelConfigurationError(
                parameter='model_name',
                value=name,
                reason="Unknown model type",
                valid_values=list(cls._registry.keys()),
            )
        return cls._registry[name_lower]

    @classmethod
    def list_models(cls) -> List[str]:
        """
        List all registered model names.

        Returns:
            List of registered model identifiers
        """
        return list(cls._registry.keys())

    @classmethod
    def get_description(cls, name: str) -> str:
        """
        Get description for a model.

        Args:
            name: Model identifier

        Returns:
            Model description string
        """
        return cls._descriptions.get(name.lower(), "No description available")

    @classmethod
    def get_default_config(cls, name: str) -> Dict[str, Any]:
        """
        Get default configuration for a model.

        Args:
            name: Model identifier

        Returns:
            Default configuration dictionary
        """
        return cls._defaults.get(name.lower(), {}).copy()

    @classmethod
    def get_info(cls) -> Dict[str, Dict[str, Any]]:
        """
        Get information about all registered models.

        Returns:
            Dictionary mapping model names to their info
        """
        return {
            name: {
                'class': model_class.__name__,
                'description': cls._descriptions.get(name, ""),
                'defaults': cls._defaults.get(name, {}),
            }
            for name, model_class in cls._registry.items()
        }

    @classmethod
    def clear(cls) -> None:
        """Clear all registrations (mainly for testing)."""
        cls._registry.clear()
        cls._defaults.clear()
        cls._descriptions.clear()


def create_model(name: str, **kwargs) -> BaseGNNPredictor:
    """
    Convenience function to create a model.

    This is a shortcut for ModelRegistry.create().

    Args:
        name: Model type ('gin', 'gat', 'gcn')
        **kwargs: Model configuration

    Returns:
        Instantiated model
    """
    return ModelRegistry.create(name, **kwargs)


def list_available_models() -> List[str]:
    """
    List all available model types.

    Returns:
        List of model names
    """
    return ModelRegistry.list_models()


# =============================================================================
# Register Built-in Models
# =============================================================================

def _register_builtin_models():
    """Register all built-in GNN models."""
    # Import here to avoid circular imports
    from gnn_nas.models.gin import GINPredictor
    from gnn_nas.models.gat import GATPredictor
    from gnn_nas.models.gcn import GCNPredictor

    ModelRegistry.register_model(
        'gin',
        GINPredictor,
        default_config={
            'hidden_dim': 128,
            'num_layers': 5,
            'dropout': 0.1,
            'pooling': 'mean',
            'eps': 0.0,
            'train_eps': True,
            'mlp_layers': 2,
        },
        description=(
            "Graph Isomorphism Network (GIN) - Maximally expressive among "
            "1-WL equivalent GNNs. Uses sum aggregation with learnable epsilon. "
            "Reference: Xu et al., 'How Powerful are Graph Neural Networks?' (ICLR 2019)"
        ),
    )

    ModelRegistry.register_model(
        'gat',
        GATPredictor,
        default_config={
            'hidden_dim': 128,
            'num_layers': 4,
            'dropout': 0.1,
            'pooling': 'mean',
            'num_heads': 4,
            'concat_heads': True,
            'attention_dropout': 0.1,
        },
        description=(
            "Graph Attention Network (GAT) - Uses multi-head attention to "
            "learn adaptive edge weights. Good for heterogeneous graphs. "
            "Reference: Veličković et al., 'Graph Attention Networks' (ICLR 2018)"
        ),
    )

    ModelRegistry.register_model(
        'gcn',
        GCNPredictor,
        default_config={
            'hidden_dim': 128,
            'num_layers': 4,
            'dropout': 0.1,
            'pooling': 'mean',
            'improved': True,
            'add_self_loops': True,
            'normalize': True,
        },
        description=(
            "Graph Convolutional Network (GCN) - Classic spectral-based GNN. "
            "Simple and efficient baseline with normalized adjacency. "
            "Reference: Kipf & Welling, 'Semi-Supervised Classification with GCNs' (ICLR 2017)"
        ),
    )

    # Also register by full class name for checkpoint compatibility
    ModelRegistry.register_model('ginpredictor', GINPredictor)
    ModelRegistry.register_model('gatpredictor', GATPredictor)
    ModelRegistry.register_model('gcnpredictor', GCNPredictor)


# Register models when module is imported
_register_builtin_models()
