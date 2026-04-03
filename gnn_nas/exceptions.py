"""
GNN-NAS Custom Exceptions and Error Handling.

This module provides a comprehensive exception hierarchy for the GNN-NAS project,
enabling precise error handling, better debugging, and improved user feedback.
All exceptions include detailed context to aid in troubleshooting.

Author: Jose Santiago Echevarria

Exception Hierarchy:
    GNNNASException (base)
    ├── DataError
    │   ├── DataNotFoundError
    │   ├── DataLoadingError
    │   ├── DataValidationError
    │   ├── ArchitectureProcessingError
    │   └── CacheError
    ├── ModelError
    │   ├── ModelConfigurationError
    │   ├── ModelInitializationError
    │   ├── CheckpointError
    │   └── InferenceError
    ├── TrainingError
    │   ├── LossComputationError
    │   ├── GradientError
    │   ├── EarlyStoppingError
    │   └── MetricComputationError
    ├── SearchError
    │   ├── InvalidArchitectureError
    │   ├── SearchConvergenceError
    │   └── ConstraintViolationError
    └── ConfigurationError
        ├── InvalidConfigError
        └── MissingConfigError
"""

from typing import Optional, Any, Dict, List
import traceback
import logging

logger = logging.getLogger(__name__)


class GNNNASException(Exception):
    """
    Base exception for all GNN-NAS errors.

    All custom exceptions inherit from this class, enabling:
    - Consistent error message formatting
    - Contextual information attachment
    - Logging integration
    - Chained exception support

    Attributes:
        message: Human-readable error description
        context: Dictionary of relevant debugging information
        suggestion: Optional suggestion for how to fix the error
    """

    def __init__(
        self,
        message: str,
        context: Optional[Dict[str, Any]] = None,
        suggestion: Optional[str] = None,
        cause: Optional[Exception] = None,
    ):
        """
        Initialize GNN-NAS exception.

        Args:
            message: Main error message
            context: Dictionary with debugging context (e.g., file paths, parameters)
            suggestion: Hint for resolving the error
            cause: Original exception that caused this error
        """
        self.message = message
        self.context = context or {}
        self.suggestion = suggestion
        self.cause = cause

        # Build full message
        full_message = self._format_message()
        super().__init__(full_message)

        # Log the error with context
        self._log_error()

    def _format_message(self) -> str:
        """Format the complete error message."""
        parts = [self.message]

        if self.context:
            context_str = ", ".join(f"{k}={v}" for k, v in self.context.items())
            parts.append(f"Context: {context_str}")

        if self.suggestion:
            parts.append(f"Suggestion: {self.suggestion}")

        if self.cause:
            parts.append(f"Caused by: {type(self.cause).__name__}: {self.cause}")

        return " | ".join(parts)

    def _log_error(self):
        """Log the error with appropriate level."""
        logger.error(f"{self.__class__.__name__}: {self.message}")
        if self.context:
            logger.debug(f"Error context: {self.context}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for serialization."""
        return {
            'type': self.__class__.__name__,
            'message': self.message,
            'context': self.context,
            'suggestion': self.suggestion,
            'cause': str(self.cause) if self.cause else None,
        }


# =============================================================================
# Data Exceptions
# =============================================================================

class DataError(GNNNASException):
    """Base class for data-related errors."""
    pass


class DataNotFoundError(DataError):
    """Raised when required data files are missing."""

    def __init__(
        self,
        path: str,
        data_type: str = "data",
        download_url: Optional[str] = None,
    ):
        context = {'path': path, 'data_type': data_type}
        suggestion = f"Download from: {download_url}" if download_url else None

        super().__init__(
            message=f"{data_type} not found at: {path}",
            context=context,
            suggestion=suggestion,
        )
        self.path = path
        self.download_url = download_url


class DataLoadingError(DataError):
    """Raised when data loading fails."""

    def __init__(
        self,
        message: str,
        file_path: Optional[str] = None,
        cause: Optional[Exception] = None,
    ):
        context = {'file_path': file_path} if file_path else {}

        super().__init__(
            message=message,
            context=context,
            cause=cause,
            suggestion="Check file format and integrity",
        )


class DataValidationError(DataError):
    """Raised when data fails validation checks."""

    def __init__(
        self,
        message: str,
        expected: Any = None,
        actual: Any = None,
        field: Optional[str] = None,
    ):
        context = {}
        if expected is not None:
            context['expected'] = expected
        if actual is not None:
            context['actual'] = actual
        if field:
            context['field'] = field

        super().__init__(
            message=message,
            context=context,
        )


class ArchitectureProcessingError(DataError):
    """Raised when architecture conversion to graph fails."""

    def __init__(
        self,
        arch_hash: str,
        reason: str,
        cause: Optional[Exception] = None,
    ):
        super().__init__(
            message=f"Failed to process architecture {arch_hash}: {reason}",
            context={'arch_hash': arch_hash},
            cause=cause,
        )
        self.arch_hash = arch_hash


class CacheError(DataError):
    """Raised when cache operations fail."""

    def __init__(
        self,
        operation: str,
        cache_path: str,
        cause: Optional[Exception] = None,
    ):
        super().__init__(
            message=f"Cache {operation} failed for: {cache_path}",
            context={'operation': operation, 'cache_path': cache_path},
            cause=cause,
            suggestion="Try deleting the cache directory and reprocessing",
        )


# =============================================================================
# Model Exceptions
# =============================================================================

class ModelError(GNNNASException):
    """Base class for model-related errors."""
    pass


class ModelConfigurationError(ModelError):
    """Raised when model configuration is invalid."""

    def __init__(
        self,
        parameter: str,
        value: Any,
        reason: str,
        valid_values: Optional[List[Any]] = None,
    ):
        context = {'parameter': parameter, 'value': value}
        suggestion = None
        if valid_values:
            suggestion = f"Valid values: {valid_values}"

        super().__init__(
            message=f"Invalid model configuration: {parameter}={value}. {reason}",
            context=context,
            suggestion=suggestion,
        )
        self.parameter = parameter
        self.valid_values = valid_values


class ModelInitializationError(ModelError):
    """Raised when model initialization fails."""

    def __init__(
        self,
        model_type: str,
        reason: str,
        cause: Optional[Exception] = None,
    ):
        super().__init__(
            message=f"Failed to initialize {model_type}: {reason}",
            context={'model_type': model_type},
            cause=cause,
        )


class CheckpointError(ModelError):
    """Raised when checkpoint loading/saving fails."""

    def __init__(
        self,
        operation: str,
        checkpoint_path: str,
        cause: Optional[Exception] = None,
    ):
        suggestion = None
        if operation == 'load':
            suggestion = "Ensure checkpoint was saved with compatible PyTorch version"

        super().__init__(
            message=f"Checkpoint {operation} failed: {checkpoint_path}",
            context={'operation': operation, 'path': checkpoint_path},
            cause=cause,
            suggestion=suggestion,
        )


class InferenceError(ModelError):
    """Raised when model inference fails."""

    def __init__(
        self,
        reason: str,
        input_shape: Optional[tuple] = None,
        cause: Optional[Exception] = None,
    ):
        context = {}
        if input_shape:
            context['input_shape'] = input_shape

        super().__init__(
            message=f"Inference failed: {reason}",
            context=context,
            cause=cause,
        )


# =============================================================================
# Training Exceptions
# =============================================================================

class TrainingError(GNNNASException):
    """Base class for training-related errors."""
    pass


class LossComputationError(TrainingError):
    """Raised when loss computation fails or produces invalid values."""

    def __init__(
        self,
        reason: str,
        epoch: Optional[int] = None,
        batch: Optional[int] = None,
        loss_value: Optional[float] = None,
    ):
        context = {}
        if epoch is not None:
            context['epoch'] = epoch
        if batch is not None:
            context['batch'] = batch
        if loss_value is not None:
            context['loss_value'] = loss_value

        super().__init__(
            message=f"Loss computation error: {reason}",
            context=context,
            suggestion="Check for NaN/Inf in inputs, reduce learning rate, or use gradient clipping",
        )


class GradientError(TrainingError):
    """Raised when gradient computation encounters issues."""

    def __init__(
        self,
        reason: str,
        parameter_name: Optional[str] = None,
        gradient_norm: Optional[float] = None,
    ):
        context = {}
        if parameter_name:
            context['parameter'] = parameter_name
        if gradient_norm is not None:
            context['gradient_norm'] = gradient_norm

        super().__init__(
            message=f"Gradient error: {reason}",
            context=context,
            suggestion="Try gradient clipping, smaller learning rate, or check for exploding gradients",
        )


class EarlyStoppingError(TrainingError):
    """Raised when early stopping conditions are violated."""

    def __init__(
        self,
        reason: str,
        patience: Optional[int] = None,
        best_metric: Optional[float] = None,
        current_metric: Optional[float] = None,
    ):
        context = {}
        if patience is not None:
            context['patience'] = patience
        if best_metric is not None:
            context['best_metric'] = best_metric
        if current_metric is not None:
            context['current_metric'] = current_metric

        super().__init__(
            message=f"Early stopping: {reason}",
            context=context,
        )


class MetricComputationError(TrainingError):
    """Raised when metric computation fails."""

    def __init__(
        self,
        metric_name: str,
        reason: str,
        cause: Optional[Exception] = None,
    ):
        super().__init__(
            message=f"Failed to compute metric '{metric_name}': {reason}",
            context={'metric': metric_name},
            cause=cause,
        )


# =============================================================================
# Search Exceptions
# =============================================================================

class SearchError(GNNNASException):
    """Base class for search-related errors."""
    pass


class InvalidArchitectureError(SearchError):
    """Raised when a generated architecture is invalid."""

    def __init__(
        self,
        reason: str,
        adjacency_matrix: Optional[Any] = None,
        operations: Optional[List[str]] = None,
    ):
        context = {}
        if operations:
            context['operations'] = operations
        if adjacency_matrix is not None:
            context['num_nodes'] = adjacency_matrix.shape[0] if hasattr(adjacency_matrix, 'shape') else 'unknown'

        super().__init__(
            message=f"Invalid architecture: {reason}",
            context=context,
            suggestion="Ensure architecture satisfies NAS-Bench constraints",
        )
        self.adjacency_matrix = adjacency_matrix
        self.operations = operations


class SearchConvergenceError(SearchError):
    """Raised when search fails to converge."""

    def __init__(
        self,
        reason: str,
        generations: Optional[int] = None,
        best_fitness: Optional[float] = None,
    ):
        context = {}
        if generations is not None:
            context['generations'] = generations
        if best_fitness is not None:
            context['best_fitness'] = best_fitness

        super().__init__(
            message=f"Search failed to converge: {reason}",
            context=context,
            suggestion="Try increasing population size, generations, or adjusting mutation rate",
        )
        self.generations = generations
        self.best_fitness = best_fitness


class ConstraintViolationError(SearchError):
    """Raised when search constraints are violated."""

    def __init__(
        self,
        constraint: str,
        value: Any,
        limit: Any,
    ):
        super().__init__(
            message=f"Constraint violation: {constraint}",
            context={'value': value, 'limit': limit},
        )


# =============================================================================
# Configuration Exceptions
# =============================================================================

class ConfigurationError(GNNNASException):
    """Base class for configuration-related errors."""
    pass


class InvalidConfigError(ConfigurationError):
    """Raised when configuration values are invalid."""

    def __init__(
        self,
        config_key: str,
        value: Any,
        reason: str,
    ):
        super().__init__(
            message=f"Invalid configuration '{config_key}': {reason}",
            context={'key': config_key, 'value': value},
        )


class MissingConfigError(ConfigurationError):
    """Raised when required configuration is missing."""

    def __init__(
        self,
        config_key: str,
        config_file: Optional[str] = None,
    ):
        context = {'key': config_key}
        if config_file:
            context['file'] = config_file

        super().__init__(
            message=f"Missing required configuration: {config_key}",
            context=context,
            suggestion=f"Add '{config_key}' to your configuration",
        )


# =============================================================================
# Error Aggregation
# =============================================================================

class ErrorAggregator:
    """
    Collects and summarizes multiple errors during batch processing.

    Useful for data loading where we want to continue processing despite
    individual failures, then report a summary.

    Example:
        >>> aggregator = ErrorAggregator("Data Loading")
        >>> for item in items:
        ...     try:
        ...         process(item)
        ...     except Exception as e:
        ...         aggregator.add(e, context={'item_id': item.id})
        >>> aggregator.raise_if_errors(threshold=0.1)  # Fail if >10% errors
    """

    def __init__(self, operation_name: str):
        """
        Initialize error aggregator.

        Args:
            operation_name: Name of the operation being performed
        """
        self.operation_name = operation_name
        self.errors: List[Dict[str, Any]] = []
        self.total_processed: int = 0

    def add(
        self,
        error: Exception,
        context: Optional[Dict[str, Any]] = None,
    ):
        """Add an error to the collection."""
        self.errors.append({
            'type': type(error).__name__,
            'message': str(error),
            'context': context or {},
        })

    def increment_processed(self):
        """Increment total processed count."""
        self.total_processed += 1

    @property
    def error_count(self) -> int:
        """Return number of errors."""
        return len(self.errors)

    @property
    def has_errors(self) -> bool:
        """Return whether any errors have been recorded."""
        return self.error_count > 0

    @property
    def error_rate(self) -> float:
        """Return error rate as fraction."""
        if self.total_processed == 0:
            return 0.0
        return self.error_count / self.total_processed

    def clear(self):
        """Reset the aggregator, clearing all errors and counts."""
        self.errors.clear()
        self.total_processed = 0

    def get_summary(self) -> Dict[str, Any]:
        """Get error summary."""
        # Group errors by type
        error_types: Dict[str, int] = {}
        for error in self.errors:
            error_type = error['type']
            error_types[error_type] = error_types.get(error_type, 0) + 1

        return {
            'operation': self.operation_name,
            'total_processed': self.total_processed,
            'total_errors': self.error_count,
            'error_count': self.error_count,
            'error_rate': self.error_rate,
            'errors_by_type': error_types,
            'sample_errors': self.errors[:5],  # First 5 for inspection
        }

    def log_summary(self, level: int = logging.WARNING):
        """Log error summary."""
        summary = self.get_summary()

        if self.error_count > 0:
            logger.log(
                level,
                f"{self.operation_name}: {self.error_count}/{self.total_processed} "
                f"errors ({self.error_rate:.2%}). Types: {summary['errors_by_type']}"
            )

    def raise_if_errors(
        self,
        threshold: float = 0.0,
        exception_class: type = DataLoadingError,
    ):
        """
        Raise exception if error rate exceeds threshold.

        Args:
            threshold: Maximum acceptable error rate (0.0 = any error fails)
            exception_class: Exception class to raise
        """
        if self.error_rate > threshold:
            summary = self.get_summary()
            raise exception_class(
                message=f"{self.operation_name} had too many errors: "
                        f"{self.error_count}/{self.total_processed} ({self.error_rate:.2%})",
                cause=None,
            )


# =============================================================================
# Utility Functions
# =============================================================================

def handle_exception(
    exception: Exception,
    log_level: int = logging.ERROR,
    reraise: bool = True,
    wrap_as: Optional[type] = None,
) -> Optional[GNNNASException]:
    """
    Standardized exception handling with logging and optional wrapping.

    Args:
        exception: The exception to handle
        log_level: Logging level for the exception
        reraise: Whether to re-raise the exception
        wrap_as: Optional GNNNASException subclass to wrap the exception

    Returns:
        Wrapped exception if wrap_as is provided and reraise is False

    Raises:
        The original or wrapped exception if reraise is True
    """
    # Log with traceback
    logger.log(log_level, f"Exception: {type(exception).__name__}: {exception}")
    logger.debug(traceback.format_exc())

    # Wrap if requested
    if wrap_as and not isinstance(exception, GNNNASException):
        wrapped = wrap_as(
            message=str(exception),
            cause=exception,
        )
    else:
        wrapped = exception

    if reraise:
        raise wrapped from exception

    return wrapped if isinstance(wrapped, GNNNASException) else None


def format_exception_chain(exception: Exception) -> str:
    """
    Format an exception and its chain of causes for display.

    Args:
        exception: The exception to format

    Returns:
        Formatted string with full exception chain
    """
    parts = []
    current = exception

    while current is not None:
        parts.append(f"{type(current).__name__}: {current}")

        # Get the cause
        if isinstance(current, GNNNASException):
            current = current.cause
        elif current.__cause__:
            current = current.__cause__
        else:
            break

    return " -> ".join(parts)
