"""
Tests for the custom exception hierarchy.

Tests exception creation, error aggregation, and proper error messages.

Author: Jose Santiago Echevarria
"""

import pytest

from gnn_nas.exceptions import (
    GNNNASException,
    DataError,
    DataNotFoundError,
    DataLoadingError,
    DataValidationError,
    ArchitectureProcessingError,
    CacheError,
    ModelError,
    ModelConfigurationError,
    CheckpointError,
    InferenceError,
    TrainingError,
    LossComputationError,
    GradientError,
    SearchError,
    InvalidArchitectureError,
    SearchConvergenceError,
    ErrorAggregator,
)


class TestExceptionHierarchy:
    """Tests for exception class hierarchy."""

    def test_base_exception_inheritance(self):
        """Test that all exceptions inherit from GNNNASException."""
        assert issubclass(DataError, GNNNASException)
        assert issubclass(ModelError, GNNNASException)
        assert issubclass(TrainingError, GNNNASException)
        assert issubclass(SearchError, GNNNASException)

    def test_data_error_hierarchy(self):
        """Test DataError hierarchy."""
        assert issubclass(DataNotFoundError, DataError)
        assert issubclass(DataLoadingError, DataError)
        assert issubclass(DataValidationError, DataError)
        assert issubclass(ArchitectureProcessingError, DataError)
        assert issubclass(CacheError, DataError)

    def test_model_error_hierarchy(self):
        """Test ModelError hierarchy."""
        assert issubclass(ModelConfigurationError, ModelError)
        assert issubclass(CheckpointError, ModelError)
        assert issubclass(InferenceError, ModelError)

    def test_training_error_hierarchy(self):
        """Test TrainingError hierarchy."""
        assert issubclass(LossComputationError, TrainingError)
        assert issubclass(GradientError, TrainingError)

    def test_search_error_hierarchy(self):
        """Test SearchError hierarchy."""
        assert issubclass(InvalidArchitectureError, SearchError)
        assert issubclass(SearchConvergenceError, SearchError)


class TestDataNotFoundError:
    """Tests for DataNotFoundError."""

    def test_basic_creation(self):
        """Test basic error creation."""
        error = DataNotFoundError(path='/path/to/file')
        assert 'path' in str(error).lower() or '/path/to/file' in str(error)

    def test_with_download_url(self):
        """Test error with download URL."""
        error = DataNotFoundError(
            path='/data/file.tfrecord',
            download_url='https://storage.googleapis.com/nasbench/nasbench_full.tfrecord',
        )
        assert 'download' in str(error).lower() or 'storage.googleapis' in str(error)

    def test_attributes(self):
        """Test error attributes."""
        error = DataNotFoundError(path='/test/path')
        assert error.path == '/test/path'


class TestDataValidationError:
    """Tests for DataValidationError."""

    def test_basic_creation(self):
        """Test basic error creation."""
        error = DataValidationError(
            message='batch_size must be positive',
            field='batch_size',
            actual=-1,
            expected='positive integer',
        )
        assert 'batch_size' in str(error)
        assert 'positive' in str(error).lower()

    def test_attributes(self):
        """Test error attributes via context."""
        error = DataValidationError(
            message='learning_rate must be > 0',
            field='learning_rate',
            actual=0,
        )
        assert error.context['field'] == 'learning_rate'
        assert error.context['actual'] == 0


class TestModelConfigurationError:
    """Tests for ModelConfigurationError."""

    def test_basic_creation(self):
        """Test basic error creation."""
        error = ModelConfigurationError(
            parameter='model_name',
            value='invalid',
            reason='Unknown model type',
        )
        assert 'invalid' in str(error)

    def test_with_valid_values(self):
        """Test error with valid values suggestion."""
        error = ModelConfigurationError(
            parameter='pooling',
            value='invalid_pool',
            reason='Unknown pooling method',
            valid_values=['mean', 'sum', 'max'],
        )
        assert error.valid_values == ['mean', 'sum', 'max']

    def test_valid_values_attribute(self):
        """Test valid_values attribute."""
        error = ModelConfigurationError(
            parameter='model',
            value='bad',
            reason='Unknown',
            valid_values=['gin', 'gat', 'gcn'],
        )
        assert error.valid_values == ['gin', 'gat', 'gcn']
        assert error.parameter == 'model'


class TestArchitectureProcessingError:
    """Tests for ArchitectureProcessingError."""

    def test_basic_creation(self):
        """Test basic error creation."""
        error = ArchitectureProcessingError(
            arch_hash='abc123',
            reason='Processing failed',
        )
        assert 'abc123' in str(error)

    def test_with_details(self):
        """Test error attributes."""
        error = ArchitectureProcessingError(
            arch_hash='xyz789',
            reason='Graph conversion failed',
        )
        assert error.arch_hash == 'xyz789'
        assert 'Graph conversion failed' in str(error)


class TestErrorAggregator:
    """Tests for ErrorAggregator."""

    def test_basic_aggregation(self):
        """Test basic error aggregation."""
        agg = ErrorAggregator(operation_name="test")

        agg.add(ValueError("Error 1"))
        agg.add(ValueError("Error 2"))
        agg.add(ValueError("Error 3"))

        assert agg.error_count == 3

    def test_total_tracking(self):
        """Test total count tracking."""
        agg = ErrorAggregator(operation_name="test")

        for i in range(10):
            agg.total_processed += 1
            if i % 3 == 0:
                agg.add(ValueError(f"Error {i}"))

        assert agg.total_processed == 10
        assert agg.error_count == 4  # 0, 3, 6, 9

    def test_error_rate(self):
        """Test error rate calculation."""
        agg = ErrorAggregator(operation_name="test")
        agg.total_processed = 100

        for i in range(20):
            agg.add(ValueError(f"Error {i}"))

        assert agg.error_rate == 0.2

    def test_raise_if_errors_below_threshold(self):
        """Test that no error is raised below threshold."""
        agg = ErrorAggregator(operation_name="test")
        agg.total_processed = 100

        for i in range(5):
            agg.add(ValueError(f"Error {i}"))

        # 5% error rate, 10% threshold - should not raise
        agg.raise_if_errors(threshold=0.1)

    def test_raise_if_errors_above_threshold(self):
        """Test that error is raised above threshold."""
        agg = ErrorAggregator(operation_name="test")
        agg.total_processed = 100

        for i in range(20):
            agg.add(ValueError(f"Error {i}"))

        # 20% error rate, 10% threshold - should raise
        with pytest.raises(DataLoadingError):
            agg.raise_if_errors(threshold=0.1)

    def test_context_tracking(self):
        """Test error context tracking."""
        agg = ErrorAggregator(operation_name="test")

        agg.add(
            ValueError("Test error"),
            context={'arch_index': 42, 'operation': 'convert'},
        )

        assert len(agg.errors) == 1
        assert agg.errors[0]['context']['arch_index'] == 42

    def test_get_summary(self):
        """Test getting error summary."""
        agg = ErrorAggregator(operation_name="test")
        agg.total_processed = 50

        agg.add(ValueError("Error 1"))
        agg.add(TypeError("Error 2"))
        agg.add(ValueError("Error 3"))

        summary = agg.get_summary()

        assert 'total_processed' in summary
        assert 'error_count' in summary
        assert 'error_rate' in summary
        assert summary['total_processed'] == 50
        assert summary['error_count'] == 3

    def test_clear(self):
        """Test clearing aggregator."""
        agg = ErrorAggregator(operation_name="test")
        agg.total_processed = 100
        agg.add(ValueError("Error"))

        agg.clear()

        assert agg.error_count == 0
        assert agg.total_processed == 0
        assert len(agg.errors) == 0

    def test_empty_aggregator(self):
        """Test empty aggregator behavior."""
        agg = ErrorAggregator(operation_name="test")

        assert agg.error_count == 0
        assert agg.error_rate == 0.0
        assert not agg.has_errors

    def test_has_errors_property(self):
        """Test has_errors property."""
        agg = ErrorAggregator(operation_name="test")
        assert not agg.has_errors

        agg.add(ValueError("Error"))
        assert agg.has_errors


class TestExceptionMessages:
    """Test that exception messages are informative."""

    def test_data_not_found_message(self):
        """Test DataNotFoundError message content."""
        error = DataNotFoundError(
            path='/data/nasbench.tfrecord',
            download_url='https://storage.googleapis.com/nasbench',
        )
        msg = str(error)

        # Should contain useful information
        assert '/data/nasbench.tfrecord' in msg or 'nasbench' in msg.lower()

    def test_model_config_message_with_suggestions(self):
        """Test ModelConfigurationError includes suggestions."""
        error = ModelConfigurationError(
            parameter='activation',
            value='sigmoid',
            reason='Not supported',
            valid_values=['relu', 'leaky_relu', 'elu'],
        )

        # The valid values should be accessible
        assert error.valid_values == ['relu', 'leaky_relu', 'elu']
        assert error.parameter == 'activation'

    def test_search_convergence_message(self):
        """Test SearchConvergenceError message."""
        error = SearchConvergenceError(
            reason='Search did not improve',
            generations=50,
            best_fitness=0.85,
        )

        assert error.generations == 50
        assert error.best_fitness == 0.85


class TestExceptionRaising:
    """Test proper exception raising in various scenarios."""

    def test_raise_data_not_found(self):
        """Test raising DataNotFoundError."""
        with pytest.raises(DataNotFoundError) as exc_info:
            raise DataNotFoundError(path='/missing/file.txt')

        assert exc_info.value.path == '/missing/file.txt'

    def test_raise_model_config_error(self):
        """Test raising ModelConfigurationError."""
        with pytest.raises(ModelConfigurationError) as exc_info:
            raise ModelConfigurationError(
                parameter='hidden_dim',
                value=-128,
                reason='Must be positive',
            )

        assert exc_info.value.parameter == 'hidden_dim'

    def test_catch_base_exception(self):
        """Test catching via base exception class."""
        with pytest.raises(GNNNASException):
            raise DataNotFoundError(path='/test')

        with pytest.raises(GNNNASException):
            raise ModelConfigurationError(
                parameter='test',
                value=None,
                reason='test',
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
