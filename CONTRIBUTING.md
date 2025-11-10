# Contributing to GNN-NAS

Thank you for considering contributing to GNN-NAS! This document provides guidelines and instructions for contributing.

## Code of Conduct

This project adheres to a code of conduct. By participating, you are expected to uphold this code.

## How Can I Contribute?

### Reporting Bugs

Before creating bug reports, please check the issue list as you might find out that you don't need to create one. When you are creating a bug report, please include as many details as possible:

- **Use a clear and descriptive title**
- **Describe the exact steps to reproduce the problem**
- **Provide specific examples to demonstrate the steps**
- **Describe the behavior you observed and what behavior you expected**
- **Include screenshots if applicable**
- **Include your environment details** (OS, Python version, CUDA version, etc.)

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, please include:

- **Use a clear and descriptive title**
- **Provide a detailed description of the suggested enhancement**
- **Provide specific examples to demonstrate the steps or mockups**
- **Explain why this enhancement would be useful**

### Pull Requests

1. Fork the repo and create your branch from `main`
2. If you've added code that should be tested, add tests
3. If you've changed APIs, update the documentation
4. Ensure the test suite passes
5. Make sure your code follows the existing style
6. Write a clear commit message

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/gnn-na-search.git
cd gnn-na-search

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## Style Guidelines

### Python Code Style

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use type hints for function signatures
- Maximum line length: 100 characters
- Use docstrings for all public modules, functions, classes, and methods

#### Format with Black

```bash
black gnn_nas/
```

#### Lint with Flake8

```bash
flake8 gnn_nas/
```

#### Type check with MyPy

```bash
mypy gnn_nas/
```

### Docstring Format

Use Google-style docstrings:

```python
def function_with_pep484_type_annotations(param1: int, param2: str) -> bool:
    """
    Brief description of function.

    Longer description if needed.

    Args:
        param1: The first parameter.
        param2: The second parameter.

    Returns:
        The return value. True for success, False otherwise.

    Raises:
        ValueError: If param1 is negative.
    """
    pass
```

### Commit Messages

- Use the present tense ("Add feature" not "Added feature")
- Use the imperative mood ("Move cursor to..." not "Moves cursor to...")
- Limit the first line to 72 characters or less
- Reference issues and pull requests liberally after the first line

Example:
```
Add support for NAS-Bench-201

- Implement NAS-Bench-201 dataset loader
- Add graph conversion for NAS-Bench-201 architectures
- Update documentation

Fixes #123
```

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=gnn_nas --cov-report=html

# Run specific test file
pytest tests/test_models.py

# Run specific test
pytest tests/test_models.py::test_gin_forward
```

### Writing Tests

- Place tests in the `tests/` directory
- Name test files as `test_*.py`
- Name test functions as `test_*`
- Use descriptive test names
- Include docstrings in test functions

Example:
```python
def test_gin_predictor_forward_pass():
    """Test GIN predictor forward pass with sample data."""
    model = GINPredictor(input_dim=10, hidden_dim=64)
    data = create_sample_graph()
    output = model(data)
    assert output.shape == (1, 1)
```

## Documentation

### Building Documentation

Documentation is built with Sphinx:

```bash
cd docs
make html
```

View documentation at `docs/_build/html/index.html`

### Writing Documentation

- Update README.md for user-facing changes
- Update docstrings for API changes
- Add examples for new features
- Include references to papers for new algorithms

## Areas for Contribution

### High Priority

- [ ] Support for NAS-Bench-201 and NAS-Bench-301
- [ ] Reinforcement learning-based search
- [ ] Multi-objective optimization
- [ ] Uncertainty estimation for predictions
- [ ] Transfer learning capabilities

### Medium Priority

- [ ] Additional GNN architectures (GraphSAGE, PNA)
- [ ] More search algorithms (Bayesian optimization, gradient-based)
- [ ] Performance optimizations
- [ ] Better visualization tools
- [ ] Web demo

### Good First Issues

- [ ] Add more unit tests
- [ ] Improve documentation
- [ ] Add more examples/tutorials
- [ ] Fix TODO items in code
- [ ] Improve error messages

## Questions?

Feel free to:
- Open an issue with your question
- Start a discussion in GitHub Discussions
- Reach out to the maintainers

Thank you for contributing!
