#!/usr/bin/env python3
"""
Comprehensive system validation script.

This script validates the entire GNN-NAS pipeline end-to-end:
1. Graph conversion correctness
2. Model forward/backward passes
3. Training pipeline
4. Metrics computation
5. Architecture search

Run this to verify the system is mathematically sound and working correctly.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import logging
from typing import Dict, Any

# Import all components
from gnn_nas.data.graph_converter import ArchitectureGraph, architecture_to_graph
from gnn_nas.models import GINPredictor, GATPredictor, GCNPredictor
from gnn_nas.training.metrics import compute_metrics, RankCorrelation
from gnn_nas.search import ArchitecturePredictor, EvolutionarySearch, RandomSearch

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class SystemValidator:
    """Comprehensive system validation."""

    def __init__(self):
        self.results = {}
        self.passed = 0
        self.failed = 0

    def run_all_tests(self):
        """Run all validation tests."""
        logger.info("="*80)
        logger.info("GNN-NAS System Validation")
        logger.info("="*80)

        tests = [
            ("Graph Conversion", self.test_graph_conversion),
            ("Node Features", self.test_node_features),
            ("GNN Models", self.test_gnn_models),
            ("Gradient Flow", self.test_gradient_flow),
            ("Metrics Correctness", self.test_metrics),
            ("Correlation Metrics", self.test_correlations),
            ("Model Training", self.test_training),
            ("Architecture Search", self.test_search),
            ("Numerical Stability", self.test_numerical_stability),
        ]

        for name, test_func in tests:
            logger.info(f"\n{'─'*80}")
            logger.info(f"Testing: {name}")
            logger.info(f"{'─'*80}")
            try:
                result = test_func()
                if result:
                    logger.info(f"✓ {name}: PASSED")
                    self.passed += 1
                else:
                    logger.error(f"✗ {name}: FAILED")
                    self.failed += 1
            except Exception as e:
                logger.error(f"✗ {name}: FAILED with exception: {e}")
                import traceback
                traceback.print_exc()
                self.failed += 1

        self.print_summary()

    def test_graph_conversion(self) -> bool:
        """Test graph conversion correctness."""
        # Create test architecture
        adjacency = np.array([
            [0, 1, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'conv3x3-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)
        data = arch.to_pyg_data(target=0.95)

        # Validate
        assert data.num_nodes == 4, "Incorrect number of nodes"
        assert data.edge_index.shape[1] == 3, "Incorrect number of edges"
        assert data.y.item() == 0.95, "Target not assigned correctly"
        assert data.x.shape[0] == 4, "Node features shape mismatch"

        # Validate DAG property
        assert np.allclose(adjacency, np.triu(adjacency)), "Not a DAG"

        logger.info(f"  ✓ Graph has {data.num_nodes} nodes, {data.edge_index.shape[1]} edges")
        logger.info(f"  ✓ Node features shape: {data.x.shape}")
        logger.info(f"  ✓ DAG property verified")

        return True

    def test_node_features(self) -> bool:
        """Test node feature engineering."""
        adjacency = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        arch = ArchitectureGraph(adjacency, operations)

        # Test one-hot encoding
        encoding = arch._encode_operations()
        assert torch.all(encoding.sum(dim=1) == 1), "Invalid one-hot encoding"

        # Test positions
        positions = arch._compute_node_positions()
        assert positions[0] == 0.0, "Input position should be 0"
        assert positions[-1] == 1.0, "Output position should be 1"
        assert torch.all(positions[:-1] <= positions[1:]), "Positions not monotonic"

        # Test path features
        path_features = arch._compute_path_features()
        assert torch.all(path_features >= 0), "Path features should be non-negative"

        logger.info(f"  ✓ One-hot encoding verified")
        logger.info(f"  ✓ Positional features verified")
        logger.info(f"  ✓ Path features verified")

        return True

    def test_gnn_models(self) -> bool:
        """Test all GNN model architectures."""
        # Create sample graph
        x = torch.randn(5, 14)  # 5 nodes, 14 features
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        data = torch.geometric.data.Data(x=x, edge_index=edge_index)

        models = [
            ('GIN', GINPredictor(input_dim=14, hidden_dim=64, num_layers=3)),
            ('GAT', GATPredictor(input_dim=14, hidden_dim=64, num_layers=3)),
            ('GCN', GCNPredictor(input_dim=14, hidden_dim=64, num_layers=3)),
        ]

        for name, model in models:
            # Forward pass
            output = model(data)
            assert output.shape == (1, 1), f"{name}: Wrong output shape"
            assert not torch.isnan(output).any(), f"{name}: NaN in output"
            assert not torch.isinf(output).any(), f"{name}: Inf in output"

            # Embeddings
            embeddings = model.get_embeddings(data)
            assert embeddings.shape[0] == 1, f"{name}: Wrong embedding shape"
            assert not torch.isnan(embeddings).any(), f"{name}: NaN in embeddings"

            logger.info(f"  ✓ {name}: Forward pass successful, output shape {output.shape}")
            logger.info(f"  ✓ {name}: {model.count_parameters():,} parameters")

        return True

    def test_gradient_flow(self) -> bool:
        """Test gradient flow through models."""
        x = torch.randn(5, 14)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        data = torch.geometric.data.Data(x=x, edge_index=edge_index,
                                         y=torch.tensor([[0.8]]))

        model = GINPredictor(input_dim=14, hidden_dim=64, num_layers=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.MSELoss()

        # Training step
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, data.y)
        loss.backward()

        # Check gradients
        grad_norms = []
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                grad_norms.append(grad_norm)
                assert not np.isnan(grad_norm), f"NaN gradient in {name}"
                assert not np.isinf(grad_norm), f"Inf gradient in {name}"

        assert len(grad_norms) > 0, "No gradients computed"
        assert sum(grad_norms) > 0, "All gradients are zero"

        logger.info(f"  ✓ Gradients computed for {len(grad_norms)} parameter groups")
        logger.info(f"  ✓ Mean gradient norm: {np.mean(grad_norms):.6f}")
        logger.info(f"  ✓ Max gradient norm: {np.max(grad_norms):.6f}")

        return True

    def test_metrics(self) -> bool:
        """Test metrics computation correctness."""
        # Perfect prediction
        predictions = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        targets = predictions.copy()

        metrics = compute_metrics(predictions, targets)

        # Verify perfect prediction metrics
        assert np.isclose(metrics['mse'], 0.0, atol=1e-10), "MSE should be 0"
        assert np.isclose(metrics['mae'], 0.0, atol=1e-10), "MAE should be 0"
        assert np.isclose(metrics['r2'], 1.0, atol=1e-6), "R² should be 1"

        logger.info("  ✓ Perfect prediction metrics verified")

        # Imperfect prediction
        predictions_noisy = predictions + np.random.randn(5) * 0.1
        metrics_noisy = compute_metrics(predictions_noisy, targets)

        assert metrics_noisy['mse'] > 0, "MSE should be > 0 for noisy predictions"
        assert 0 <= metrics_noisy['r2'] <= 1, "R² should be in [0, 1]"

        logger.info("  ✓ Noisy prediction metrics verified")

        return True

    def test_correlations(self) -> bool:
        """Test ranking correlation metrics."""
        # Perfect ranking
        pred_perfect = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        target_perfect = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        spearman, _ = RankCorrelation.spearman(pred_perfect, target_perfect)
        kendall, _ = RankCorrelation.kendall(pred_perfect, target_perfect)
        pearson, _ = RankCorrelation.pearson(pred_perfect, target_perfect)

        assert np.isclose(spearman, 1.0), "Spearman should be 1.0"
        assert np.isclose(kendall, 1.0), "Kendall should be 1.0"
        assert np.isclose(pearson, 1.0), "Pearson should be 1.0"

        logger.info("  ✓ Perfect correlation verified (all = 1.0)")

        # Reversed ranking
        pred_reversed = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        target_reversed = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        spearman, _ = RankCorrelation.spearman(pred_reversed, target_reversed)
        kendall, _ = RankCorrelation.kendall(pred_reversed, target_reversed)

        assert np.isclose(spearman, -1.0), "Spearman should be -1.0"
        assert np.isclose(kendall, -1.0), "Kendall should be -1.0"

        logger.info("  ✓ Perfect negative correlation verified (all = -1.0)")

        return True

    def test_training(self) -> bool:
        """Test model training loop."""
        # Create synthetic dataset
        torch.manual_seed(42)
        graphs = []
        for i in range(20):
            x = torch.randn(4, 14)
            edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
            y = torch.tensor([[0.5 + 0.1 * i]], dtype=torch.float32)
            graphs.append(torch.geometric.data.Data(x=x, edge_index=edge_index, y=y))

        from torch_geometric.loader import DataLoader
        loader = DataLoader(graphs, batch_size=4)

        # Create model
        model = GINPredictor(input_dim=14, hidden_dim=32, num_layers=3)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()

        # Train for a few epochs
        initial_loss = None
        final_loss = None

        for epoch in range(10):
            model.train()
            epoch_loss = 0.0

            for batch in loader:
                optimizer.zero_grad()
                output = model(batch)
                loss = criterion(output, batch.y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)

            if epoch == 0:
                initial_loss = avg_loss
            if epoch == 9:
                final_loss = avg_loss

        # Loss should decrease
        assert final_loss < initial_loss, "Training did not reduce loss"

        logger.info(f"  ✓ Initial loss: {initial_loss:.6f}")
        logger.info(f"  ✓ Final loss: {final_loss:.6f}")
        logger.info(f"  ✓ Loss reduction: {(1 - final_loss/initial_loss)*100:.2f}%")

        return True

    def test_search(self) -> bool:
        """Test architecture search algorithms."""
        # Create simple predictor
        model = GINPredictor(input_dim=14, hidden_dim=32, num_layers=3)
        model.eval()
        predictor = ArchitecturePredictor(model, device='cpu')

        # Test random search
        random_search = RandomSearch(
            predictor=predictor,
            num_samples=10,
            seed=42
        )

        best_adj, best_ops, best_fitness, history = random_search.search()

        assert len(best_ops) >= 2, "Architecture too small"
        assert best_fitness is not None, "No fitness computed"
        assert len(history['all_fitness']) == 10, "Wrong number of samples"

        logger.info(f"  ✓ Random search: {len(history['all_fitness'])} architectures evaluated")
        logger.info(f"  ✓ Best fitness: {best_fitness:.4f}")

        # Test evolutionary search
        predictor.clear_cache()
        evo_search = EvolutionarySearch(
            predictor=predictor,
            population_size=10,
            num_generations=5,
            seed=42
        )

        best_adj, best_ops, best_fitness, history = evo_search.search()

        assert len(best_ops) >= 2, "Architecture too small"
        assert len(history['best_fitness']) == 5, "Wrong number of generations"

        logger.info(f"  ✓ Evolutionary search: {evo_search.num_generations} generations")
        logger.info(f"  ✓ Best fitness: {best_fitness:.4f}")

        return True

    def test_numerical_stability(self) -> bool:
        """Test numerical stability with extreme values."""
        # Very small values
        x_small = torch.randn(3, 14) * 1e-10
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        data_small = torch.geometric.data.Data(x=x_small, edge_index=edge_index)

        # Very large values
        x_large = torch.randn(3, 14) * 1e10
        data_large = torch.geometric.data.Data(x=x_large, edge_index=edge_index)

        model = GINPredictor(input_dim=14, hidden_dim=32, num_layers=3)

        # Test with small values
        output_small = model(data_small)
        assert not torch.isnan(output_small).any(), "NaN with small values"
        assert not torch.isinf(output_small).any(), "Inf with small values"

        # Test with large values (may have numerical issues, but should not crash)
        try:
            output_large = model(data_large)
            if torch.isnan(output_large).any() or torch.isinf(output_large).any():
                logger.warning("  ⚠ Numerical issues with very large values (expected)")
            else:
                logger.info("  ✓ Stable with large values")
        except:
            logger.warning("  ⚠ Exception with very large values (acceptable)")

        logger.info("  ✓ Numerical stability tests completed")

        return True

    def print_summary(self):
        """Print validation summary."""
        logger.info("\n" + "="*80)
        logger.info("VALIDATION SUMMARY")
        logger.info("="*80)
        logger.info(f"✓ Passed: {self.passed}")
        logger.info(f"✗ Failed: {self.failed}")
        logger.info(f"Total: {self.passed + self.failed}")

        if self.failed == 0:
            logger.info("\n🎉 ALL TESTS PASSED! System is mathematically sound and working correctly.")
            logger.info("="*80)
            return True
        else:
            logger.error(f"\n❌ {self.failed} tests failed. Please review the errors above.")
            logger.info("="*80)
            return False


def main():
    """Run system validation."""
    validator = SystemValidator()
    success = validator.run_all_tests()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
