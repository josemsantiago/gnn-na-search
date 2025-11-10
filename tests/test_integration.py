"""
Integration tests for end-to-end pipeline.

Tests the complete workflow from data loading to architecture search.
"""

import pytest
import torch
import numpy as np
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

from gnn_nas.data.graph_converter import architecture_to_graph
from gnn_nas.models import GINPredictor
from gnn_nas.training import Trainer
from gnn_nas.training.metrics import compute_metrics
from gnn_nas.search import ArchitecturePredictor, RandomSearch


@pytest.mark.integration
class TestEndToEndPipeline:
    """Test complete pipeline integration."""

    def test_graph_to_prediction_pipeline(self):
        """Test pipeline from graph creation to prediction."""
        # Create architecture
        adjacency = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        # Convert to graph
        graph = architecture_to_graph(adjacency, operations, target=0.95)

        # Create model
        model = GINPredictor(input_dim=graph.x.shape[1], hidden_dim=32, num_layers=3)

        # Forward pass
        output = model(graph)

        # Verify output
        assert output.shape == (1, 1)
        assert not torch.isnan(output).any()

    def test_training_pipeline(self):
        """Test training pipeline with synthetic data."""
        # Create synthetic dataset
        graphs = []
        for i in range(50):
            adjacency = np.array([
                [0, 1, 0],
                [0, 0, 1],
                [0, 0, 0]
            ], dtype=np.int32)
            operations = ['input', 'conv1x1-bn-relu', 'output']
            target = 0.5 + 0.01 * i  # Linearly increasing

            graph = architecture_to_graph(adjacency, operations, target=target)
            graphs.append(graph)

        # Split data
        train_graphs = graphs[:30]
        val_graphs = graphs[30:40]
        test_graphs = graphs[40:]

        # Create loaders
        train_loader = DataLoader(train_graphs, batch_size=10, shuffle=True)
        val_loader = DataLoader(val_graphs, batch_size=10)
        test_loader = DataLoader(test_graphs, batch_size=10)

        # Create model
        input_dim = train_graphs[0].x.shape[1]
        model = GINPredictor(input_dim=input_dim, hidden_dim=32, num_layers=3)

        # Create trainer
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr=0.01,
            checkpoint_dir='/tmp/gnn_nas_test/checkpoints',
            log_dir='/tmp/gnn_nas_test/logs',
            experiment_name='test',
            early_stopping_patience=None,
        )

        # Train for a few epochs
        history = trainer.train(num_epochs=5)

        # Verify training worked
        assert 'train_history' in history
        assert 'val_history' in history
        assert len(history['train_history']['train_loss']) == 5

    def test_prediction_and_search(self):
        """Test prediction and architecture search."""
        # Create and train a simple model
        train_graphs = []
        for i in range(20):
            adjacency = np.array([[0, 1], [0, 0]], dtype=np.int32)
            operations = ['input', 'output']
            target = np.random.rand()

            graph = architecture_to_graph(adjacency, operations, target=target)
            train_graphs.append(graph)

        input_dim = train_graphs[0].x.shape[1]
        model = GINPredictor(input_dim=input_dim, hidden_dim=16, num_layers=2)

        # Quick training
        loader = DataLoader(train_graphs, batch_size=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()

        for epoch in range(10):
            for batch in loader:
                optimizer.zero_grad()
                output = model(batch)
                loss = criterion(output, batch.y)
                loss.backward()
                optimizer.step()

        # Test prediction
        model.eval()
        predictor = ArchitecturePredictor(model)

        test_adj = np.array([[0, 1], [0, 0]], dtype=np.int32)
        test_ops = ['input', 'output']

        predicted_perf = predictor.predict(test_adj, test_ops)
        assert isinstance(predicted_perf, float)
        assert not np.isnan(predicted_perf)

        # Test search
        search = RandomSearch(predictor, num_samples=5, seed=42)
        best_adj, best_ops, best_fitness, history = search.search()

        assert len(best_ops) >= 2
        assert best_fitness is not None
        assert len(history['all_fitness']) == 5

    def test_batch_processing(self):
        """Test batch processing of graphs."""
        # Create multiple graphs
        graphs = []
        for i in range(10):
            adjacency = np.array([
                [0, 1, 0],
                [0, 0, 1],
                [0, 0, 0]
            ], dtype=np.int32)
            operations = ['input', 'conv1x1-bn-relu', 'output']
            target = 0.8 + 0.01 * i

            graph = architecture_to_graph(adjacency, operations, target=target)
            graphs.append(graph)

        # Batch graphs
        batch = Batch.from_data_list(graphs)

        # Create model and process batch
        model = GINPredictor(input_dim=graphs[0].x.shape[1], hidden_dim=32, num_layers=3)
        outputs = model(batch)

        # Verify batch processing
        assert outputs.shape == (10, 1)
        assert not torch.isnan(outputs).any()

    def test_metrics_on_predictions(self):
        """Test metrics computation on model predictions."""
        # Create test data
        graphs = []
        targets_list = []

        for i in range(30):
            adjacency = np.array([[0, 1], [0, 0]], dtype=np.int32)
            operations = ['input', 'output']
            target = 0.5 + 0.01 * i

            graph = architecture_to_graph(adjacency, operations, target=target)
            graphs.append(graph)
            targets_list.append(target)

        # Create model
        model = GINPredictor(input_dim=graphs[0].x.shape[1], hidden_dim=16, num_layers=2)
        model.eval()

        # Get predictions
        predictions = []
        targets = []

        with torch.no_grad():
            for graph in graphs:
                pred = model(graph).item()
                predictions.append(pred)
                targets.append(graph.y.item())

        predictions = np.array(predictions)
        targets = np.array(targets)

        # Compute metrics
        metrics = compute_metrics(predictions, targets)

        # Verify metrics exist and are valid
        assert 'mse' in metrics
        assert 'spearman' in metrics
        assert not np.isnan(metrics['mse'])
        assert not np.isnan(metrics['spearman'])


@pytest.mark.integration
class TestDataFlowIntegrity:
    """Test data flow integrity through the system."""

    def test_gradient_accumulation(self):
        """Test that gradients accumulate correctly."""
        # Create graph
        graph = architecture_to_graph(
            np.array([[0, 1], [0, 0]], dtype=np.int32),
            ['input', 'output'],
            target=0.9
        )

        model = GINPredictor(input_dim=graph.x.shape[1], hidden_dim=16, num_layers=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()

        # First step
        optimizer.zero_grad()
        output1 = model(graph)
        loss1 = criterion(output1, graph.y)
        loss1.backward()

        # Save first gradients
        first_grads = [p.grad.clone() if p.grad is not None else None
                      for p in model.parameters()]

        # Second step (accumulate)
        output2 = model(graph)
        loss2 = criterion(output2, graph.y)
        loss2.backward()

        # Check accumulation
        for param, first_grad in zip(model.parameters(), first_grads):
            if first_grad is not None and param.grad is not None:
                # Gradient should have accumulated
                assert not torch.allclose(param.grad, first_grad)

    def test_model_state_consistency(self):
        """Test model state remains consistent."""
        graph = architecture_to_graph(
            np.array([[0, 1], [0, 0]], dtype=np.int32),
            ['input', 'output'],
            target=0.9
        )

        model = GINPredictor(input_dim=graph.x.shape[1], hidden_dim=16, num_layers=2)

        # Train mode
        model.train()
        assert model.training

        # Eval mode
        model.eval()
        assert not model.training

    def test_reproducibility_with_seed(self):
        """Test reproducibility with random seeds."""
        def run_training(seed):
            torch.manual_seed(seed)
            np.random.seed(seed)

            graph = architecture_to_graph(
                np.array([[0, 1], [0, 0]], dtype=np.int32),
                ['input', 'output'],
                target=0.9
            )

            model = GINPredictor(input_dim=graph.x.shape[1], hidden_dim=16, num_layers=2)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = torch.nn.MSELoss()

            for _ in range(5):
                optimizer.zero_grad()
                output = model(graph)
                loss = criterion(output, graph.y)
                loss.backward()
                optimizer.step()

            return model.state_dict()

        # Run twice with same seed
        state1 = run_training(42)
        state2 = run_training(42)

        # Should be identical
        for key in state1.keys():
            assert torch.allclose(state1[key], state2[key]), f"Mismatch in {key}"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-m', 'integration'])
