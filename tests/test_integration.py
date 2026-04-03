"""
Integration tests for the FORGE framework.

Tests the complete workflow from graph creation to prediction and evaluation.
"""

import pytest
import torch
import numpy as np
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

from gnn_nas.data.graph_converter import architecture_to_graph
from gnn_nas.models import FOIPredictor, GINPredictor
from gnn_nas.training.metrics import compute_metrics


@pytest.mark.integration
class TestEndToEndPipeline:
    """Test complete pipeline integration."""

    def test_graph_to_prediction_pipeline(self):
        """Test pipeline from graph creation to prediction."""
        adjacency = np.array([
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=np.int32)
        operations = ['input', 'conv1x1-bn-relu', 'output']

        graph = architecture_to_graph(adjacency, operations, target=0.95)

        # Test with FOIPredictor (FOI v1, op-only features)
        model = FOIPredictor(input_dim=graph.x.shape[1], hidden_dim=32, num_layers=3)
        model.eval()
        output = model(graph)

        assert output.shape == (1, 1)
        assert not torch.isnan(output).any()

    def test_foi_training_pipeline(self):
        """Test FOIPredictor (FOI v1) training with synthetic data."""
        graphs = []
        for i in range(50):
            adjacency = np.array([
                [0, 1, 0],
                [0, 0, 1],
                [0, 0, 0]
            ], dtype=np.int32)
            operations = ['input', 'conv1x1-bn-relu', 'output']
            target = 0.5 + 0.01 * i

            graph = architecture_to_graph(adjacency, operations, target=target)
            graphs.append(graph)

        train_graphs = graphs[:30]
        val_graphs = graphs[30:40]

        train_loader = DataLoader(train_graphs, batch_size=10, shuffle=True)

        model = FOIPredictor(
            input_dim=train_graphs[0].x.shape[1],
            hidden_dim=32,
            num_layers=3,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()

        # Train for a few epochs
        losses = []
        for epoch in range(5):
            model.train()
            epoch_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                output = model(batch).squeeze()
                loss = criterion(output, batch.y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            losses.append(epoch_loss)

        # Verify training progressed
        assert len(losses) == 5
        assert all(isinstance(l, float) for l in losses)

    def test_batch_processing(self):
        """Test batch processing of graphs."""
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

        batch = Batch.from_data_list(graphs)

        model = FOIPredictor(
            input_dim=graphs[0].x.shape[1],
            hidden_dim=32,
            num_layers=3,
        )
        outputs = model(batch)

        assert outputs.shape == (10, 1)
        assert not torch.isnan(outputs).any()

    def test_metrics_on_predictions(self):
        """Test metrics computation on model predictions."""
        graphs = []
        for i in range(30):
            adjacency = np.array([[0, 1], [0, 0]], dtype=np.int32)
            operations = ['input', 'output']
            target = 0.5 + 0.01 * i

            graph = architecture_to_graph(adjacency, operations, target=target)
            graphs.append(graph)

        model = FOIPredictor(
            input_dim=graphs[0].x.shape[1],
            hidden_dim=16,
            num_layers=2,
        )
        model.eval()

        predictions = []
        targets = []

        with torch.no_grad():
            for graph in graphs:
                pred = model(graph).item()
                predictions.append(pred)
                targets.append(graph.y.item())

        predictions = np.array(predictions)
        targets = np.array(targets)

        metrics = compute_metrics(predictions, targets)

        assert 'mse' in metrics
        assert 'spearman' in metrics
        assert isinstance(metrics['mse'], (int, float, np.floating))


@pytest.mark.integration
class TestDataFlowIntegrity:
    """Test data flow integrity through the system."""

    def test_gradient_accumulation(self):
        """Test that gradients accumulate correctly."""
        graphs = [
            architecture_to_graph(
                np.array([[0, 1], [0, 0]], dtype=np.int32),
                ['input', 'output'],
                target=0.9
            )
            for _ in range(2)
        ]
        batch = Batch.from_data_list(graphs)

        model = FOIPredictor(
            input_dim=batch.x.shape[1],
            hidden_dim=16,
            num_layers=2,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()

        optimizer.zero_grad()
        output1 = model(batch)
        loss1 = criterion(output1.squeeze(), batch.y)
        loss1.backward()

        first_grads = [p.grad.clone() if p.grad is not None else None
                      for p in model.parameters()]

        output2 = model(batch)
        loss2 = criterion(output2.squeeze(), batch.y)
        loss2.backward()

        for param, first_grad in zip(model.parameters(), first_grads):
            if first_grad is not None and param.grad is not None:
                assert not torch.allclose(param.grad, first_grad)

    def test_model_state_consistency(self):
        """Test model state remains consistent."""
        graph = architecture_to_graph(
            np.array([[0, 1], [0, 0]], dtype=np.int32),
            ['input', 'output'],
            target=0.9
        )

        model = FOIPredictor(
            input_dim=graph.x.shape[1],
            hidden_dim=16,
            num_layers=2,
        )

        model.train()
        assert model.training

        model.eval()
        assert not model.training

    def test_reproducibility_with_seed(self):
        """Test reproducibility with random seeds."""
        def run_training(seed):
            torch.manual_seed(seed)
            np.random.seed(seed)

            graphs = [
                architecture_to_graph(
                    np.array([[0, 1], [0, 0]], dtype=np.int32),
                    ['input', 'output'],
                    target=0.9
                )
                for _ in range(2)
            ]
            batch = Batch.from_data_list(graphs)

            model = FOIPredictor(
                input_dim=batch.x.shape[1],
                hidden_dim=16,
                num_layers=2,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = torch.nn.MSELoss()

            for _ in range(5):
                optimizer.zero_grad()
                output = model(batch)
                loss = criterion(output.squeeze(), batch.y)
                loss.backward()
                optimizer.step()

            return model.state_dict()

        state1 = run_training(42)
        state2 = run_training(42)

        for key in state1.keys():
            assert torch.allclose(state1[key], state2[key]), f"Mismatch in {key}"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-m', 'integration'])
