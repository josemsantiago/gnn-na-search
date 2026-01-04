"""
Demo: Physics-Inspired Metrics for Neural Architecture Search

This script demonstrates how to compute statistical mechanics-based metrics
for neural architectures and analyze their predictive power.
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gnn_nas.data.graph_converter import ArchitectureGraph
from gnn_nas.physics_metrics import PhysicsMetrics


def create_example_architecture_1():
    """Create a simple example architecture."""
    # 5 nodes: input, 3 operations, output
    adjacency = np.array([
        [0, 1, 1, 0, 0],  # input connects to nodes 1, 2
        [0, 0, 0, 1, 0],  # node 1 connects to node 3
        [0, 0, 0, 1, 0],  # node 2 connects to node 3
        [0, 0, 0, 0, 1],  # node 3 connects to output
        [0, 0, 0, 0, 0],  # output
    ])

    operations = [
        'input',
        'conv3x3-bn-relu',
        'conv3x3-bn-relu',
        'conv1x1-bn-relu',
        'output'
    ]

    return ArchitectureGraph(adjacency, operations)


def create_example_architecture_2():
    """Create a more complex example architecture."""
    # 7 nodes
    adjacency = np.array([
        [0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0],
    ])

    operations = [
        'input',
        'conv3x3-bn-relu',
        'conv3x3-bn-relu',
        'maxpool3x3',
        'conv1x1-bn-relu',
        'conv3x3-bn-relu',
        'output'
    ]

    return ArchitectureGraph(adjacency, operations)


def demo_individual_metrics():
    """Demonstrate computing individual metric categories."""
    print("=" * 80)
    print("DEMO: Individual Physics Metric Categories")
    print("=" * 80)
    print()

    arch = create_example_architecture_1()
    physics = PhysicsMetrics(arch)

    # 1. Free Energy
    print("1. FREE ENERGY METRICS")
    print("-" * 40)
    free_energy = physics.compute_free_energy()
    print(f"   Free Energy: {free_energy:.4f}")
    print(f"   (Lower = better trainability)")
    print()

    # 2. Criticality
    print("2. PHASE TRANSITION / CRITICALITY METRICS")
    print("-" * 40)
    crit_metrics = physics.compute_criticality_metrics()
    for key, value in crit_metrics.items():
        print(f"   {key}: {value:.4f}")
    print(f"   Interpretation: chi ≈ 1.0 means 'edge of chaos' (optimal)")
    print()

    # 3. Spin Glass
    print("3. SPIN GLASS METRICS")
    print("-" * 40)
    sg_metrics = physics.compute_spin_glass_metrics(num_replicas=10)
    for key, value in sg_metrics.items():
        print(f"   {key}: {value:.4f}")
    print(f"   Interpretation: Higher spin_glass_score = more capacity")
    print()

    # 4. Mean Field
    print("4. MEAN FIELD THEORY METRICS")
    print("-" * 40)
    mf_metrics = physics.compute_mean_field_metrics()
    for key, value in mf_metrics.items():
        print(f"   {key}: {value:.4f}")
    print(f"   Interpretation: Higher feature_learning_capacity = better")
    print()

    # 5. Scaling
    print("5. THERMODYNAMIC SCALING METRICS")
    print("-" * 40)
    scaling_metrics = physics.compute_scaling_metrics()
    for key, value in scaling_metrics.items():
        print(f"   {key}: {value:.4f}")
    print(f"   Interpretation: Loss ~ P^(-alpha) * D^(-beta)")
    print()

    # 6. Information
    print("6. INFORMATION-THEORETIC METRICS")
    print("-" * 40)
    info_metrics = physics.compute_information_metrics()
    for key, value in info_metrics.items():
        print(f"   {key}: {value:.4f}")
    print(f"   Interpretation: Higher IB capacity = better compression")
    print()

    # 7. Landscape
    print("7. LOSS LANDSCAPE METRICS")
    print("-" * 40)
    landscape_metrics = physics.compute_landscape_metrics()
    for key, value in landscape_metrics.items():
        print(f"   {key}: {value:.4f}")
    print(f"   Interpretation: Higher flatness = better generalization")
    print()


def demo_compare_architectures():
    """Compare metrics for two different architectures."""
    print("=" * 80)
    print("DEMO: Comparing Two Architectures")
    print("=" * 80)
    print()

    arch1 = create_example_architecture_1()
    arch2 = create_example_architecture_2()

    physics1 = PhysicsMetrics(arch1)
    physics2 = PhysicsMetrics(arch2)

    print("Architecture 1: Simple (5 nodes, depth=3)")
    print("Architecture 2: Complex (7 nodes, depth=4, has pooling)")
    print()

    # Get all metrics
    metrics1 = physics1.compute_all_metrics()
    metrics2 = physics2.compute_all_metrics()

    # Compare key metrics
    print(f"{'Metric':<30} {'Arch 1':>12} {'Arch 2':>12} {'Difference':>12}")
    print("-" * 70)

    key_metrics = [
        'free_energy',
        'criticality_score',
        'spin_glass_score',
        'feature_learning_capacity',
        'alpha',
        'beta',
        'flatness_score',
    ]

    for metric in key_metrics:
        val1 = metrics1.get(metric, 0)
        val2 = metrics2.get(metric, 0)
        diff = val2 - val1
        print(f"{metric:<30} {val1:>12.4f} {val2:>12.4f} {diff:>+12.4f}")

    print()
    print("Interpretation:")
    print("  • Architecture 2 is more complex (lower criticality)")
    print("  • Architecture 2 has higher capacity (higher spin glass score)")
    print("  • Architecture 2 may be sharper (lower flatness)")
    print()


def demo_feature_vector():
    """Demonstrate extracting feature vector for ML."""
    print("=" * 80)
    print("DEMO: Physics Feature Vector for ML Models")
    print("=" * 80)
    print()

    arch = create_example_architecture_1()
    physics = PhysicsMetrics(arch)

    # Get feature vector
    features = physics.get_feature_vector()

    print(f"Feature vector shape: {features.shape}")
    print(f"Number of features: {len(features)}")
    print()
    print("Feature vector:")
    print(features)
    print()
    print("These features can be:")
    print("  1. Added to GNN node features")
    print("  2. Used as global graph features")
    print("  3. Combined with GNN predictions in ensemble")
    print()


def demo_batch_processing():
    """Demonstrate batch processing of multiple architectures."""
    print("=" * 80)
    print("DEMO: Batch Processing")
    print("=" * 80)
    print()

    # Create multiple architectures
    architectures = [
        create_example_architecture_1(),
        create_example_architecture_2(),
    ]

    print(f"Processing {len(architectures)} architectures...")

    from gnn_nas.physics_metrics import compute_physics_features_batch

    features = compute_physics_features_batch(architectures)

    print(f"Batch feature matrix shape: {features.shape}")
    print(f"  {features.shape[0]} architectures")
    print(f"  {features.shape[1]} features per architecture")
    print()
    print("Feature matrix:")
    print(features)
    print()


def main():
    """Run all demos."""
    np.random.seed(42)  # For reproducibility

    demo_individual_metrics()
    print("\n" + "="*80 + "\n")

    demo_compare_architectures()
    print("\n" + "="*80 + "\n")

    demo_feature_vector()
    print("\n" + "="*80 + "\n")

    demo_batch_processing()

    print("=" * 80)
    print("DEMO COMPLETE")
    print("=" * 80)
    print()
    print("Next steps:")
    print("  1. Compute these metrics on full NAS-Bench-101 dataset")
    print("  2. Measure correlations with actual performance")
    print("  3. Integrate into GNN models")
    print("  4. Evaluate improved prediction accuracy")
    print()


if __name__ == '__main__':
    main()
