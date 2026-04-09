"""
GATES Loss Function Comparison: Hinge Ranking vs MSE.

Verifies that using hinge ranking loss (margin=0.1) for GATES under its
official protocol favors the GATES baseline relative to its original MSE
loss. This experiment supports the claim that our unified use of hinge
loss is generous to the baseline.

Results are saved to the experiment output directory.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiments import (
    HingeRankingLoss,
    create_gnn_model,
    evaluate_gnn_model,
    load_nb101_graphs,
    make_op_only,
    set_seed,
    split_data,
    train_gnn_model,
    z_normalize_targets,
)


def main():
    train_size = 2118  # 0.5% of NAS-Bench-101
    n_seeds = 20

    graphs = load_nb101_graphs()
    print(f"Loaded {len(graphs)} graphs")

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    results = {"hinge": [], "mse": []}

    for seed in range(n_seeds):
        set_seed(seed)
        train_g, test_g = split_data(graphs, train_size, seed)
        train_g2 = make_op_only(train_g)
        test_g2 = make_op_only(test_g)
        input_dim = train_g2[0].x.shape[1]
        train_n, test_n, mu, sigma = z_normalize_targets(train_g2, test_g2)

        # GATES + Hinge
        model_h = create_gnn_model("GATES", input_dim, device)
        model_h = train_gnn_model(
            model_h, train_n, device, HingeRankingLoss(margin=0.1)
        )
        metrics_h = evaluate_gnn_model(model_h, test_n, device, mu, sigma)
        results["hinge"].append(metrics_h["kendall_tau"])
        del model_h

        # GATES + MSE
        model_m = create_gnn_model("GATES", input_dim, device)
        model_m = train_gnn_model(model_m, train_n, device, nn.MSELoss())
        metrics_m = evaluate_gnn_model(model_m, test_n, device, mu, sigma)
        results["mse"].append(metrics_m["kendall_tau"])
        del model_m

        if (seed + 1) % 5 == 0:
            print(
                f"  Seed {seed}: "
                f"hinge={metrics_h['kendall_tau']:.4f}, "
                f"mse={metrics_m['kendall_tau']:.4f}"
            )

    # Summary
    h_mean = statistics.mean(results["hinge"])
    h_std = statistics.stdev(results["hinge"])
    m_mean = statistics.mean(results["mse"])
    m_std = statistics.stdev(results["mse"])
    delta = h_mean - m_mean
    hinge_wins = sum(
        h > m for h, m in zip(results["hinge"], results["mse"])
    )

    print()
    print(f"GATES + Hinge: {h_mean:.4f} +/- {h_std:.4f}")
    print(f"GATES + MSE:   {m_mean:.4f} +/- {m_std:.4f}")
    print(f"Delta: {delta:+.4f}")
    print(f"Hinge better: {hinge_wins}/{n_seeds} seeds")

    # Save results
    output = {
        "experiment": "GATES loss function comparison",
        "train_size": train_size,
        "n_seeds": n_seeds,
        "hinge_mean": h_mean,
        "hinge_std": h_std,
        "mse_mean": m_mean,
        "mse_std": m_std,
        "delta": delta,
        "hinge_wins": hinge_wins,
        "hinge_kts": results["hinge"],
        "mse_kts": results["mse"],
    }

    output_path = Path("experiments/publication_20260403_192039/gates_loss_comparison.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
