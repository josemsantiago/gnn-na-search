#!/usr/bin/env python3
"""
Ad-Hoc Hyperparameter Validation Experiment.

Quick 5-seed sweep on NAS-Bench-101 at N=2118 (0.5%) to validate
optimal settings for FORGE, GATES, and TA-GATES before committing
to a full 30-seed campaign.

Variants tested:
  FORGE:
    A_optimal:    All new settings (200ep, warmup=10, h=128, oe=48, bs=512, wd=1e-4)
    B_no_warmup:  Same but warmup=0
    C_no_wd:      Same but wd=0
    D_old_dims:   Same training but old dims (h=96, oe=32)
    E_more_epochs: 300 epochs (does more training help?)

  GATES:
    F_gates_80ep:  80 epochs (official config)
    G_gates_200ep: 200 epochs (paper text)

  TA-GATES:
    H_tagates:     Fixed TA-GATES (plus_I, sigmoid, output-node pool)

Usage:
    python scripts/run_adhoc_settings.py

Author: Anonymous
"""
import json
import logging
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.run_experiments import (
    load_nb101_graphs, make_op_only, split_data, z_normalize_targets,
    evaluate_gnn_model, set_seed, add_virtual_node,
    train_gnn_model, train_gnn_model_gates_official,
    HingeRankingLoss, create_gnn_model,
    detect_hardware,
)
from gnn_nas.models import AFOIPredictor, GateMode
from gnn_nas.models.gates_reimpl import GATESPredictor
from gnn_nas.models.tagates_reimpl import TAGATESPredictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
log = logging.getLogger(__name__)

N_SEEDS = 5
TRAIN_FRACTION = 0.005  # 0.5% of NB-101


def run_variant(variant_name, model_fn, train_fn, graphs, device):
    """Run one variant across N_SEEDS seeds and return KT values."""
    n_pool = len(graphs)
    train_size = max(10, int(n_pool * TRAIN_FRACTION))
    kts = []

    for seed in range(N_SEEDS):
        set_seed(seed)
        train_g, test_g = split_data(graphs, train_size, seed)
        train_n, test_n, mu, sigma = z_normalize_targets(train_g, test_g)

        model = model_fn()
        if hasattr(model, 'set_n_train'):
            model.set_n_train(train_size)

        t0 = time.time()
        model = train_fn(model, train_n, device)
        elapsed = time.time() - t0

        metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)
        kt = metrics['kendall_tau']
        kts.append(kt)
        log.info(f"  {variant_name} seed={seed}: KT={kt:.4f} ({elapsed:.1f}s)")
        del model

    return kts


def main():
    log.info("=" * 70)
    log.info("AD-HOC HYPERPARAMETER VALIDATION")
    log.info("=" * 70)

    hw = detect_hardware()
    device = hw.device
    log.info(f"Device: {device}")

    # Load NB-101
    log.info("Loading NAS-Bench-101...")
    graphs = load_nb101_graphs(logger=log)
    graphs_op = make_op_only(graphs)
    graphs_vn = add_virtual_node(graphs_op)
    log.info(f"Pool: {len(graphs)} architectures")

    results = {}

    # === FORGE VARIANTS ===
    log.info("\n--- FORGE Variants ---")

    # A: Optimal (all new settings)
    def forge_optimal():
        return AFOIPredictor(
            input_dim=6, hidden_dim=128, op_embed_dim=48,
            num_layers=5, num_ops=6, gate_mode=GateMode.CONCEPTOR,
            use_backward_flow=True, use_vn_auto_gate=True,
        )
    def train_forge_optimal(m, data, dev):
        return train_gnn_model(m, data, dev, HingeRankingLoss(margin=0.1),
                               max_epochs=200, weight_decay=1e-4,
                               batch_size=512, warmup_epochs=10)

    results['A_optimal'] = run_variant('A_optimal', forge_optimal,
                                        train_forge_optimal, graphs_vn, device)

    # B: No warmup
    def train_forge_no_warmup(m, data, dev):
        return train_gnn_model(m, data, dev, HingeRankingLoss(margin=0.1),
                               max_epochs=200, weight_decay=1e-4,
                               batch_size=512, warmup_epochs=0)
    results['B_no_warmup'] = run_variant('B_no_warmup', forge_optimal,
                                          train_forge_no_warmup, graphs_vn, device)

    # C: No weight decay
    def train_forge_no_wd(m, data, dev):
        return train_gnn_model(m, data, dev, HingeRankingLoss(margin=0.1),
                               max_epochs=200, weight_decay=0.0,
                               batch_size=512, warmup_epochs=10)
    results['C_no_wd'] = run_variant('C_no_wd', forge_optimal,
                                      train_forge_no_wd, graphs_vn, device)

    # D: Old dimensions (h=96, oe=32)
    def forge_old_dims():
        return AFOIPredictor(
            input_dim=6, hidden_dim=96, op_embed_dim=32,
            num_layers=5, num_ops=6, gate_mode=GateMode.CONCEPTOR,
            use_backward_flow=True, use_vn_auto_gate=True,
        )
    results['D_old_dims'] = run_variant('D_old_dims', forge_old_dims,
                                         train_forge_optimal, graphs_vn, device)

    # E: 300 epochs
    def train_forge_300ep(m, data, dev):
        return train_gnn_model(m, data, dev, HingeRankingLoss(margin=0.1),
                               max_epochs=300, weight_decay=1e-4,
                               batch_size=512, warmup_epochs=10)
    results['E_300ep'] = run_variant('E_300ep', forge_optimal,
                                      train_forge_300ep, graphs_vn, device)

    # === GATES VARIANTS ===
    log.info("\n--- GATES Variants ---")

    def gates_model():
        return GATESPredictor(
            input_dim=5, hidden_dim=128, op_embed_dim=48,
            num_layers=4, has_io_nodes=True, num_real_ops=3,
            node_embed_dim=48, hid_dim=96,
        )

    # F: GATES 80 epochs (official config)
    def train_gates_80(m, data, dev):
        return train_gnn_model_gates_official(
            m, data, dev, HingeRankingLoss(margin=0.1, max_compare_ratio=4.0),
            max_epochs=80)
    results['F_gates_80ep'] = run_variant('F_gates_80ep', gates_model,
                                           train_gates_80, graphs_op, device)

    # G: GATES 200 epochs (paper text)
    def train_gates_200(m, data, dev):
        return train_gnn_model_gates_official(
            m, data, dev, HingeRankingLoss(margin=0.1, max_compare_ratio=4.0),
            max_epochs=200)
    results['G_gates_200ep'] = run_variant('G_gates_200ep', gates_model,
                                            train_gates_200, graphs_op, device)

    # === TA-GATES ===
    log.info("\n--- TA-GATES ---")

    def tagates_model():
        return TAGATESPredictor(
            input_dim=5, hidden_dim=128, op_embed_dim=48,
            num_layers=5, time_steps=3, update_scale=0.1,
            has_io_nodes=True, num_real_ops=3,
            node_embed_dim=48, hid_dim=96, dropout=0.1,
            mlp_dims=[200], use_sigmoid=True,
        )
    def train_tagates(m, data, dev):
        return train_gnn_model_gates_official(
            m, data, dev, HingeRankingLoss(margin=0.1, max_compare_ratio=4.0),
            max_epochs=200)
    results['H_tagates'] = run_variant('H_tagates', tagates_model,
                                        train_tagates, graphs_op, device)

    # === SUMMARY ===
    log.info("\n" + "=" * 70)
    log.info("RESULTS SUMMARY")
    log.info("=" * 70)

    sorted_variants = sorted(results.items(),
                              key=lambda x: -np.mean(x[1]))
    for name, kts in sorted_variants:
        mean = np.mean(kts)
        std = np.std(kts, ddof=1)
        log.info(f"  {name:<20} KT = {mean:.4f} ± {std:.4f}  (n={len(kts)})")

    # Save results
    output_path = "experiments/adhoc_settings_results.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_data = {name: {"kts": kts, "mean": float(np.mean(kts)),
                         "std": float(np.std(kts, ddof=1))}
                 for name, kts in results.items()}
    with open(output_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    log.info(f"\nResults saved to {output_path}")

    # Recommendations
    log.info("\n--- RECOMMENDATIONS ---")
    forge_best = max(['A_optimal', 'B_no_warmup', 'C_no_wd', 'D_old_dims', 'E_300ep'],
                      key=lambda k: np.mean(results[k]))
    gates_best = max(['F_gates_80ep', 'G_gates_200ep'],
                      key=lambda k: np.mean(results[k]))
    log.info(f"  Best FORGE variant:  {forge_best} (KT={np.mean(results[forge_best]):.4f})")
    log.info(f"  Best GATES epochs:   {gates_best} (KT={np.mean(results[gates_best]):.4f})")
    log.info(f"  TA-GATES (fixed):    H_tagates (KT={np.mean(results['H_tagates']):.4f})")

    # Check if FORGE beats TA-GATES and GATES
    forge_kt = np.mean(results[forge_best])
    tagates_kt = np.mean(results['H_tagates'])
    gates_kt = np.mean(results[gates_best])
    log.info(f"\n  FORGE vs TA-GATES: {'+' if forge_kt > tagates_kt else '-'}{abs(forge_kt-tagates_kt):.4f}")
    log.info(f"  FORGE vs GATES:    {'+' if forge_kt > gates_kt else '-'}{abs(forge_kt-gates_kt):.4f}")


if __name__ == "__main__":
    main()
