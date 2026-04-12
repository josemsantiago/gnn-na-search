#!/usr/bin/env python3
"""
Low-N Ablation Experiment.

The main ablation (run_experiments.py --experiment ablation) runs at N=2118
(0.5% of NB-101), where FORGE's adaptive components show negligible
contribution because the model has already saturated.

This experiment runs the SAME ablation variants at small training sizes
(N=211, N=423) where FORGE has its largest lead over baselines in the
main experiment (+1.6 to +3.1 KT points). This is the regime where we
expect adaptive shrinkage, pair-conditioned gating, backward flow, and
VN auto-gate to contribute meaningfully.

Key question: Does FORGE's advantage at small N come from its adaptive
components, or just from the backbone architecture (bidir + op-only + hinge)?

Variants (same as main ablation):
    forge_full       — Full FORGE (reference)
    no_bwd_flow      — Without backward flow (two-stream only)
    no_vn_gate       — Without VN auto-gate
    no_pair          — Destination-only gating (no pair residual)
    no_bidir         — Forward-only (no reverse direction)
    no_adapt         — Fixed pair gate (no adaptive shrinkage)
    no_net2net       — Random init (not zero-init residual)
    mse_loss         — MSE loss instead of hinge
    gates_baseline   — GATES baseline
    gin_baseline     — GIN baseline

Usage:
    python scripts/run_low_n_ablation.py
    python scripts/run_low_n_ablation.py --seeds 15 --train-sizes 211 423
    python scripts/run_low_n_ablation.py --variants forge_full no_adapt no_pair

Author: Anonymous
"""
import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.run_experiments import (
    load_nb101_graphs, make_op_only, split_data, z_normalize_targets,
    evaluate_gnn_model, set_seed, add_virtual_node,
    train_gnn_model, train_gnn_model_gates_official,
    HingeRankingLoss, detect_hardware,
    ArchitectureGraph,
)
from gnn_nas.models import AFOIPredictor, FOIPredictor, GateMode
from gnn_nas.models.gates_reimpl import GATESPredictor
from gnn_nas.models.tagates_reimpl import TAGATESPredictor
from gnn_nas.models.afoi_predictor import AFOIPredictor
from gnn_nas.utils.model_utils import auto_training_config
from torch_geometric.nn import global_mean_pool

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
log = logging.getLogger(__name__)

DEFAULT_SEEDS = 15
DEFAULT_TRAIN_SIZES = [211, 423]
RESULTS_PATH = "experiments/low_n_ablation_results.json"


# ===========================================================================
# Variant factories (mirrors run_experiments.py ablation, self-contained)
# ===========================================================================

def make_forge_full(input_dim, num_ops):
    return AFOIPredictor(
        input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
        num_layers=5, num_ops=num_ops, dropout=0.1,
        gate_mode=GateMode.CONCEPTOR, conceptor_C=10.0,
        use_backward_flow=True, use_vn_auto_gate=True,
    )


def make_no_bwd_flow(input_dim, num_ops):
    return AFOIPredictor(
        input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
        num_layers=5, num_ops=num_ops, dropout=0.1,
        gate_mode=GateMode.CONCEPTOR, conceptor_C=10.0,
        use_backward_flow=False, use_vn_auto_gate=True,
    )


def make_no_vn_gate(input_dim, num_ops):
    return AFOIPredictor(
        input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
        num_layers=5, num_ops=num_ops, dropout=0.1,
        gate_mode=GateMode.CONCEPTOR, conceptor_C=10.0,
        use_backward_flow=True, use_vn_auto_gate=False,
    )


def make_no_pair(input_dim, num_ops):
    return AFOIPredictor(
        input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
        num_layers=5, num_ops=num_ops, dropout=0.1,
        gate_mode=GateMode.SCALAR,
        use_backward_flow=True, use_vn_auto_gate=True,
    )


def make_no_bidir(input_dim, num_ops):
    model = AFOIPredictor(
        input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
        num_layers=5, num_ops=num_ops, dropout=0.1,
        gate_mode=GateMode.CONCEPTOR, conceptor_C=10.0,
        use_backward_flow=True, use_vn_auto_gate=True,
    )

    def _fwd_only(data, _m=model):
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else \
                torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        op_indices = _m._extract_op_indices(x)
        vn_mask, vn_gate = _m._compute_vn_gate(x, edge_index, batch)
        fwd = _m._encode_direction(x, edge_index, _m.fwd_layers, op_indices,
                                   vn_edge_mask=vn_mask, vn_gate_value=vn_gate)
        fwd_g = global_mean_pool(fwd, batch)
        return _m.mlp(torch.cat([fwd_g, fwd_g, fwd_g], dim=-1))

    model.forward = _fwd_only
    return model


def make_no_adapt(input_dim, num_ops):
    return FOIPredictor(
        input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
        num_layers=5, num_ops=num_ops, dropout=0.1,
    )


def make_no_net2net(input_dim, num_ops):
    model = AFOIPredictor(
        input_dim=input_dim, hidden_dim=128, op_embed_dim=48,
        num_layers=5, num_ops=num_ops, dropout=0.1,
        gate_mode=GateMode.CONCEPTOR, conceptor_C=10.0,
        use_backward_flow=True, use_vn_auto_gate=True,
    )
    for layer in list(model.fwd_layers) + list(model.rev_layers):
        if hasattr(layer, 'pair_gate_mlp'):
            nn.init.xavier_normal_(layer.pair_gate_mlp[-2].weight)
    return model


def make_gates_baseline(input_dim, num_ops):
    return GATESPredictor(
        input_dim=5, hidden_dim=128, op_embed_dim=48,
        num_layers=4, has_io_nodes=True, num_real_ops=3,
        node_embed_dim=48, hid_dim=96, dropout=0.1,
    )


def make_gin_baseline(input_dim, num_ops):
    from gnn_nas.models import GINPredictor
    return GINPredictor(
        input_dim=input_dim, hidden_dim=128, num_layers=5, dropout=0.1,
    )


# Variant registry: name -> (factory_fn, uses_vn, uses_hinge, is_forge_protocol, label)
# uses_vn: whether to add virtual node to data
# is_forge_protocol: True = auto_training_config; False = official GATES protocol or unified
VARIANTS = {
    "forge_full":      (make_forge_full,      True,  True,  True,  "FORGE (full)"),
    "no_bwd_flow":     (make_no_bwd_flow,     True,  True,  True,  "- backward flow"),
    "no_vn_gate":      (make_no_vn_gate,      True,  True,  True,  "- VN auto-gate"),
    "no_pair":         (make_no_pair,          True,  True,  True,  "- pair gating"),
    "no_bidir":        (make_no_bidir,         True,  True,  True,  "- bidirectionality"),
    "no_adapt":        (make_no_adapt,         True,  True,  True,  "- adaptive shrinkage"),
    "no_net2net":      (make_no_net2net,       True,  True,  True,  "- Net2Net init"),
    "mse_loss":        (make_forge_full,       True,  False, True,  "MSE loss (not hinge)"),
    "gates_baseline":  (make_gates_baseline,   False, True,  False, "GATES baseline"),
    "gin_baseline":    (make_gin_baseline,     False, True,  False, "GIN baseline"),
}


# ===========================================================================
# Runner
# ===========================================================================

def load_results() -> Dict:
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {}


def save_results(results: Dict) -> None:
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Low-N ablation experiment.")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                        help=f"Seeds per variant (default: {DEFAULT_SEEDS})")
    parser.add_argument("--train-sizes", type=int, nargs="+",
                        default=DEFAULT_TRAIN_SIZES,
                        help=f"Training sizes (default: {DEFAULT_TRAIN_SIZES})")
    parser.add_argument("--variants", nargs="+", default=None,
                        help="Subset of variants (default: all).")
    args = parser.parse_args()

    log.info("=" * 70)
    log.info("LOW-N ABLATION EXPERIMENT")
    log.info("=" * 70)

    hw = detect_hardware()
    device = hw.device
    log.info(f"Device: {device}")

    log.info("Loading NAS-Bench-101...")
    graphs = load_nb101_graphs(logger=log)
    graphs_op = make_op_only(graphs)
    graphs_vn = add_virtual_node(graphs_op)
    log.info(f"Pool: {len(graphs)} architectures")

    variants_to_run = args.variants if args.variants else list(VARIANTS.keys())
    for v in variants_to_run:
        if v not in VARIANTS:
            log.error(f"Unknown variant: {v}. Available: {list(VARIANTS.keys())}")
            sys.exit(1)

    log.info(f"Variants:    {variants_to_run}")
    log.info(f"Train sizes: {args.train_sizes}")
    log.info(f"Seeds:       {args.seeds}")
    total = len(variants_to_run) * len(args.train_sizes) * args.seeds
    log.info(f"Total runs:  {total}")

    results = load_results()
    completed = 0
    skipped = 0

    for train_size in args.train_sizes:
        log.info("\n" + "#" * 70)
        log.info(f"# TRAINING SIZE: N={train_size}")
        log.info("#" * 70)

        for variant_name in variants_to_run:
            factory_fn, uses_vn, uses_hinge, is_forge, label = VARIANTS[variant_name]
            log.info(f"\n--- {label}  |  N={train_size} ---")

            for seed in range(args.seeds):
                key = f"{variant_name}__N{train_size}__seed{seed}"
                if key in results and "metrics" in results.get(key, {}):
                    skipped += 1
                    completed += 1
                    continue

                set_seed(seed)
                base_graphs = graphs_vn if uses_vn else graphs_op
                train_g, test_g = split_data(base_graphs, train_size, seed)

                # For mse_loss variant, still create forge_full model
                # but use MSE instead of hinge
                try:
                    train_n, test_n, mu, sigma = z_normalize_targets(train_g, test_g)
                    input_dim = train_n[0].x.shape[1]
                    num_ops = input_dim

                    model = factory_fn(input_dim, num_ops)
                    n_params = sum(p.numel() for p in model.parameters())

                    if hasattr(model, 'set_n_train'):
                        model.set_n_train(train_size)

                    t_start = time.time()

                    if variant_name == "gates_baseline":
                        # GATES official protocol
                        loss_fn = HingeRankingLoss(margin=0.1, max_compare_ratio=4.0)
                        model = train_gnn_model_gates_official(
                            model, train_n, device, loss_fn,
                        )
                    elif variant_name == "gin_baseline":
                        # Unified protocol
                        loss_fn = HingeRankingLoss(margin=0.1)
                        model = train_gnn_model(model, train_n, device, loss_fn)
                    else:
                        # FORGE auto protocol
                        cfg = auto_training_config(train_size, n_params)
                        loss_fn = HingeRankingLoss(margin=0.1) if uses_hinge else nn.MSELoss()
                        model = train_gnn_model(
                            model, train_n, device, loss_fn,
                            max_epochs=cfg["epochs"],
                            weight_decay=cfg["weight_decay"],
                            batch_size=cfg["batch_size"],
                            warmup_epochs=cfg["warmup_epochs"],
                        )

                    metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)
                    wall_clock = time.time() - t_start

                    results[key] = {
                        "variant": variant_name,
                        "label": label,
                        "train_size": train_size,
                        "seed": seed,
                        "n_params": int(n_params),
                        "wall_clock_seconds": round(wall_clock, 2),
                        "metrics": {k: float(v) for k, v in metrics.items()},
                    }

                    log.info(
                        f"  seed={seed}: KT={metrics['kendall_tau']:.4f} "
                        f"({wall_clock:.0f}s, {n_params:,} params)"
                    )
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                except Exception as e:
                    log.warning(f"FAILED {key}: {e}")
                    results[key] = {
                        "variant": variant_name,
                        "label": label,
                        "train_size": train_size,
                        "seed": seed,
                        "error": str(e),
                    }

                completed += 1
                if completed % 5 == 0:
                    save_results(results)

    save_results(results)
    log.info(f"\nAll runs complete. {completed} total ({skipped} resumed).")

    # === Summary ===
    log.info("\n" + "=" * 90)
    log.info("LOW-N ABLATION — SUMMARY")
    log.info("=" * 90)

    variant_order = [
        "forge_full", "no_bwd_flow", "no_vn_gate", "no_pair",
        "no_bidir", "no_adapt", "no_net2net", "mse_loss",
        "gates_baseline", "gin_baseline",
    ]

    for train_size in args.train_sizes:
        log.info(f"\n--- N={train_size} ---")
        log.info(f"{'Variant':<22}{'KT':<22}{'Δ vs full':<14}{'n':<5}")
        log.info("-" * 63)

        # Get forge_full reference
        forge_kts = []
        for k, v in results.items():
            if not isinstance(v, dict) or 'metrics' not in v:
                continue
            if v.get('variant') == 'forge_full' and v.get('train_size') == train_size:
                forge_kts.append(v['metrics']['kendall_tau'])
        forge_mean = np.mean(forge_kts) if forge_kts else 0

        for variant_name in variant_order:
            if variant_name not in variants_to_run:
                continue
            kts = []
            for k, v in results.items():
                if not isinstance(v, dict) or 'metrics' not in v:
                    continue
                if v.get('variant') == variant_name and v.get('train_size') == train_size:
                    kts.append(v['metrics']['kendall_tau'])
            if not kts:
                continue
            m = np.mean(kts)
            s = np.std(kts, ddof=1) if len(kts) > 1 else 0
            delta = m - forge_mean
            label = VARIANTS[variant_name][4]
            log.info(f"{label:<22}{m:.4f}±{s:.4f}    {delta:+.4f}       {len(kts)}")

    # Highlight key comparisons
    log.info("\n--- KEY QUESTION: Do adaptive components help at small N? ---")
    adaptive_components = ["no_adapt", "no_pair", "no_bwd_flow", "no_vn_gate"]
    for train_size in args.train_sizes:
        forge_kts = [v['metrics']['kendall_tau']
                     for v in results.values()
                     if isinstance(v, dict) and 'metrics' in v
                     and v.get('variant') == 'forge_full'
                     and v.get('train_size') == train_size]
        if not forge_kts:
            continue
        forge_mean = np.mean(forge_kts)
        log.info(f"\n  N={train_size}  (forge_full = {forge_mean:.4f})")
        for comp in adaptive_components:
            kts = [v['metrics']['kendall_tau']
                   for v in results.values()
                   if isinstance(v, dict) and 'metrics' in v
                   and v.get('variant') == comp
                   and v.get('train_size') == train_size]
            if not kts:
                continue
            m = np.mean(kts)
            delta = m - forge_mean
            verdict = "HELPS ✓" if delta < -0.002 else ("neutral" if abs(delta) <= 0.002 else "NOT NEEDED")
            log.info(f"    {comp:<18} KT={m:.4f}  Δ={delta:+.4f}  [{verdict}]")

    log.info(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
