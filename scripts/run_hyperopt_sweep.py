#!/usr/bin/env python3
"""
FORGE Hyperparameter Optimization Sweep.

Broad exploration of FORGE-tiny configurations to find the optimal
operating point before committing to a full 30-seed campaign.

Tests: hidden_dim, num_layers, dropout, learning rate, EMA momentum,
hinge margin, backward flow, op_embed ratio, and auto-config formulas
for layers/dropout/LR.

All runs at N=2118 on NAS-Bench-101 with 3 seeds for quick signal.
Top configurations are then validated at N=211, N=423, N=4236.

Usage:
    python scripts/run_hyperopt_sweep.py
    python scripts/run_hyperopt_sweep.py --seeds 3 --phase explore
    python scripts/run_hyperopt_sweep.py --seeds 5 --phase validate

Author: Anonymous
"""
import argparse
import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from itertools import product
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.run_experiments import (
    load_nb101_graphs, make_op_only, split_data, z_normalize_targets,
    evaluate_gnn_model, set_seed, add_virtual_node,
    train_gnn_model, HingeRankingLoss, detect_hardware,
)
from gnn_nas.models import AFOIPredictor, GateMode
from gnn_nas.utils.model_utils import auto_training_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
log = logging.getLogger(__name__)

RESULTS_PATH = "experiments/hyperopt_sweep_results.json"


# =====================================================================
# Auto-config formulas to explore
# =====================================================================

def auto_num_layers(avg_nodes: float, n_train: int) -> int:
    """Auto-calculate number of layers from graph properties."""
    # Hypothesis: K should scale with graph depth, not exceed node count - 1
    # NB-101: ~7 nodes avg -> K=4-5; NB-201: 8 nodes -> K=5; TransNAS: 4 -> K=3
    base = max(2, min(7, round(avg_nodes - 2)))
    # At very small N, fewer layers may generalize better
    if n_train < 300:
        base = max(2, base - 1)
    return base


def auto_dropout(n_params: int, n_train: int) -> float:
    """Auto-calculate dropout from overparameterization ratio."""
    ratio = n_params / max(n_train, 1)
    # More overparameterized -> more dropout
    # ratio=1 (balanced) -> dropout~0.05
    # ratio=10 (overparameterized) -> dropout~0.15
    # ratio=0.1 (underparameterized) -> dropout~0.0
    dropout = min(0.3, max(0.0, 0.05 * math.log10(max(ratio, 0.01) + 1)))
    return round(dropout, 3)


def auto_lr(n_params: int, base_lr: float = 0.001, ref_params: int = 500000) -> float:
    """Auto-calculate LR from model size. Smaller models -> higher LR."""
    # Scale inversely with sqrt of model size relative to reference
    scale = math.sqrt(ref_params / max(n_params, 1000))
    lr = base_lr * min(5.0, max(0.2, scale))
    return round(lr, 6)


# =====================================================================
# Variant definitions
# =====================================================================

def build_exploration_grid():
    """Build the full exploration grid of hyperparameter variants."""
    variants = []

    # === PHASE 1: Architecture dimensions (find optimal h/oe/K for ~120K) ===

    # Vary hidden_dim and layers (no backward flow)
    for K in [2, 3, 4, 5, 6]:
        for h in [32, 40, 48, 56, 64, 72, 80]:
            oe = max(8, h // 3)  # Keep oe/h ratio ~0.33
            variants.append({
                "name": f"arch_h{h}_oe{oe}_K{K}",
                "group": "architecture",
                "hidden_dim": h, "op_embed_dim": oe, "num_layers": K,
                "use_backward_flow": False, "use_vn_auto_gate": True,
                "dropout": 0.1, "lr": 0.001, "ema_momentum": 0.01,
                "hinge_margin": 0.1,
            })

    # === PHASE 2: Dropout sweep (at a few promising architectures) ===
    for dropout in [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]:
        variants.append({
            "name": f"dropout_{dropout}",
            "group": "dropout",
            "hidden_dim": 48, "op_embed_dim": 16, "num_layers": 5,
            "use_backward_flow": False, "use_vn_auto_gate": True,
            "dropout": dropout, "lr": 0.001, "ema_momentum": 0.01,
            "hinge_margin": 0.1,
        })

    # === PHASE 3: Learning rate sweep ===
    for lr in [0.0003, 0.0005, 0.0008, 0.001, 0.0015, 0.002, 0.003, 0.005, 0.008, 0.01]:
        variants.append({
            "name": f"lr_{lr}",
            "group": "learning_rate",
            "hidden_dim": 48, "op_embed_dim": 16, "num_layers": 5,
            "use_backward_flow": False, "use_vn_auto_gate": True,
            "dropout": 0.1, "lr": lr, "ema_momentum": 0.01,
            "hinge_margin": 0.1,
        })

    # === PHASE 4: EMA momentum sweep ===
    for mom in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]:
        variants.append({
            "name": f"ema_{mom}",
            "group": "ema_momentum",
            "hidden_dim": 48, "op_embed_dim": 16, "num_layers": 5,
            "use_backward_flow": False, "use_vn_auto_gate": True,
            "dropout": 0.1, "lr": 0.001, "ema_momentum": mom,
            "hinge_margin": 0.1,
        })

    # === PHASE 5: Hinge margin sweep ===
    for margin in [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]:
        variants.append({
            "name": f"margin_{margin}",
            "group": "hinge_margin",
            "hidden_dim": 48, "op_embed_dim": 16, "num_layers": 5,
            "use_backward_flow": False, "use_vn_auto_gate": True,
            "dropout": 0.1, "lr": 0.001, "ema_momentum": 0.01,
            "hinge_margin": margin,
        })

    # === PHASE 6: Backward flow on vs off (matched params) ===
    # With BF: h=44, oe=16 -> ~121K
    variants.append({
        "name": "bf_on_h44",
        "group": "backward_flow",
        "hidden_dim": 44, "op_embed_dim": 16, "num_layers": 5,
        "use_backward_flow": True, "use_vn_auto_gate": True,
        "dropout": 0.1, "lr": 0.001, "ema_momentum": 0.01,
        "hinge_margin": 0.1,
    })
    # Without BF: h=52, oe=18 -> ~120K (wider but no BF)
    variants.append({
        "name": "bf_off_h52",
        "group": "backward_flow",
        "hidden_dim": 52, "op_embed_dim": 18, "num_layers": 5,
        "use_backward_flow": False, "use_vn_auto_gate": True,
        "dropout": 0.1, "lr": 0.001, "ema_momentum": 0.01,
        "hinge_margin": 0.1,
    })

    # === PHASE 7: VN auto-gate on vs off ===
    variants.append({
        "name": "vn_off",
        "group": "vn_gate",
        "hidden_dim": 48, "op_embed_dim": 16, "num_layers": 5,
        "use_backward_flow": False, "use_vn_auto_gate": False,
        "dropout": 0.1, "lr": 0.001, "ema_momentum": 0.01,
        "hinge_margin": 0.1,
    })

    # === PHASE 8: Auto-config formulas ===
    # Test the proposed auto-dropout and auto-lr formulas
    variants.append({
        "name": "auto_dropout",
        "group": "auto_formulas",
        "hidden_dim": 48, "op_embed_dim": 16, "num_layers": 5,
        "use_backward_flow": False, "use_vn_auto_gate": True,
        "dropout": "auto", "lr": 0.001, "ema_momentum": 0.01,
        "hinge_margin": 0.1,
    })
    variants.append({
        "name": "auto_lr",
        "group": "auto_formulas",
        "hidden_dim": 48, "op_embed_dim": 16, "num_layers": 5,
        "use_backward_flow": False, "use_vn_auto_gate": True,
        "dropout": 0.1, "lr": "auto", "ema_momentum": 0.01,
        "hinge_margin": 0.1,
    })
    variants.append({
        "name": "auto_all",
        "group": "auto_formulas",
        "hidden_dim": 48, "op_embed_dim": 16, "num_layers": "auto",
        "use_backward_flow": False, "use_vn_auto_gate": True,
        "dropout": "auto", "lr": "auto", "ema_momentum": 0.01,
        "hinge_margin": 0.1,
    })

    # === PHASE 9: Op-embed ratio variations ===
    for oe_ratio in [0.2, 0.25, 0.33, 0.4, 0.5]:
        h = 48
        oe = max(4, round(h * oe_ratio))
        variants.append({
            "name": f"oe_ratio_{oe_ratio}_oe{oe}",
            "group": "oe_ratio",
            "hidden_dim": h, "op_embed_dim": oe, "num_layers": 5,
            "use_backward_flow": False, "use_vn_auto_gate": True,
            "dropout": 0.1, "lr": 0.001, "ema_momentum": 0.01,
            "hinge_margin": 0.1,
        })

    return variants


def load_results() -> Dict:
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {}


def save_results(results: Dict) -> None:
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)


def run_variant(variant: Dict, graphs_op, graphs_vn, device, n_seeds: int,
                train_size: int, results: Dict, avg_nodes: float) -> Dict:
    """Run one variant at one training size."""
    name = variant["name"]
    uses_vn = variant.get("use_vn_auto_gate", True)
    graphs = graphs_vn if uses_vn else graphs_op

    # Resolve "auto" values
    h = variant["hidden_dim"]
    oe = variant["op_embed_dim"]
    K = variant["num_layers"]
    dropout = variant["dropout"]
    lr = variant["lr"]

    if K == "auto":
        K = auto_num_layers(avg_nodes, train_size)

    # Build model to get param count (for auto-dropout/lr)
    input_dim = 6 if uses_vn else 5
    test_model = AFOIPredictor(
        input_dim=input_dim, hidden_dim=h, op_embed_dim=oe,
        num_layers=K, num_ops=input_dim, dropout=0.0,
        gate_mode=GateMode.CONCEPTOR,
        use_backward_flow=variant.get("use_backward_flow", False),
        use_vn_auto_gate=uses_vn,
    )
    n_params = sum(p.numel() for p in test_model.parameters())
    del test_model

    if dropout == "auto":
        dropout = auto_dropout(n_params, train_size)
    if lr == "auto":
        lr = auto_lr(n_params)

    kts = []
    for seed in range(n_seeds):
        key = f"{name}__N{train_size}__seed{seed}"
        if key in results and "metrics" in results.get(key, {}):
            kts.append(results[key]["metrics"]["kendall_tau"])
            continue

        set_seed(seed)
        train_g, test_g = split_data(graphs, train_size, seed)
        train_n, test_n, mu, sigma = z_normalize_targets(train_g, test_g)

        model = AFOIPredictor(
            input_dim=input_dim, hidden_dim=h, op_embed_dim=oe,
            num_layers=K, num_ops=input_dim, dropout=dropout,
            gate_mode=GateMode.CONCEPTOR,
            use_backward_flow=variant.get("use_backward_flow", False),
            use_vn_auto_gate=uses_vn,
        )
        if hasattr(model, 'set_n_train'):
            model.set_n_train(train_size)

        # Override EMA momentum if specified
        ema_mom = variant.get("ema_momentum", 0.01)
        for layer in list(model.fwd_layers) + list(model.rev_layers):
            if hasattr(layer, 'ema_momentum'):
                layer.ema_momentum = ema_mom

        cfg = auto_training_config(train_size, n_params)
        loss_fn = HingeRankingLoss(margin=variant.get("hinge_margin", 0.1))

        t0 = time.time()
        model = train_gnn_model(
            model, train_n, device, loss_fn,
            max_epochs=cfg["epochs"],
            lr=lr,
            weight_decay=cfg["weight_decay"],
            batch_size=cfg["batch_size"],
            warmup_epochs=cfg["warmup_epochs"],
        )
        elapsed = time.time() - t0

        metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)
        kt = metrics["kendall_tau"]
        kts.append(kt)

        results[key] = {
            "variant": name,
            "group": variant.get("group", ""),
            "train_size": train_size,
            "seed": seed,
            "n_params": int(n_params),
            "hidden_dim": h,
            "op_embed_dim": oe,
            "num_layers": K,
            "dropout": dropout,
            "lr": lr,
            "ema_momentum": ema_mom,
            "hinge_margin": variant.get("hinge_margin", 0.1),
            "use_backward_flow": variant.get("use_backward_flow", False),
            "wall_clock_seconds": round(elapsed, 2),
            "metrics": {k: float(v) for k, v in metrics.items()},
        }
        save_results(results)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "name": name,
        "kts": kts,
        "mean_kt": float(np.mean(kts)) if kts else 0,
        "std_kt": float(np.std(kts, ddof=1)) if len(kts) > 1 else 0,
        "n_params": n_params,
        "config": {
            "h": h, "oe": oe, "K": K, "dropout": dropout,
            "lr": lr, "bf": variant.get("use_backward_flow", False),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="FORGE hyperparameter sweep.")
    parser.add_argument("--seeds", type=int, default=3,
                        help="Seeds per variant (default: 3)")
    parser.add_argument("--phase", type=str, default="explore",
                        choices=["explore", "validate", "all"],
                        help="Phase: explore (N=2118), validate (top configs at all sizes), all")
    parser.add_argument("--groups", nargs="+", default=None,
                        help="Subset of groups to run (architecture, dropout, learning_rate, etc.)")
    parser.add_argument("--train-size", type=int, default=2118,
                        help="Training size for exploration (default: 2118)")
    args = parser.parse_args()

    log.info("=" * 70)
    log.info("FORGE HYPERPARAMETER OPTIMIZATION SWEEP")
    log.info("=" * 70)

    hw = detect_hardware()
    device = hw.device
    log.info(f"Device: {device}")

    log.info("Loading NAS-Bench-101...")
    graphs = load_nb101_graphs(logger=log)
    graphs_op = make_op_only(graphs)
    graphs_vn = add_virtual_node(graphs_op)

    # Compute avg nodes for auto-layer formula
    avg_nodes = float(np.mean([g.x.shape[0] for g in graphs_op[:1000]]))
    log.info(f"Pool: {len(graphs)} architectures, avg nodes: {avg_nodes:.1f}")

    variants = build_exploration_grid()
    if args.groups:
        variants = [v for v in variants if v.get("group") in args.groups]

    log.info(f"Total variants: {len(variants)}")
    log.info(f"Seeds per variant: {args.seeds}")
    log.info(f"Total runs: {len(variants) * args.seeds}")

    results = load_results()
    summaries = []

    if args.phase in ("explore", "all"):
        log.info(f"\n{'='*70}")
        log.info(f"PHASE 1: EXPLORATION at N={args.train_size}")
        log.info(f"{'='*70}")

        for i, variant in enumerate(variants):
            log.info(f"\n[{i+1}/{len(variants)}] {variant['name']} ({variant.get('group','')})")
            summary = run_variant(
                variant, graphs_op, graphs_vn, device,
                args.seeds, args.train_size, results, avg_nodes,
            )
            summaries.append(summary)
            log.info(f"  -> KT={summary['mean_kt']:.4f}+/-{summary['std_kt']:.4f} "
                     f"({summary['n_params']:,} params)")

        # Rank by mean KT
        summaries.sort(key=lambda x: -x["mean_kt"])

        log.info(f"\n{'='*70}")
        log.info("TOP 20 CONFIGURATIONS")
        log.info(f"{'='*70}")
        log.info(f"{'Rank':<5}{'Name':<30}{'KT':<18}{'Params':<12}{'Config'}")
        log.info("-" * 100)
        for rank, s in enumerate(summaries[:20], 1):
            cfg = s["config"]
            log.info(f"{rank:<5}{s['name']:<30}"
                     f"{s['mean_kt']:.4f}+/-{s['std_kt']:.4f}  "
                     f"{s['n_params']:>8,}  "
                     f"h={cfg['h']} oe={cfg['oe']} K={cfg['K']} "
                     f"do={cfg['dropout']} lr={cfg['lr']} bf={cfg['bf']}")

        # Report by group
        log.info(f"\n{'='*70}")
        log.info("BEST PER GROUP")
        log.info(f"{'='*70}")
        groups = defaultdict(list)
        for s in summaries:
            for v in variants:
                if v["name"] == s["name"]:
                    groups[v.get("group", "other")].append(s)
                    break
        for group, items in sorted(groups.items()):
            items.sort(key=lambda x: -x["mean_kt"])
            best = items[0]
            worst = items[-1]
            log.info(f"  {group:<20} best={best['name']} KT={best['mean_kt']:.4f}  "
                     f"worst={worst['name']} KT={worst['mean_kt']:.4f}  "
                     f"spread={best['mean_kt']-worst['mean_kt']:.4f}")

        # Report auto-formula results
        log.info(f"\n{'='*70}")
        log.info("AUTO-FORMULA RESULTS")
        log.info(f"{'='*70}")
        for s in summaries:
            if "auto" in s["name"]:
                cfg = s["config"]
                log.info(f"  {s['name']:<30} KT={s['mean_kt']:.4f}  "
                         f"K={cfg['K']} dropout={cfg['dropout']} lr={cfg['lr']}")

    if args.phase in ("validate", "all"):
        log.info(f"\n{'='*70}")
        log.info("PHASE 2: VALIDATION of top 5 at all training sizes")
        log.info(f"{'='*70}")

        # Get top 5 from exploration
        if not summaries:
            # Load from results
            variant_means = defaultdict(list)
            for v in results.values():
                if isinstance(v, dict) and "metrics" in v and v.get("train_size") == args.train_size:
                    variant_means[v["variant"]].append(v["metrics"]["kendall_tau"])
            ranked = sorted(variant_means.items(), key=lambda x: -np.mean(x[1]))
            top_names = [name for name, _ in ranked[:5]]
        else:
            top_names = [s["name"] for s in summaries[:5]]

        log.info(f"Validating: {top_names}")

        for train_size in [211, 423, 2118, 4236]:
            log.info(f"\n--- N={train_size} ---")
            for variant in variants:
                if variant["name"] in top_names:
                    summary = run_variant(
                        variant, graphs_op, graphs_vn, device,
                        args.seeds, train_size, results, avg_nodes,
                    )
                    log.info(f"  {variant['name']:<30} KT={summary['mean_kt']:.4f}")

    save_results(results)
    log.info(f"\nResults saved to {RESULTS_PATH}")
    log.info("Done.")


if __name__ == "__main__":
    main()
