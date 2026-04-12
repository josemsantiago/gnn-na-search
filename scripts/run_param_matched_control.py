#!/usr/bin/env python3
"""
Parameter-Matched Control Experiment.

Addresses the most likely reviewer pushback on FORGE: parameter count
disparity vs GATES (~120K) and TA-GATES (~332K). FORGE has ~1.0M params,
so a skeptic could argue that FORGE wins purely from increased capacity.

This experiment runs a 2x2 control matrix at TWO training sizes on NB-101:
  - N=2118 (0.5%): the small-data regime where FORGE has its largest lead
  - N=4236 (1.0%): the larger-data regime where the GATES baseline catches up
                   in the main experiment, so capacity-matching here directly
                   tests whether GATES's gain comes from architecture or
                   from the room to grow (which FORGE-large already has).

Variants tested at each training size:
  - FORGE-tiny      (h=44, oe=16):  120,845 params  [matched to GATES]
  - FORGE-small     (h=72, oe=32):  340,937 params  [matched to TA-GATES]
  - GATES-large     (h=448, hid=192): 971,249 params  [matched to FORGE]
  - TA-GATES-large  (h=224, hid=160): 1,010,577 params  [matched to FORGE]

Plus the three reference variants (also in main experiment, but rerun here
so the param-matched table is self-contained):
  - FORGE (default 1.0M)
  - GATES (default 120K)
  - TA-GATES (default 332K)

Expected outcomes (and what they mean):
  - FORGE-tiny still beats GATES at matched 120K → architecture wins, not capacity
  - FORGE-small still beats TA-GATES at matched 332K → architecture wins, not capacity
  - FORGE still beats GATES-large at matched 1M → backward flow + pair gating help
  - FORGE still beats TA-GATES-large at matched 1M → 3-stream beats iterative refinement
  - At N=4236, GATES-large should NOT outperform GATES-default by much. If it
    doesn't, then GATES's lead at N=4236 in the main experiment comes from
    "data unlocked the existing capacity", not "more capacity would help",
    which strengthens the FORGE narrative.

If even ONE FORGE variant beats its scaled-up baseline at the same param
count, the "FORGE wins because it's larger" criticism is dead.

Usage:
    python scripts/run_param_matched_control.py
    python scripts/run_param_matched_control.py --seeds 30
    python scripts/run_param_matched_control.py --train-sizes 2118 4236
    python scripts/run_param_matched_control.py --variants forge_tiny tagates_large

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

# Add project root to path
sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.run_experiments import (
    load_nb101_graphs, make_op_only, split_data, z_normalize_targets,
    evaluate_gnn_model, set_seed, add_virtual_node,
    train_gnn_model, train_gnn_model_gates_official,
    HingeRankingLoss, detect_hardware,
)
from gnn_nas.models import AFOIPredictor, GateMode
from gnn_nas.models.gates_reimpl import GATESPredictor
from gnn_nas.models.tagates_reimpl import TAGATESPredictor
from gnn_nas.utils.model_utils import auto_training_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
log = logging.getLogger(__name__)

DEFAULT_SEEDS = 15
# Train on absolute sizes (matching the main experiment's NB-101 N=2118 and N=4236).
# 2118 = 0.5% of NB-101 (small-data regime, FORGE's largest lead)
# 4236 = 1.0% of NB-101 (larger-data regime, where GATES catches up)
DEFAULT_TRAIN_SIZES = [2118, 4236]
RESULTS_PATH = "experiments/param_matched_control_results.json"


# ===========================================================================
# Variant definitions: (model factory, training function, target params, label)
# ===========================================================================

def make_forge_tiny():
    """FORGE matched to GATES capacity (~120K params)."""
    return AFOIPredictor(
        input_dim=6, hidden_dim=44, op_embed_dim=16,
        num_layers=5, num_ops=6, gate_mode=GateMode.CONCEPTOR,
        use_backward_flow=True, use_vn_auto_gate=True,
    )


def make_forge_small():
    """FORGE matched to TA-GATES capacity (~340K params)."""
    return AFOIPredictor(
        input_dim=6, hidden_dim=72, op_embed_dim=32,
        num_layers=5, num_ops=6, gate_mode=GateMode.CONCEPTOR,
        use_backward_flow=True, use_vn_auto_gate=True,
    )


def make_forge_default():
    """FORGE at default capacity (~1.0M params) — reference."""
    return AFOIPredictor(
        input_dim=6, hidden_dim=128, op_embed_dim=48,
        num_layers=5, num_ops=6, gate_mode=GateMode.CONCEPTOR,
        use_backward_flow=True, use_vn_auto_gate=True,
    )


def make_gates_default():
    """GATES at default capacity (~120K params) — reference."""
    return GATESPredictor(
        input_dim=5, hidden_dim=128, op_embed_dim=48,
        num_layers=4, has_io_nodes=True, num_real_ops=3,
        node_embed_dim=48, hid_dim=96,
    )


def make_gates_large():
    """GATES scaled up to ~1.0M params (FORGE-match)."""
    return GATESPredictor(
        input_dim=5, hidden_dim=448, op_embed_dim=96,
        num_layers=4, has_io_nodes=True, num_real_ops=3,
        node_embed_dim=96, hid_dim=192,
    )


def make_tagates_default():
    """TA-GATES at default capacity (~332K params) — reference."""
    return TAGATESPredictor(
        input_dim=5, hidden_dim=128, op_embed_dim=48,
        num_layers=5, time_steps=3, update_scale=0.1,
        has_io_nodes=True, num_real_ops=3,
        node_embed_dim=48, hid_dim=96, dropout=0.1,
        mlp_dims=[200], use_sigmoid=True,
    )


def make_tagates_large():
    """TA-GATES scaled up to ~1.0M params (FORGE-match)."""
    return TAGATESPredictor(
        input_dim=5, hidden_dim=224, op_embed_dim=96,
        num_layers=5, time_steps=3, update_scale=0.1,
        has_io_nodes=True, num_real_ops=3,
        node_embed_dim=96, hid_dim=160, dropout=0.1,
        mlp_dims=[200], use_sigmoid=True,
    )


def train_forge(model, data, dev, n_train):
    """Train FORGE under its self-configuring auto protocol."""
    n_params = sum(p.numel() for p in model.parameters())
    cfg = auto_training_config(n_train, n_params)
    return train_gnn_model(
        model, data, dev, HingeRankingLoss(margin=0.1),
        max_epochs=cfg["epochs"],
        weight_decay=cfg["weight_decay"],
        batch_size=cfg["batch_size"],
        warmup_epochs=cfg["warmup_epochs"],
    )


def train_gates_official(model, data, dev, n_train):
    """Train GATES/TA-GATES under their published protocol."""
    return train_gnn_model_gates_official(
        model, data, dev,
        HingeRankingLoss(margin=0.1, max_compare_ratio=4.0),
    )


# Variant registry: name -> (model_fn, train_fn, uses_vn, label)
VARIANTS = {
    # Param-matched controls
    "forge_tiny":    (make_forge_tiny,    train_forge,          True,  "FORGE-tiny (~120K, GATES-match)"),
    "forge_small":   (make_forge_small,   train_forge,          True,  "FORGE-small (~340K, TA-GATES-match)"),
    "gates_large":   (make_gates_large,   train_gates_official, False, "GATES-large (~1M, FORGE-match)"),
    "tagates_large": (make_tagates_large, train_gates_official, False, "TA-GATES-large (~1M, FORGE-match)"),
    # Reference (also in main experiment, but rerun here for self-contained table)
    "forge_default":   (make_forge_default,   train_forge,          True,  "FORGE (default, ~1M)"),
    "gates_default":   (make_gates_default,   train_gates_official, False, "GATES (default, ~120K)"),
    "tagates_default": (make_tagates_default, train_gates_official, False, "TA-GATES (default, ~332K)"),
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


def run_variant(variant_name: str, train_size: int, graphs_op, graphs_vn,
                device, n_seeds: int, results: Dict) -> Dict:
    """Run one variant at one training size across N_SEEDS, store incrementally."""
    model_fn, train_fn, uses_vn, label = VARIANTS[variant_name]
    graphs = graphs_vn if uses_vn else graphs_op

    log.info(f"--- {label}  |  N_train={train_size} ---")
    log.info(f"  N_seeds={n_seeds}")

    kts, sps, rmses, top1s, params_list, walls = [], [], [], [], [], []

    for seed in range(n_seeds):
        key = f"{variant_name}__N{train_size}__seed{seed}"
        if key in results and "metrics" in results[key]:
            r = results[key]
            kts.append(r["metrics"]["kendall_tau"])
            sps.append(r["metrics"].get("spearman", np.nan))
            rmses.append(r["metrics"].get("rmse", np.nan))
            top1s.append(r["metrics"].get("top1pct_precision", np.nan))
            params_list.append(r.get("n_params", 0))
            walls.append(r.get("wall_clock_seconds", 0))
            log.info(f"  seed={seed}: KT={r['metrics']['kendall_tau']:.4f} (resumed)")
            continue

        set_seed(seed)
        train_g, test_g = split_data(graphs, train_size, seed)
        train_n, test_n, mu, sigma = z_normalize_targets(train_g, test_g)

        model = model_fn()
        if hasattr(model, "set_n_train"):
            model.set_n_train(train_size)
        n_params = sum(p.numel() for p in model.parameters())

        t0 = time.time()
        model = train_fn(model, train_n, device, train_size)
        elapsed = time.time() - t0

        metrics = evaluate_gnn_model(model, test_n, device, mu, sigma)
        kt = metrics["kendall_tau"]
        kts.append(kt)
        sps.append(metrics.get("spearman", np.nan))
        rmses.append(metrics.get("rmse", np.nan))
        top1s.append(metrics.get("top1pct_precision", np.nan))
        params_list.append(n_params)
        walls.append(elapsed)

        results[key] = {
            "variant": variant_name,
            "label": label,
            "seed": seed,
            "train_size": train_size,
            "n_params": int(n_params),
            "wall_clock_seconds": round(elapsed, 2),
            "metrics": {k: float(v) for k, v in metrics.items()},
        }
        save_results(results)

        log.info(f"  seed={seed}: KT={kt:.4f} ({elapsed:.0f}s, {n_params:,} params)")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "label": label,
        "kts": kts, "spearmans": sps, "rmses": rmses, "top1pct": top1s,
        "n_params": int(np.mean(params_list)) if params_list else 0,
        "wall_clock_mean": float(np.mean(walls)) if walls else 0,
        "n_train": train_size,
    }


def main():
    parser = argparse.ArgumentParser(description="Parameter-matched control experiment.")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                        help=f"Seeds per variant (default: {DEFAULT_SEEDS})")
    parser.add_argument("--variants", nargs="+", default=None,
                        help="Subset of variants to run (default: all 7).")
    parser.add_argument("--train-sizes", type=int, nargs="+",
                        default=DEFAULT_TRAIN_SIZES,
                        help=f"NB-101 training sizes (default: {DEFAULT_TRAIN_SIZES})")
    args = parser.parse_args()

    log.info("=" * 70)
    log.info("PARAMETER-MATCHED CONTROL EXPERIMENT")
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
    log.info(f"Total runs:  {len(variants_to_run) * len(args.train_sizes) * args.seeds}")

    results = load_results()
    # summary[train_size][variant_name] = stats dict
    summary: Dict[int, Dict[str, Dict]] = {ts: {} for ts in args.train_sizes}
    for train_size in args.train_sizes:
        log.info("\n" + "#" * 70)
        log.info(f"# TRAINING SIZE: N={train_size}")
        log.info("#" * 70)
        for variant_name in variants_to_run:
            summary[train_size][variant_name] = run_variant(
                variant_name, train_size, graphs_op, graphs_vn,
                device, args.seeds, results,
            )

    # === Summary table per training size ===
    # Sort: param-matched controls grouped with their reference baselines
    order = ["forge_tiny", "gates_default",                      # 120K group
             "forge_small", "tagates_default",                    # 332K group
             "forge_default", "gates_large", "tagates_large"]     # 1M group

    for train_size in args.train_sizes:
        log.info("\n" + "=" * 90)
        log.info(f"PARAMETER-MATCHED CONTROL — SUMMARY  (N={train_size})")
        log.info("=" * 90)
        log.info(f"{'Variant':<40}{'Params':<14}{'KT':<22}{'Wall':<10}")
        log.info("-" * 90)

        for name in order:
            if name not in summary[train_size]:
                continue
            s = summary[train_size][name]
            kts = s["kts"]
            if not kts:
                continue
            kt_str = f"{np.mean(kts):.4f} ± {np.std(kts, ddof=1):.4f}"
            params_str = f"{s['n_params']:,}"
            wall_str = f"{s['wall_clock_mean']:.0f}s"
            log.info(f"{s['label']:<40}{params_str:<14}{kt_str:<22}{wall_str:<10}")

        # === Pairwise comparisons (the headline) ===
        log.info(f"\n--- HEADLINE COMPARISONS  (N={train_size}) ---")
        pairs = [
            ("forge_tiny", "gates_default", "FORGE-tiny vs GATES (120K group)"),
            ("forge_small", "tagates_default", "FORGE-small vs TA-GATES (332K group)"),
            ("forge_default", "gates_large", "FORGE vs GATES-large (1M group)"),
            ("forge_default", "tagates_large", "FORGE vs TA-GATES-large (1M group)"),
        ]
        for f, b, label in pairs:
            if f not in summary[train_size] or b not in summary[train_size]:
                continue
            if not summary[train_size][f]["kts"] or not summary[train_size][b]["kts"]:
                continue
            f_kt = np.mean(summary[train_size][f]["kts"])
            b_kt = np.mean(summary[train_size][b]["kts"])
            delta = f_kt - b_kt
            winner = "FORGE WINS" if delta > 0 else "BASELINE WINS"
            log.info(f"  {label}: ΔKT = {delta:+.4f}  [{winner}]")

    # === Cross-size capacity-scaling summary ===
    # Does GATES-large beat GATES-default? Does FORGE-tiny beat its own scale?
    if len(args.train_sizes) > 1:
        log.info("\n" + "=" * 90)
        log.info("CAPACITY-SCALING DIAGNOSTICS  (does adding params help?)")
        log.info("=" * 90)
        scaling_pairs = [
            ("gates_default", "gates_large", "GATES: default → large (120K → 1M)"),
            ("tagates_default", "tagates_large", "TA-GATES: default → large (332K → 1M)"),
            ("forge_tiny", "forge_default", "FORGE: tiny → default (120K → 1M)"),
            ("forge_small", "forge_default", "FORGE: small → default (332K → 1M)"),
        ]
        for small, large, label in scaling_pairs:
            log.info(f"\n  {label}")
            for ts in args.train_sizes:
                if small not in summary[ts] or large not in summary[ts]:
                    continue
                if not summary[ts][small]["kts"] or not summary[ts][large]["kts"]:
                    continue
                s_kt = np.mean(summary[ts][small]["kts"])
                l_kt = np.mean(summary[ts][large]["kts"])
                delta = l_kt - s_kt
                log.info(f"    N={ts}: {s_kt:.4f} → {l_kt:.4f}  (Δ={delta:+.4f})")

    # Save final summary alongside per-seed results
    summary_path = RESULTS_PATH.replace(".json", "_summary.json")
    serializable = {
        str(ts): {
            name: {kk: (vv if not isinstance(vv, np.ndarray) else vv.tolist())
                   for kk, vv in v.items()}
            for name, v in s.items()
        }
        for ts, s in summary.items()
    }
    with open(summary_path, "w") as f:
        json.dump(serializable, f, indent=2, default=float)
    log.info(f"\nResults saved to {RESULTS_PATH}")
    log.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
