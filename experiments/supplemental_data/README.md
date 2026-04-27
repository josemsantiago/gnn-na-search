# Supplemental Experiment Data

Pre-campaign experiments that support paper claims. All conducted with the finalized FORGE configuration (h=64, oe=24, Cg=0.1, Cw=1.0, ema=0.2, margin=0.2).

## Directory Structure

### init_optimization/
**Paper section:** Appendix — Universal Configuration Selection
- `forge_init_sweep_results.json` — 80 random configs × 4 conditions (NB-101 N=423/2118, NB-201 N=50/200). Proves h=64 is optimal across benchmarks.
- `forge_init_strategy_results.json` — 7 init strategies (Kaiming, Xavier, Orthogonal, etc.) × 4 conditions. Proves Kaiming uniform is best for FORGE.

### beta_shrinkage_analysis/
**Paper section:** Section 3.2 — Hierarchical Wiener Shrinkage
- `beta_sweep_results.json` — C_width sweep [0.5-50] on NB-101/NB-201. Proves β provides +0.007 KT on small N, neutral on large N.
- `c_learning_test.json` — C_gate/C_width learning dynamics with N-compensated LR. Proves C_gate converges from any init; C_width is performance-robust.

### cross_benchmark_validation/
**Paper section:** Section 5 — Results
- `final_validation_fixed_baselines.json` — FORGE vs GATES vs TA-GATES (all triple-verified at published best) on NB-101 + NB-201. 9/9 FORGE wins.
- `nb201_cross_validation.json` — NB-201 across CIFAR-10, CIFAR-100, ImageNet16-120.
- `nb301_transnas_validation.json` — NB-301 (DARTS) + TransNAS-Bench-101.
- `cross_bench_validation.json` — Extended N-scaling analysis across all benchmarks.

### param_matched_control/
**Paper section:** Section 5.5 — Parameter-Matched Comparison
- `param_matched_control_results.json` — FORGE-tiny (121K) vs GATES-large (971K). Proves architecture > parameters.
- `param_matched_control_results_summary.json` — Summary statistics.
