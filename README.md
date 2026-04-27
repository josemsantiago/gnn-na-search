# FORGE: Factorized Operation-aware Regime-adaptive Graph Encoding

A self-configuring GNN predictor for neural architecture search. FORGE introduces pre-aggregation pair-conditioned gating with Wiener/Tikhonov adaptive shrinkage that automatically adjusts model complexity to the training data regime. It is the first NAS predictor whose gate expressiveness self-calibrates across benchmarks and sample sizes without manual tuning.

**Anonymous submission -- AutoML 2026**

---

## Key Results

NAS-Bench-101, Kendall's tau (mean +/- std), 30 seeds per cell. FORGE uses h=64, oe=24, C_gate=0.1.

| Model | N=211 (0.05%) | N=423 (0.1%) | N=2118 (0.5%) | N=4236 (1%) |
|-------|:---:|:---:|:---:|:---:|
| **FORGE (ours)** | **.599 +/- .016** | **.645 +/- .007** | **.702 +/- .002** | **.706 +/- .002** |
| TA-GATES | .571 +/- .018 | .610 +/- .018 | .671 +/- .010 | .688 +/- .006 |
| GATES | .572 +/- .020 | .614 +/- .013 | .676 +/- .011 | .698 +/- .008 |
| GIN | .549 +/- .016 | .594 +/- .008 | .656 +/- .005 | .670 +/- .004 |
| GAT | .458 +/- .039 | .515 +/- .034 | .586 +/- .013 | .595 +/- .013 |
| GCN | .482 +/- .029 | .524 +/- .015 | .560 +/- .006 | .569 +/- .007 |
| Random Forest | .428 +/- .022 | .470 +/- .017 | .536 +/- .006 | .549 +/- .004 |

All FORGE vs. baseline differences are statistically significant (seed-paired Wilcoxon signed-rank, Bonferroni-corrected).

---

## Quick Start

### 1. Install

```bash
git clone <repo-url>
cd gnn-na-search
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# PyTorch (auto-detects CUDA/MPS/CPU)
pip install torch torchvision torchaudio

# PyTorch Geometric + extensions
pip install torch-geometric
pip install torch-scatter torch-sparse torch-cluster \
    -f https://data.pyg.org/whl/torch-$(python -c "import torch; print(torch.__version__)")+cpu.html

# FORGE package (editable) + all dependencies (including NAS benchmarks)
pip install -r requirements.txt
pip install -e .
```

### 2. Download benchmark data

```bash
mkdir -p data/raw/{nb101,nb201,nb301,transnas}
# NAS-Bench-101 (~500 MB)
wget https://storage.googleapis.com/nasbench/nasbench_only108.tfrecord -P data/raw/nb101/
```

NB-201, NB-301, and TransNAS are optional -- the runner skips missing benchmarks gracefully. See the `data/` section below for download links.

### 3. Quick validation (~2 hours, 2 seeds)

```bash
python scripts/run_experiments.py --experiment all --quick
```

This runs all 7 models across NB-101 (+ NB-201, ablation, ensemble, diagnostics) with 2 seeds at reduced training sizes. Confirms the full pipeline works and produces tables/figures in `experiments/publication_<timestamp>/`.

### 4. Full reproduction (~20 hours, 30 seeds)

```bash
python scripts/run_experiments.py --experiment all --seeds 30
```

Individual experiments:

```bash
python scripts/run_experiments.py --experiment nb101     # Main comparison (840 runs)
python scripts/run_experiments.py --experiment ablation  # Component ablation (950 runs)
python scripts/run_experiments.py --experiment nb201     # Cross-dataset (2160 runs)
python scripts/run_experiments.py --experiment nb301     # DARTS surrogate (225 runs)
python scripts/run_experiments.py --experiment transnas  # Cross-task (2100 runs)
python scripts/run_experiments.py --experiment ensemble  # Ensemble comparison
python scripts/run_experiments.py --experiment diagnostics  # Gate visualization
```

Resume is automatic -- re-running the same command skips completed runs.

---

## FORGE Configuration

Default hyperparameters (from `afoi_predictor.py`):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `hidden_dim` | 64 | Hidden dimension (auto-scaled by `auto_h` for large N) |
| `op_embed_dim` | 24 | Operation embedding dimension |
| `num_layers` | `auto_K(graphs)` | GNN layers (3-7, from graph diameter; default 5) |
| `conceptor_C` | 0.1 | Learned shrinkage constant (C_gate, per layer) |
| `C_width` | 1.0 | Width shrinkage constant (fixed) |
| `gate_mode` | CONCEPTOR | Wiener-conceptor adaptive filter |
| `dropout` | `auto_dropout(wd)` | Dropout rate (co-regularized with weight decay + beta) |
| `margin` | 0.2 | Hinge ranking loss margin |
| `ema` | 0.2 | Exponential moving average for variance estimates |

Training is self-configuring via `auto_training_config()`: epochs, batch size, and weight decay scale automatically with N and model size.

---

## Requirements

| Component | Version |
|-----------|---------|
| Python | 3.8+ (tested on 3.11) |
| PyTorch | 2.0+ |
| torch-geometric | 2.3+ |
| torch-scatter | Latest |
| TensorFlow | 2.x (NB-101 tfrecord reading only) |

Full dependency list in `requirements.txt` / `requirements-lock.txt`.

---

## Tests

```bash
python -m pytest tests/
```

216 tests across 8 modules covering model correctness, loss functions, metrics, graph conversion, feature extraction, uncertainty quantification, and end-to-end integration.

---

## Project Structure

```
gnn-na-search/
  gnn_nas/
    models/
      afoi_predictor.py      # FORGE predictor (h=64, conceptor gating, backward flow, VN auto-gate)
      afoi_layer.py           # AFOI layer (6 gate modes, learned C per layer)
      backward_flow.py        # Backward GCN + embedding refinement
      gates_reimpl.py         # GATES reimplementation (dual-embedding + generic)
      tagates_reimpl.py       # TA-GATES reimplementation
      virtual_node.py         # Virtual node augmentation + VNAutoGate
      gin.py, gat.py, gcn.py  # GNN baselines
    data/
      graph_converter.py      # Architecture DAG -> PyG Data
      nasbench_official_reader.py, nasbench201.py, nasbench301.py, transnasbench.py
    training/
      losses.py               # HingeRanking, ListMLE, MSE, etc.
      metrics.py              # Kendall tau, Spearman, NDCG, top-k
    evaluation/
      statistics.py           # Wilcoxon, Bonferroni, bootstrap CI
      figures.py              # Publication figures (300 DPI, PDF+PNG)
    utils/
      model_utils.py          # auto_h, auto_K, auto_dropout, auto_training_config
      device.py               # MPS/CUDA/CPU + seed control
  scripts/
    run_experiments.py        # Main runner (8 experiments, resume, --quick)
    run_low_n_ablation.py     # Low-N ablation (supplementary)
    run_param_matched_control.py  # Parameter-matched control (supplementary)
    setup_nb301.py            # NB-301 ConfigSpace fix + model download
  tests/                      # 216 tests (8 modules)
  experiments/                # Results, tables, figures per campaign
  data/raw/                   # Benchmark data (not tracked)
```

---

## Benchmark Data

| Benchmark | File | Download |
|-----------|------|----------|
| NAS-Bench-101 | `data/raw/nb101/nasbench_only108.tfrecord` | `wget https://storage.googleapis.com/nasbench/nasbench_only108.tfrecord` |
| NAS-Bench-201 | `data/raw/nb201/NATS-tss-v1_0-3ffb9-simple.tar` | [Google Drive](https://drive.google.com/file/d/17_saCsj_krKjlCBLOJEpNtzPXArMCqxU) |
| NAS-Bench-301 | `data/raw/nb301/` | Auto-downloaded by `python scripts/setup_nb301.py` |
| TransNAS-Bench-101 | `data/raw/transnas/transnas-bench_v10141024.pth` | [Google Drive](https://drive.google.com/drive/folders/1HlLr2ihZX_ZuV3lJX_4i7q4w-ZBdhJ6o) |

TransNAS-Bench API must be cloned separately:

```bash
git clone --depth 1 https://github.com/yawen-d/TransNASBench.git vendor/TransNASBench
```

---

## Citation

```bibtex
@inproceedings{anonymous2026forge,
  title={FORGE: Factorized Operation-aware Regime-adaptive Graph Encoding},
  author={Anonymous},
  booktitle={International Conference on Automated Machine Learning (AutoML)},
  year={2026}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
