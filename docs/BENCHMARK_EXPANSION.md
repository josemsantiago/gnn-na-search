# FORGE: Multi-Benchmark Evaluation

## Supported Benchmarks

FORGE is evaluated across four NAS benchmarks covering diverse search spaces, topology structures, and evaluation methodologies.

### NAS-Bench-101 (Ying et al., ICML 2019)

The primary evaluation benchmark. 423,624 unique architectures on CIFAR-10, each trained 3 times at 108 epochs.

| Property | Value |
|---|---|
| Architectures | 423,624 |
| Operation types | 5 (input, conv1x1-bn-relu, conv3x3-bn-relu, maxpool3x3, output) |
| Topology | Variable (2-7 nodes, DAG) |
| Ground truth | Mean validation accuracy over 3 runs at 108 epochs |
| Input/output nodes | Yes (distinguished, indices 0 and 4) |
| GATES mode | Dual embedding (matches official NasBench101FlowArchEmbedder) |

NB-101 is the only benchmark with variable topology, enabling the ~63% variance decomposition analysis (operations vs. topology). Our training fractions (0.05%-10%) yield training sets of 211 to 42,362 architectures.

### NAS-Bench-201 (Dong & Yang, ICLR 2020)

Cross-dataset evaluation. 15,625 architectures evaluated on 3 image classification datasets.

| Property | Value |
|---|---|
| Architectures | 15,625 |
| Operation types | 5 (none, skip_connect, nor_conv_1x1, nor_conv_3x3, avg_pool_3x3) |
| Topology | Fixed (4 nodes, fully connected DAG) |
| Datasets | CIFAR-10, CIFAR-100, ImageNet16-120 |
| Ground truth | Test accuracy at 200 epochs |
| Input/output nodes | No (all nodes are operation nodes) |
| GATES mode | Generic (unified embedding for all node types) |

NB-201's fixed topology means ALL performance variance comes from operation choice. This directly tests whether operation-aware gating (FORGE's core mechanism) provides value when topology is constant. Training sizes: 50, 100, 200, 500 architectures.

### NAS-Bench-301 (Siems et al., ICLR 2021)

Surrogate benchmark for the DARTS search space, the most widely-used continuous NAS space.

| Property | Value |
|---|---|
| Search space | ~10^18 architectures (DARTS cells) |
| Surrogate | GIN-based ensemble trained on ~60K evaluations |
| Operation types | 7 DARTS ops + 3 structural types (input, output, intermediate) = 10 total |
| Topology | DARTS cell structure: 4 intermediate nodes, 2 inputs, 1 output |
| Ground truth | Surrogate-predicted validation accuracy |
| Input/output nodes | Present but at non-standard indices (7, 8); treated as operation types |
| GATES mode | Generic (unified embedding; io nodes at non-standard positions) |

NB-301 tests FORGE on a fundamentally different search space structure (continuous, cell-based) with more operation types (10 vs. 5). The 64+ possible operation pairs (vs. 25 for NB-101) increase the value of the adaptive gate's complexity control. Training size: 500 architectures, 10 seeds.

### TransNAS-Bench-101 (Duan et al., CVPR 2021)

Cross-task evaluation. 4,096 micro-space architectures evaluated on 7 diverse tasks.

| Property | Value |
|---|---|
| Architectures | 4,096 (micro search space) |
| Operation types | 5 (none, skip_connect, nor_conv_1x1, nor_conv_3x3, avg_pool_3x3) |
| Topology | Fixed (4 nodes, fully connected DAG) |
| Tasks | scene classification, object classification, autoencoder, surface normal, jigsaw, room layout, semantic segmentation |
| Task metrics | valid_top1 (classification/jigsaw), valid_ssim (autoencoder/normal), valid_neg_loss (room_layout), valid_mIoU (segmentsemantic) |
| Input/output nodes | No (all nodes are operation nodes) |
| GATES mode | Generic (unified embedding) |

TransNAS tests whether FORGE generalizes across fundamentally different tasks. If pair-conditioned gating helps for classification AND autoencoding AND segmentation, the mechanism captures a universal property of operation interactions, not a task-specific artifact. Training size: 100 architectures per task, 10 seeds.

## Benchmark Coverage Matrix

| Property | NB-101 | NB-201 | NB-301 | TransNAS |
|---|---|---|---|---|
| Variable topology | Yes | No | Constrained | No |
| Multiple datasets/tasks | No | 3 datasets | No | 7 tasks |
| Ground truth type | Actual training | Actual training | Surrogate | Actual training |
| Num operation types | 5 | 5 | 10 | 5 |
| Distinguished io nodes | Yes | No | Non-standard | No |
| Search space size | 423K | 15.6K | ~10^18 | 4K |
| GATES embedding mode | Dual (official) | Generic | Generic | Generic |

This coverage provides four independent tests of FORGE's generalization:
1. **NB-101:** Variable topology, the standard NAS predictor benchmark.
2. **NB-201:** Fixed topology, cross-dataset transfer.
3. **NB-301:** Different search space structure (DARTS), more operation types.
4. **TransNAS:** Cross-task transfer across 7 diverse computer vision tasks.

## References

1. Dong, X. & Yang, Y. (2020). NAS-Bench-201: Extending the Scope of Reproducible NAS. ICLR.
2. Duan, Y., et al. (2021). TransNAS-Bench-101: Improving Transferability and Generalizability of Cross-Task NAS. CVPR.
3. Siems, J., et al. (2021). NAS-Bench-301 and the Case for Surrogate Benchmarks. ICLR Workshop.
4. Ying, C., et al. (2019). NAS-Bench-101: Towards Reproducible Neural Architecture Search. ICML.
