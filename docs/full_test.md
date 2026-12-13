# Four-task results on the complete ORE test list

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 13, 2026

**Full test coverage, partial training.** The [published list](../eval/splits/ore_m_owodb/all_task_test.txt) contains 10,246 entries for 9,119 unique images. The evaluator retained the original order and repeated IDs. All methods shared the same 763,146 proposals and frozen features.

The exploratory K=768, q=4 memory used 94.6% fewer inference bytes than 1-NN and gained 0.92 mAP50 points at task 4. Streaming LDA reached nearly the same mAP50 with less storage. The K=256, q=16 reference retained more of its original task 1 performance but started from a lower score. Changing K and q together prevents attributing the difference to either one alone.

## Comparison after task 4

The main comparison gives equal weight to objectness and detection confidence (α=0.5). AP loss is task 1 mAP50 minus task 4 mAP50 on the original 20 classes. A negative loss means a small gain. Scores are means across the listed seeds. The ± values give sample standard deviations.

| Method | Seeds | Known mAP50 ↑ | Original classes mAP50 ↑ | AP loss ↓ | Inference MB ↓ |
|---|---:|---:|---:|---:|---:|
| Keyframes K=256, q=16 | 3 | 7.65 ± 0.09 | 17.31 | 0.09 | 1.028 |
| Keyframes K=768, q=4 | 3 | 10.08 ± 0.04 | 19.71 | 0.59 | 2.077 |
| 1-NN | 1 | 9.16 | 18.67 | 0.85 | 38.190 |
| Nearest class mean | 1 | 8.41 | 14.91 | 1.59 | 0.123 |
| Streaming LDA | 1 | 10.06 | 18.56 | 1.28 | 1.303 |
| Linear joint | 3 | 10.46 ± 0.01 | 20.27 | -0.02 | 38.313 |
| Linear fine-tuning | 3 | 4.76 ± 0.03 | 4.16 | 16.09 | 0.123 |
| Linear replay | 3 | 8.38 ± 0.07 | 15.95 | 4.30 | 0.984 |

## Storage with and without deltas

The shared [byte counter](../eval/bytes.py) budgets two bytes per float. The checkpoint columns measure serialized files, including the object space. All sizes use decimal MB. The shared encoder, proposal generator, objectness scorer and evaluation cache are excluded. Replay uses the reference memory budget separately for each task and seed.

| Task 4 memory | Budget without deltas | Budget with deltas | File size without deltas | File size with deltas |
|---|---:|---:|---:|---:|
| Keyframes K=256, q=16 | 1.028 | 1.777 | 2.058 | 3.558 |
| Keyframes K=768, q=4 | 2.077 | 2.837 | 4.156 | 5.678 |

## Open-world detection

U-Recall is the percentage of unknown objects detected. A-OSE counts unknown objects assigned a known class, averaged over seeds. WI measures the impact of unknown objects on known-class precision. Lower A-OSE and WI are better. At task 4 all 80 classes are known, so unknown metrics are undefined.

Each method uses a cutoff chosen to accept 95% of known calibration boxes. The objectness-only comparison changes how boxes are ranked while retaining that cutoff. The exploratory memory ran only at α=0.5.

### Equal-weight ranking (α=0.5)

| Task | Method | Known mAP50 ↑ | Previous mAP50 ↑ | U-Recall ↑ | A-OSE ↓ | WI ↓ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Keyframes K=256, q=16 | 17.41 | — | 11.83 | 7,989.7 | 0.0165 |
| 1 | Keyframes K=768, q=4 | 20.30 | — | 15.36 | 7,065.3 | 0.0155 |
| 1 | 1-NN | 19.52 | — | 13.04 | 8,022.0 | 0.0174 |
| 1 | Nearest class mean | 16.50 | — | 9.69 | 8,685.0 | 0.0182 |
| 1 | Streaming LDA | 19.83 | — | 11.63 | 8,400.0 | 0.0183 |
| 1 | Linear joint | 20.25 | — | 15.62 | 7,117.3 | 0.0159 |
| 1 | Linear fine-tuning | 20.25 | — | 15.62 | 7,117.3 | 0.0159 |
| 1 | Linear replay | 20.25 | — | 15.62 | 7,117.3 | 0.0159 |
| 2 | Keyframes K=256, q=16 | 12.79 | 17.17 | 13.93 | 4,881.3 | 0.0100 |
| 2 | Keyframes K=768, q=4 | 16.19 | 19.99 | 17.45 | 4,154.7 | 0.0096 |
| 2 | 1-NN | 15.37 | 19.02 | 13.18 | 5,251.0 | 0.0117 |
| 2 | Nearest class mean | 13.88 | 16.14 | 13.58 | 5,070.0 | 0.0106 |
| 2 | Streaming LDA | 16.14 | 19.32 | 12.05 | 5,437.0 | 0.0123 |
| 2 | Linear joint | 16.37 | 20.18 | 18.10 | 4,101.3 | 0.0097 |
| 2 | Linear fine-tuning | 12.58 | 13.41 | 15.18 | 4,752.0 | 0.0101 |
| 2 | Linear replay | 15.23 | 18.39 | 16.50 | 4,401.3 | 0.0097 |
| 3 | Keyframes K=256, q=16 | 9.31 | 13.00 | 4.95 | 3,802.7 | 0.0075 |
| 3 | Keyframes K=768, q=4 | 11.91 | 16.15 | 11.27 | 3,121.3 | 0.0071 |
| 3 | 1-NN | 11.25 | 15.39 | 8.89 | 3,534.0 | 0.0077 |
| 3 | Nearest class mean | 10.13 | 13.54 | 9.69 | 3,308.0 | 0.0072 |
| 3 | Streaming LDA | 11.83 | 15.95 | 8.71 | 3,475.0 | 0.0078 |
| 3 | Linear joint | 12.15 | 16.42 | 12.29 | 3,048.0 | 0.0072 |
| 3 | Linear fine-tuning | 8.03 | 11.04 | 5.91 | 3,808.7 | 0.0079 |
| 3 | Linear replay | 10.81 | 15.02 | 8.72 | 3,497.3 | 0.0077 |
| 4 | Keyframes K=256, q=16 | 7.65 | 9.39 | — | — | — |
| 4 | Keyframes K=768, q=4 | 10.08 | 11.94 | — | — | — |
| 4 | 1-NN | 9.16 | 11.26 | — | — | — |
| 4 | Nearest class mean | 8.41 | 10.00 | — | — | — |
| 4 | Streaming LDA | 10.06 | 11.90 | — | — | — |
| 4 | Linear joint | 10.46 | 12.24 | — | — | — |
| 4 | Linear fine-tuning | 4.76 | 5.54 | — | — | — |
| 4 | Linear replay | 8.38 | 10.21 | — | — | — |

### Objectness-only ranking (α=1.0)

| Task | Method | Known mAP50 ↑ | Previous mAP50 ↑ | U-Recall ↑ | A-OSE ↓ | WI ↓ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Keyframes K=256, q=16 | 16.10 | — | 11.87 | 8,005.0 | 0.0166 |
| 1 | 1-NN | 17.01 | — | 13.07 | 8,045.0 | 0.0176 |
| 1 | Nearest class mean | 16.12 | — | 9.68 | 8,701.0 | 0.0184 |
| 1 | Streaming LDA | 18.21 | — | 11.62 | 8,434.0 | 0.0185 |
| 1 | Linear joint | 18.99 | — | 15.62 | 7,117.7 | 0.0158 |
| 1 | Linear fine-tuning | 18.99 | — | 15.62 | 7,117.7 | 0.0158 |
| 1 | Linear replay | 18.99 | — | 15.62 | 7,117.7 | 0.0158 |
| 2 | Keyframes K=256, q=16 | 13.26 | 16.63 | 13.94 | 4,887.7 | 0.0099 |
| 2 | 1-NN | 13.78 | 17.56 | 13.18 | 5,247.0 | 0.0115 |
| 2 | Nearest class mean | 13.76 | 16.66 | 13.58 | 5,067.0 | 0.0104 |
| 2 | Streaming LDA | 15.20 | 18.87 | 12.04 | 5,456.0 | 0.0122 |
| 2 | Linear joint | 15.89 | 19.82 | 18.12 | 4,109.0 | 0.0096 |
| 2 | Linear fine-tuning | 12.13 | 14.59 | 15.19 | 4,754.0 | 0.0099 |
| 2 | Linear replay | 14.28 | 18.09 | 16.51 | 4,407.0 | 0.0096 |
| 3 | Keyframes K=256, q=16 | 9.71 | 13.51 | 4.96 | 3,807.3 | 0.0075 |
| 3 | 1-NN | 10.06 | 13.87 | 8.89 | 3,545.0 | 0.0076 |
| 3 | Nearest class mean | 10.01 | 13.65 | 9.70 | 3,317.0 | 0.0071 |
| 3 | Streaming LDA | 11.04 | 15.11 | 8.72 | 3,489.0 | 0.0077 |
| 3 | Linear joint | 11.75 | 16.08 | 12.33 | 3,055.7 | 0.0071 |
| 3 | Linear fine-tuning | 7.76 | 11.17 | 5.93 | 3,816.7 | 0.0078 |
| 3 | Linear replay | 9.83 | 13.99 | 8.72 | 3,502.0 | 0.0077 |
| 4 | Keyframes K=256, q=16 | 8.10 | 9.81 | — | — | — |
| 4 | 1-NN | 8.10 | 10.12 | — | — | — |
| 4 | Nearest class mean | 8.20 | 9.92 | — | — | — |
| 4 | Streaming LDA | 9.18 | 11.09 | — | — | — |
| 4 | Linear joint | 9.98 | 11.89 | — | — | — |
| 4 | Linear fine-tuning | 4.51 | 5.69 | — | — | — |
| 4 | Linear replay | 7.71 | 9.77 | — | — | — |

## Scope and verification

Training uses the [pilot selection](../pipeline/local_pilot.py), which omits VOC 2012 and samples COCO images by task. Calibration also uses a subset. Some images had appeared in older calibration experiments. The current split keeps calibration, training and test images separate. Frozen DINOv2 pretraining may have included concepts treated as unknown here. These results compare memories on fixed boxes and cannot establish superiority over detectors trained with other backbones, proposals or data.

The [earlier report](../output/pdf/keyframe.pdf) covers the smaller pilot. Its ablations and class-addition timings belong to that pilot.

The numbers here come from `study.csv`, `coverage.csv` and `runs.csv` under `results/modal/full_test/tables/` at source revision `13d1eb1089ac088032faedcb3d4c3931898264b2`. The [audit](../experiments/local_tables.py) checks the split, seeds, replay budgets and published test order. All 18 runs passed. The downloaded and recomputed tables matched byte for byte.

Follow the [reproduction guide](local_study.md) to run or audit the study. Raw outputs and caches are kept out of Git.
