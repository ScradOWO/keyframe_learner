# Results on M-OWODB

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 14, 2026

The full study uses the same 9,119 test images at all four tasks. Each task adds 20 known classes. The common setting uses the geometry and feature ranker, α = 0.5, all proposals and 95% known acceptance on calibration boxes. See the [protocol](../eval_protocol.md) for duplicate IDs, split overlap and evaluation details.

See [eight annotated test images](../detections/README.md) for examples of recognition, unknown predictions and errors across tasks.

For the separate COCO crop experiments, see [label noise, screening and cluster promotion](coco/README.md).

## Detection and retention

Each task column shows known mAP50. Loss compares the same first 20 classes after tasks 1 and 4. Memory counts the state needed at inference in decimal MB. A small loss can accompany low initial AP, so the retained original-class AP appears alongside it.

| Method | Seeds | T1 | T2 | T3 | T4 | T4 original 20 | Loss ↓ | MB ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Keyframes K=256 q=16 | 3 | 20.54 | 14.57 | 10.45 | 8.55 | 19.75 | 0.78 | 1.581 |
| Keyframes K=768 q=4 | 3 | 22.57 | 16.90 | 12.50 | 10.48 | 20.71 | 1.86 | 9.567 |
| 1-NN | 1 | 21.77 | 16.08 | 11.85 | 9.76 | 19.25 | 2.51 | 598.540 |
| Nearest class mean | 1 | 18.37 | 14.82 | 10.75 | 8.87 | 16.45 | 1.91 | 0.123 |
| Streaming LDA | 1 | 21.83 | 16.60 | 12.16 | 10.26 | 19.31 | 2.52 | 1.303 |
| Joint linear | 1 | 23.72 | 18.05 | 13.31 | 11.33 | 22.26 | 1.46 | 598.663 |
| Fine-tuned linear | 1 | 23.72 | 5.87 | 4.10 | 1.02 | 0.00 | 23.72 | 0.123 |
| Matched replay | 3 | 23.72 | 12.21 | 9.78 | 6.98 | 11.49 | 12.23 | 1.476 |
| Replay 1 MB | 1 | 23.72 | 13.59 | 10.26 | 7.10 | 11.93 | 11.79 | 0.984 |
| Replay 5 MB | 1 | 23.72 | 16.16 | 11.96 | 9.05 | 18.16 | 5.56 | 4.918 |
| Replay 20 MB | 1 | 23.72 | 17.29 | 12.38 | 9.99 | 20.73 | 2.99 | 19.920 |

Task 4 sample standard deviations across seeds 0, 1 and 2 were 0.04 mAP50 points for the reference, 0.08 for K=768 and 0.10 for matched replay. The other baselines were measured once on Explorer. The earlier runs had no Git metadata and are labeled accordingly. The same training shards, test list and task counts were verified across runs. Training scripts and hardware differed between the two sets of runs.

## Unknown objects

Each cell lists tasks 1, 2 and 3 in order. U-Recall is a percentage. Higher recall and AP are better. Lower A-OSE and WI are better. A-OSE is averaged over seeds. Task 4 has no unknown categories.

| Method | U-Recall | Unknown AP50 | A-OSE | WI |
|---|---|---|---|---|
| Keyframes K=256 q=16 | 12.04 / 14.76 / 6.19 | 1.92 / 1.72 / 0.37 | 7993.3 / 4746.0 / 3698.0 | 0.0175 / 0.0102 / 0.0077 |
| Keyframes K=768 q=4 | 16.97 / 15.34 / 10.62 | 3.03 / 1.28 / 0.43 | 6645.7 / 4629.3 / 3229.3 | 0.0157 / 0.0112 / 0.0077 |
| 1-NN | 14.28 / 9.62 / 8.08 | 2.08 / 0.46 / 0.19 | 7742.0 / 6282.0 / 3796.0 | 0.0185 / 0.0138 / 0.0082 |
| Nearest class mean | 8.72 / 13.74 / 10.36 | 0.90 / 1.31 / 0.48 | 9019.0 / 4982.0 / 3197.0 | 0.0201 / 0.0110 / 0.0075 |
| Streaming LDA | 10.92 / 9.90 / 7.60 | 1.32 / 0.83 / 0.25 | 8708.0 / 5957.0 / 3633.0 | 0.0202 / 0.0137 / 0.0083 |
| Joint linear | 15.29 / 12.80 / 11.92 | 2.30 / 1.32 / 0.58 | 7481.0 / 5649.0 / 3297.0 | 0.0180 / 0.0130 / 0.0076 |
| Fine-tuned linear | 15.29 / 6.96 / 4.40 | 2.30 / 0.26 / 0.07 | 7481.0 / 6666.0 / 4087.0 | 0.0180 / 0.0134 / 0.0084 |
| Matched replay | 15.27 / 7.91 / 6.71 | 2.29 / 0.37 / 0.16 | 7481.3 / 6498.3 / 3856.0 | 0.0179 / 0.0133 / 0.0083 |
| Replay 1 MB | 15.29 / 8.16 / 6.53 | 2.30 / 0.38 / 0.13 | 7481.0 / 6448.0 / 3845.0 | 0.0180 / 0.0135 / 0.0084 |
| Replay 5 MB | 15.29 / 8.72 / 8.08 | 2.30 / 0.53 / 0.22 | 7481.0 / 6361.0 / 3697.0 | 0.0180 / 0.0134 / 0.0085 |
| Replay 20 MB | 15.29 / 9.57 / 8.47 | 2.30 / 0.67 / 0.30 | 7481.0 / 6283.0 / 3677.0 | 0.0180 / 0.0135 / 0.0084 |

K=768 detected more unknown objects than streaming LDA on each task. Its task 3 unknown AP50 was only 0.43. Background proposals and duplicate boxes can lower precision, so recall alone gives an incomplete picture.

## Memory and update cost

The common budget charges two bytes per floating-point value and counts integers at their actual widths. It includes the projection when present and excludes the shared encoder, proposal generator, objectness ranker and evaluation cache. Actual file sizes include the projection and float32 state. Removing the optional member coefficients preserves scoring.

| Task 4 model | Budget, MB | Budget with deltas, MB | Files, MB | Files with deltas, MB |
|---|---:|---:|---:|---:|
| Keyframes K=256 q=16 | 1.581 | 14.039 | 3.165 | 28.083 |
| Keyframes K=768 q=4 | 9.567 | 22.024 | 19.135 | 44.060 |

The class cost study independently added each of the 20 task 2 classes to the task 1 model. These medians come from the earlier seed-zero [cost run](add_class_cost.csv). They exclude feature extraction. Replay can shrink its buffer to make room for the head.

| Method | Seconds per class | Bytes added |
|---|---:|---:|
| Keyframes K=256 q=16 | 0.92215 | 17,478.0 |
| 1-NN | 0.00420 | 8,059,259.5 |
| Nearest class mean | 0.00575 | 1,540.0 |
| Streaming LDA | 0.02905 | 1,540.0 |
| Joint linear | 2.36165 | 8,060,797.5 |
| Fine-tuned linear | 0.28820 | 1,538.0 |
| Replay 5 MB | 0.47010 | -9,221.0 |

## Controlled ablations

These seed-zero Explorer rows hold the ranking weight fixed at 0.5. The first row is the contemporary reference for this sweep. Keep it separate from the later three-seed result. The acceptance sweep illustrates a trade-off and was not used to select a new cutoff on test images.

| Setting | Acceptance | T3 U-Recall | T4 mAP50 | T4 MB |
|---|---:|---:|---:|---:|
| K256, dl | 95% | 6.23 | 8.58 | 1.489 |
| K32, dl | 95% | 4.03 | 6.14 | 0.276 |
| K64, dl | 95% | 4.69 | 6.80 | 0.509 |
| K256, one | 95% | 6.15 | 8.37 | 1.094 |
| K256, dl | 80% | 14.85 | 6.93 | 1.489 |
| K256, dl | 90% | 9.37 | 8.11 | 1.489 |
| K256, dl | 99% | 2.64 | 8.84 | 1.489 |
| K256, gate | 95% | 6.11 | 8.53 | 1.595 |

Here dl uses description length, one limits each class to one keyframe and gate grows on rejection. The full-width experiment changes both K and q, so its gain cannot be attributed to either parameter alone.

## Published comparisons

The [paper tables and sources](../../eval/published/CITATIONS.md) refer to detectors with different backbones and proposal mechanisms. These comparisons give context for the full systems. They do not isolate the memory.

| Detector | T4 mAP50 | T1 U-Recall | T2 U-Recall | T3 U-Recall |
|---|---:|---:|---:|---:|
| ORE (no EBUI) | 25.3 | 4.9 | 2.9 | 3.9 |
| OW-DETR | 27.8 | 7.5 | 6.2 | 5.7 |
| PROB | 31.5 | 19.4 | 17.4 | 19.6 |
| CAT | 29.9 | 23.7 | 19.1 | 24.4 |

## Source tables

The report uses two earlier diagnostics. [SAM proposal coverage](../progress_report.md) supports Section V-D, and [crop costs and acceptance](../memory_findings.md) support Section V-E. Each note links to the measurements for that pilot.

- The [keyframe count table](keyframe_counts.csv) lists training crops and frozen groups per class in the Task 4 reference checkpoint for seed 0. The [visual guide](../figures/README.md) compares four examples.
- [Comparison](comparison.csv) contains the 11 internal methods and four published detectors. Blank cells indicate unavailable or inapplicable values.
- [Study](study.csv), [runs](runs.csv) and [coverage](coverage.csv) contain the nine three-seed runs and the ranking control for reference and replay. The reference budget limits replay separately by task and seed. Integer quotas can leave some capacity unused.
- [Per-class AP](per_class.csv) contains the seen classes for each internal comparison at α = 0.5. [All full runs](all_full_runs.csv) contains 2,408 metric rows from 45 completed runs, including calibration, ranking, growth, bias and rejection variants. [Settings](settings.json) records the arguments and available source information for each run. Machine-specific paths have been shortened or removed.
- [Pilot tables](pilots/) preserve the earlier partial-training experiments. Files prefixed `subset_` use 2,248 test images. Files prefixed `full_test_` use all test images with pilot training. Neither set contributes to the tables above.
