# Unknown -> labeled: cluster-named labels against ground truth

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 16, 2026

Darshan Kedari ran the cluster promotion study with up to 80 clusters per task. The [classifiers](../../../scripts/cil_baselines.py) can predict only classes named by the simulated teacher. The tables summarize the runs. Individual logs are unavailable.

## What the simulated teacher got right

| clusters / budget | boxes named right | purity (mean over tasks) | classes recovered (mean per task) | boxes left unlabeled |
|---|---|---|---|---|
| k=20, budget 5 | 59.6 ± 1.3 (n=3)% | 64.3 (n=1)% | 13.4 of 20 | 0.0 ± 0.0 (n=3) |
| k=40, budget 5 | 64.0 ± 0.6 (n=3)% | 68.9 (n=1)% | 16.9 of 20 | 0.0 ± 0.0 (n=3) |
| k=80, budget 5 | 67.6 ± 0.6 (n=3)% | 72.3 (n=1)% | 18.6 of 20 | 0.0 ± 0.0 (n=3) |

## Accuracy on task-1 objects after task 4 (forgetting; higher is better)

| method | ground truth | k=20, budget 5 | k=40, budget 5 | k=80, budget 5 |
|---|---|---|---|---|
| 1-NN | 67.9 (n=1) | 67.9 ± 0.0 (n=3) | 67.9 ± 0.0 (n=3) | 67.9 ± 0.0 (n=3) |
| NCM | 43.4 (n=1) | 41.9 ± 1.0 (n=3) | 42.2 ± 1.2 (n=3) | 42.5 ± 0.4 (n=3) |
| SLDA | 63.3 (n=1) | 63.7 ± 1.0 (n=3) | 62.9 ± 1.2 (n=3) | 62.7 ± 0.1 (n=3) |
| keyframe memory | 73.9 (n=1) | 73.0 ± 0.2 (n=3) | 73.3 ± 0.2 (n=3) | 73.8 ± 0.5 (n=3) |
| linear + replay, including delta budget | 44.6 (n=1) | 43.5 ± 0.6 (n=3) | 42.1 ± 0.7 (n=3) | 42.7 ± 0.7 (n=3) |
| linear + replay, same MB | 41.6 (n=1) | 41.3 ± 0.4 (n=3) | 40.3 ± 0.5 (n=3) | 40.5 ± 0.6 (n=3) |
| linear, joint | 79.6 (n=1) | 78.8 ± 0.3 (n=3) | 79.0 ± 0.4 (n=3) | 79.5 ± 0.2 (n=3) |
| linear, task by task, no replay | 33.5 (n=1) | 30.3 ± 0.5 (n=3) | 31.0 ± 0.6 (n=3) | 32.2 ± 0.6 (n=3) |

## Accuracy on all seen objects after task 4

| method | ground truth | k=20, budget 5 | k=40, budget 5 | k=80, budget 5 |
|---|---|---|---|---|
| 1-NN | 60.3 (n=1) | 55.9 ± 0.6 (n=3) | 57.3 ± 0.7 (n=3) | 58.0 ± 0.2 (n=3) |
| NCM | 52.4 (n=1) | 45.6 ± 0.5 (n=3) | 47.5 ± 1.0 (n=3) | 49.4 ± 1.2 (n=3) |
| SLDA | 63.9 (n=1) | 57.4 ± 0.7 (n=3) | 58.7 ± 0.9 (n=3) | 59.9 ± 0.8 (n=3) |
| keyframe memory | 65.8 (n=1) | 59.3 ± 1.0 (n=3) | 60.8 ± 0.6 (n=3) | 62.0 ± 0.5 (n=3) |
| linear + replay, including delta budget | 51.9 (n=1) | 44.7 ± 1.6 (n=3) | 46.0 ± 0.1 (n=3) | 48.2 ± 1.1 (n=3) |
| linear + replay, same MB | 49.4 (n=1) | 43.1 ± 1.6 (n=3) | 44.8 ± 0.1 (n=3) | 46.1 ± 0.6 (n=3) |
| linear, joint | 68.7 (n=1) | 62.2 ± 0.5 (n=3) | 63.4 ± 0.2 (n=3) | 65.0 ± 0.1 (n=3) |
| linear, task by task, no replay | 42.2 (n=1) | 35.8 ± 1.0 (n=3) | 37.4 ± 0.2 (n=3) | 39.1 ± 0.3 (n=3) |

## Objects, background competing (81-way) after task 4

| method | ground truth | k=20, budget 5 | k=40, budget 5 | k=80, budget 5 |
|---|---|---|---|---|
| 1-NN | 37.6 (n=1) | 35.1 ± 0.2 (n=3) | 35.8 ± 0.5 (n=3) | 36.2 ± 0.1 (n=3) |
| NCM | 51.3 (n=1) | 45.0 ± 0.7 (n=3) | 46.7 ± 1.0 (n=3) | 48.4 ± 1.1 (n=3) |
| SLDA | 62.0 (n=1) | 55.6 ± 0.7 (n=3) | 56.9 ± 0.8 (n=3) | 57.8 ± 0.8 (n=3) |
| keyframe memory | 43.6 (n=1) | 40.4 ± 0.6 (n=3) | 41.4 ± 0.4 (n=3) | 41.7 ± 0.5 (n=3) |
| linear + replay, including delta budget | 51.8 (n=1) | 44.6 ± 1.6 (n=3) | 45.8 ± 0.2 (n=3) | 48.1 ± 1.1 (n=3) |
| linear + replay, same MB | 49.2 (n=1) | 42.8 ± 1.7 (n=3) | 44.6 ± 0.1 (n=3) | 45.9 ± 0.6 (n=3) |
| linear, joint | 40.6 (n=1) | 37.6 ± 0.3 (n=3) | 38.3 ± 0.2 (n=3) | 38.6 ± 0.2 (n=3) |
| linear, task by task, no replay | 34.1 (n=1) | 29.2 ± 1.0 (n=3) | 30.5 ± 0.3 (n=3) | 31.6 ± 0.3 (n=3) |

## Stored size (MB, f16)

| method | ground truth | k=20, budget 5 | k=40, budget 5 | k=80, budget 5 |
|---|---|---|---|---|
| 1-NN | 153.4 (n=1) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) |
| NCM | 0.1 (n=1) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) |
| SLDA | 0.7 (n=1) | 0.7 ± 0.0 (n=3) | 0.7 ± 0.0 (n=3) | 0.7 ± 0.0 (n=3) |
| keyframe memory | 5.2 (n=1) | 5.1 ± 0.0 (n=3) | 5.2 ± 0.0 (n=3) | 5.3 ± 0.1 (n=3) |
| linear + replay, including delta budget | 8.2 (n=1) | 6.2 ± 0.1 (n=3) | 7.4 ± 0.1 (n=3) | 7.9 ± 0.0 (n=3) |
| linear + replay, same MB | 5.0 (n=1) | 3.8 ± 0.0 (n=3) | 4.6 ± 0.0 (n=3) | 5.0 ± 0.1 (n=3) |
| linear, joint | 153.4 (n=1) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) |
| linear, task by task, no replay | 0.1 (n=1) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) |

Files used:

- ground truth: clean_s0.txt
- k=20, budget 5: promote_k20_b5_s0.txt, promote_k20_b5_s1.txt, promote_k20_b5_s2.txt
- k=40, budget 5: promote_k40_b5_s0.txt, promote_k40_b5_s1.txt, promote_k40_b5_s2.txt
- k=80, budget 5: promote_k80_b5_s0.txt, promote_k80_b5_s1.txt, promote_k80_b5_s2.txt
