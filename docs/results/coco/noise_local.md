# Label-noise sweep on the local COCO crops

> These are archived crop classification results. See the [study notes](README.md) for the original calibration procedure and the clean rerun.

## Accuracy on task-1 objects after task 4 (forgetting; higher is better)

| noise kind | method | clean | 5% | 10% | 20% |
|---|---|---|---|---|---|
| nearest | 1-NN | 67.9 (n=1) | 64.9 ± 0.2 (n=3) | 61.9 ± 0.5 (n=3) | 55.6 ± 0.9 (n=3) |
| nearest | NCM | 43.4 (n=1) | 41.6 ± 0.2 (n=3) | 39.7 ± 0.6 (n=3) | 35.9 ± 0.7 (n=3) |
| nearest | SLDA | 63.3 (n=1) | 62.0 ± 0.1 (n=3) | 60.0 ± 0.6 (n=3) | 55.1 ± 1.0 (n=3) |
| nearest | keyframe memory | 73.9 (n=1) | 72.2 ± 1.1 (n=3) | 71.9 ± 1.7 (n=3) | 67.7 ± 0.8 (n=3) |
| nearest | linear + replay, including delta budget | 44.6 (n=1) | 41.2 ± 1.4 (n=3) | 38.3 ± 1.7 (n=3) | 35.0 ± 1.0 (n=3) |
| nearest | linear + replay, same MB | 41.6 (n=1) | 39.5 ± 1.8 (n=3) | 37.1 ± 0.9 (n=3) | 34.3 ± 0.7 (n=3) |
| nearest | linear, joint | 79.6 (n=1) | 79.0 ± 0.2 (n=3) | 78.7 ± 0.2 (n=3) | 77.4 ± 0.4 (n=3) |
| nearest | linear, task by task, no replay | 33.5 (n=1) | 30.4 ± 0.7 (n=3) | 27.3 ± 0.7 (n=3) | 22.9 ± 1.0 (n=3) |
| uniform | 1-NN | 67.9 (n=1) | 64.6 ± 0.2 (n=3) | 61.4 ± 0.4 (n=3) | 54.6 ± 0.7 (n=3) |
| uniform | NCM | 43.4 (n=1) | 41.7 ± 0.2 (n=3) | 41.2 ± 0.2 (n=3) | 40.0 ± 0.5 (n=3) |
| uniform | SLDA | 63.3 (n=1) | 62.2 ± 0.2 (n=3) | 61.6 ± 0.4 (n=3) | 59.7 ± 0.2 (n=3) |
| uniform | keyframe memory | 73.9 (n=1) | 72.8 ± 0.3 (n=3) | 71.4 ± 1.3 (n=3) | 71.1 ± 0.7 (n=3) |
| uniform | linear + replay, including delta budget | 44.6 (n=1) | 43.4 ± 1.0 (n=3) | 42.6 ± 1.3 (n=3) | 41.9 ± 0.7 (n=3) |
| uniform | linear + replay, same MB | 41.6 (n=1) | 41.0 ± 1.0 (n=3) | 40.0 ± 1.0 (n=3) | 38.5 ± 1.3 (n=3) |
| uniform | linear, joint | 79.6 (n=1) | 79.3 ± 0.2 (n=3) | 79.7 ± 0.4 (n=3) | 79.7 ± 0.3 (n=3) |
| uniform | linear, task by task, no replay | 33.5 (n=1) | 28.4 ± 0.7 (n=3) | 22.4 ± 0.6 (n=3) | 14.6 ± 1.2 (n=3) |

## Accuracy on all seen objects after task 4

| noise kind | method | clean | 5% | 10% | 20% |
|---|---|---|---|---|---|
| nearest | 1-NN | 60.3 (n=1) | 57.9 ± 0.2 (n=3) | 55.4 ± 0.6 (n=3) | 50.0 ± 0.6 (n=3) |
| nearest | NCM | 52.4 (n=1) | 51.1 ± 0.2 (n=3) | 50.0 ± 0.4 (n=3) | 47.1 ± 0.4 (n=3) |
| nearest | SLDA | 63.9 (n=1) | 63.3 ± 0.1 (n=3) | 62.2 ± 0.6 (n=3) | 59.3 ± 0.3 (n=3) |
| nearest | keyframe memory | 65.8 (n=1) | 64.4 ± 0.5 (n=3) | 63.8 ± 0.6 (n=3) | 60.6 ± 0.3 (n=3) |
| nearest | linear + replay, including delta budget | 51.9 (n=1) | 50.1 ± 0.6 (n=3) | 48.6 ± 0.6 (n=3) | 46.2 ± 0.4 (n=3) |
| nearest | linear + replay, same MB | 49.4 (n=1) | 48.0 ± 0.8 (n=3) | 46.8 ± 0.5 (n=3) | 44.8 ± 0.3 (n=3) |
| nearest | linear, joint | 68.7 (n=1) | 68.5 ± 0.2 (n=3) | 68.1 ± 0.4 (n=3) | 67.0 ± 0.1 (n=3) |
| nearest | linear, task by task, no replay | 42.2 (n=1) | 40.6 ± 0.3 (n=3) | 39.3 ± 0.3 (n=3) | 36.6 ± 0.6 (n=3) |
| uniform | 1-NN | 60.3 (n=1) | 57.6 ± 0.3 (n=3) | 54.7 ± 0.6 (n=3) | 48.7 ± 0.7 (n=3) |
| uniform | NCM | 52.4 (n=1) | 51.3 ± 0.1 (n=3) | 51.2 ± 0.1 (n=3) | 50.7 ± 0.2 (n=3) |
| uniform | SLDA | 63.9 (n=1) | 63.5 ± 0.2 (n=3) | 63.3 ± 0.1 (n=3) | 62.7 ± 0.2 (n=3) |
| uniform | keyframe memory | 65.8 (n=1) | 64.5 ± 0.4 (n=3) | 63.8 ± 0.5 (n=3) | 62.7 ± 0.1 (n=3) |
| uniform | linear + replay, including delta budget | 51.9 (n=1) | 51.4 ± 0.5 (n=3) | 51.2 ± 0.9 (n=3) | 50.2 ± 0.5 (n=3) |
| uniform | linear + replay, same MB | 49.4 (n=1) | 49.0 ± 0.8 (n=3) | 48.6 ± 0.5 (n=3) | 47.4 ± 0.4 (n=3) |
| uniform | linear, joint | 68.7 (n=1) | 68.6 ± 0.1 (n=3) | 68.5 ± 0.2 (n=3) | 68.7 ± 0.1 (n=3) |
| uniform | linear, task by task, no replay | 42.2 (n=1) | 39.7 ± 0.4 (n=3) | 36.8 ± 0.5 (n=3) | 32.6 ± 0.8 (n=3) |

## Accuracy on task-1 objects after task 1 (noise cost before any forgetting)

| noise kind | method | clean | 5% | 10% | 20% |
|---|---|---|---|---|---|
| nearest | 1-NN | 83.6 (n=1) | 80.1 ± 0.2 (n=3) | 75.9 ± 1.1 (n=3) | 68.4 ± 1.3 (n=3) |
| nearest | NCM | 79.5 (n=1) | 75.0 ± 0.6 (n=3) | 69.9 ± 0.9 (n=3) | 60.6 ± 0.7 (n=3) |
| nearest | SLDA | 85.1 (n=1) | 84.4 ± 0.2 (n=3) | 81.9 ± 0.5 (n=3) | 75.2 ± 1.5 (n=3) |
| nearest | keyframe memory | 84.7 (n=1) | 82.6 ± 0.4 (n=3) | 81.7 ± 1.1 (n=3) | 76.9 ± 0.6 (n=3) |
| nearest | linear + replay, including delta budget | 85.8 (n=1) | 85.5 ± 0.2 (n=3) | 85.3 ± 0.2 (n=3) | 84.6 ± 0.5 (n=3) |
| nearest | linear + replay, same MB | 85.8 (n=1) | 85.5 ± 0.2 (n=3) | 85.3 ± 0.2 (n=3) | 84.6 ± 0.5 (n=3) |
| nearest | linear, joint | 85.8 (n=1) | 85.5 ± 0.2 (n=3) | 85.3 ± 0.2 (n=3) | 84.6 ± 0.5 (n=3) |
| nearest | linear, task by task, no replay | 85.8 (n=1) | 85.5 ± 0.2 (n=3) | 85.3 ± 0.2 (n=3) | 84.6 ± 0.5 (n=3) |
| uniform | 1-NN | 83.6 (n=1) | 79.8 ± 0.2 (n=3) | 75.2 ± 0.9 (n=3) | 67.3 ± 1.1 (n=3) |
| uniform | NCM | 79.5 (n=1) | 77.8 ± 0.1 (n=3) | 76.9 ± 0.6 (n=3) | 74.4 ± 0.5 (n=3) |
| uniform | SLDA | 85.1 (n=1) | 85.2 ± 0.3 (n=3) | 85.2 ± 0.1 (n=3) | 84.1 ± 0.3 (n=3) |
| uniform | keyframe memory | 84.7 (n=1) | 82.6 ± 0.2 (n=3) | 81.7 ± 1.2 (n=3) | 79.8 ± 0.9 (n=3) |
| uniform | linear + replay, including delta budget | 85.8 (n=1) | 85.8 ± 0.1 (n=3) | 85.7 ± 0.1 (n=3) | 85.7 ± 0.3 (n=3) |
| uniform | linear + replay, same MB | 85.8 (n=1) | 85.8 ± 0.1 (n=3) | 85.7 ± 0.1 (n=3) | 85.7 ± 0.3 (n=3) |
| uniform | linear, joint | 85.8 (n=1) | 85.8 ± 0.1 (n=3) | 85.7 ± 0.1 (n=3) | 85.7 ± 0.3 (n=3) |
| uniform | linear, task by task, no replay | 85.8 (n=1) | 85.8 ± 0.1 (n=3) | 85.7 ± 0.1 (n=3) | 85.7 ± 0.3 (n=3) |

## Objects, background competing (81-way) after task 4

| noise kind | method | clean | 5% | 10% | 20% |
|---|---|---|---|---|---|
| nearest | 1-NN | 37.6 (n=1) | 36.1 ± 0.4 (n=3) | 34.4 ± 0.4 (n=3) | 30.9 ± 0.7 (n=3) |
| nearest | NCM | 51.3 (n=1) | 50.5 ± 0.3 (n=3) | 49.5 ± 0.5 (n=3) | 46.7 ± 0.3 (n=3) |
| nearest | SLDA | 62.0 (n=1) | 61.4 ± 0.1 (n=3) | 60.4 ± 0.5 (n=3) | 57.7 ± 0.4 (n=3) |
| nearest | keyframe memory | 43.6 (n=1) | 43.1 ± 0.1 (n=3) | 42.6 ± 0.6 (n=3) | 38.9 ± 0.7 (n=3) |
| nearest | linear + replay, including delta budget | 51.8 (n=1) | 49.9 ± 0.7 (n=3) | 48.4 ± 0.5 (n=3) | 46.2 ± 0.5 (n=3) |
| nearest | linear + replay, same MB | 49.2 (n=1) | 47.8 ± 0.7 (n=3) | 46.6 ± 0.4 (n=3) | 44.7 ± 0.2 (n=3) |
| nearest | linear, joint | 40.6 (n=1) | 39.5 ± 0.2 (n=3) | 38.4 ± 0.4 (n=3) | 35.5 ± 0.2 (n=3) |
| nearest | linear, task by task, no replay | 34.1 (n=1) | 33.1 ± 0.1 (n=3) | 32.1 ± 0.2 (n=3) | 29.8 ± 0.3 (n=3) |
| uniform | 1-NN | 37.6 (n=1) | 36.0 ± 0.4 (n=3) | 34.1 ± 0.5 (n=3) | 30.1 ± 0.6 (n=3) |
| uniform | NCM | 51.3 (n=1) | 50.7 ± 0.1 (n=3) | 50.6 ± 0.1 (n=3) | 50.2 ± 0.3 (n=3) |
| uniform | SLDA | 62.0 (n=1) | 61.7 ± 0.1 (n=3) | 61.3 ± 0.0 (n=3) | 61.0 ± 0.2 (n=3) |
| uniform | keyframe memory | 43.6 (n=1) | 41.9 ± 0.6 (n=3) | 40.3 ± 1.2 (n=3) | 39.0 ± 0.3 (n=3) |
| uniform | linear + replay, including delta budget | 51.8 (n=1) | 51.2 ± 0.6 (n=3) | 51.0 ± 0.9 (n=3) | 50.1 ± 0.5 (n=3) |
| uniform | linear + replay, same MB | 49.2 (n=1) | 48.9 ± 0.8 (n=3) | 48.4 ± 0.5 (n=3) | 47.2 ± 0.4 (n=3) |
| uniform | linear, joint | 40.6 (n=1) | 39.0 ± 0.2 (n=3) | 37.3 ± 0.2 (n=3) | 34.0 ± 0.6 (n=3) |
| uniform | linear, task by task, no replay | 34.1 (n=1) | 33.0 ± 0.3 (n=3) | 31.2 ± 0.3 (n=3) | 28.2 ± 0.4 (n=3) |

## Mean of objects and background (81-way) after task 4

| noise kind | method | clean | 5% | 10% | 20% |
|---|---|---|---|---|---|
| nearest | 1-NN | 55.6 (n=1) | 54.8 ± 0.2 (n=3) | 54.0 ± 0.2 (n=3) | 52.2 ± 0.4 (n=3) |
| nearest | NCM | 32.3 (n=1) | 31.2 ± 0.1 (n=3) | 30.4 ± 0.2 (n=3) | 28.5 ± 0.2 (n=3) |
| nearest | SLDA | 47.5 (n=1) | 46.6 ± 0.1 (n=3) | 45.7 ± 0.3 (n=3) | 43.5 ± 0.3 (n=3) |
| nearest | keyframe memory | 58.1 (n=1) | 58.1 ± 0.2 (n=3) | 57.8 ± 0.3 (n=3) | 56.6 ± 0.2 (n=3) |
| nearest | linear + replay, including delta budget | 29.6 (n=1) | 28.3 ± 0.2 (n=3) | 27.6 ± 0.4 (n=3) | 26.4 ± 0.5 (n=3) |
| nearest | linear + replay, same MB | 28.9 (n=1) | 28.4 ± 0.5 (n=3) | 27.9 ± 0.2 (n=3) | 26.7 ± 0.1 (n=3) |
| nearest | linear, joint | 59.3 (n=1) | 59.2 ± 0.1 (n=3) | 59.2 ± 0.2 (n=3) | 58.7 ± 0.1 (n=3) |
| nearest | linear, task by task, no replay | 45.4 (n=1) | 44.2 ± 0.3 (n=3) | 43.5 ± 0.1 (n=3) | 42.2 ± 0.3 (n=3) |
| uniform | 1-NN | 55.6 (n=1) | 54.7 ± 0.2 (n=3) | 53.8 ± 0.3 (n=3) | 51.8 ± 0.3 (n=3) |
| uniform | NCM | 32.3 (n=1) | 31.3 ± 0.1 (n=3) | 30.7 ± 0.1 (n=3) | 29.7 ± 0.2 (n=3) |
| uniform | SLDA | 47.5 (n=1) | 46.5 ± 0.1 (n=3) | 45.8 ± 0.2 (n=3) | 44.3 ± 0.1 (n=3) |
| uniform | keyframe memory | 58.1 (n=1) | 57.4 ± 0.3 (n=3) | 57.3 ± 0.2 (n=3) | 57.3 ± 0.4 (n=3) |
| uniform | linear + replay, including delta budget | 29.6 (n=1) | 29.2 ± 0.3 (n=3) | 29.1 ± 0.4 (n=3) | 28.6 ± 0.6 (n=3) |
| uniform | linear + replay, same MB | 28.9 (n=1) | 28.7 ± 0.3 (n=3) | 28.4 ± 0.4 (n=3) | 27.8 ± 0.2 (n=3) |
| uniform | linear, joint | 59.3 (n=1) | 59.3 ± 0.1 (n=3) | 59.1 ± 0.3 (n=3) | 58.8 ± 0.4 (n=3) |
| uniform | linear, task by task, no replay | 45.4 (n=1) | 43.6 ± 0.2 (n=3) | 41.2 ± 0.4 (n=3) | 38.0 ± 0.1 (n=3) |

## Stored size (MB, f16)

| noise kind | method | clean | 5% | 10% | 20% |
|---|---|---|---|---|---|
| nearest | 1-NN | 153.4 (n=1) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) |
| nearest | NCM | 0.1 (n=1) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) |
| nearest | SLDA | 0.7 (n=1) | 0.7 ± 0.0 (n=3) | 0.7 ± 0.0 (n=3) | 0.7 ± 0.0 (n=3) |
| nearest | keyframe memory | 5.2 (n=1) | 5.2 ± 0.1 (n=3) | 5.1 ± 0.1 (n=3) | 5.3 ± 0.0 (n=3) |
| nearest | linear + replay, including delta budget | 8.2 (n=1) | 8.1 ± 0.1 (n=3) | 8.1 ± 0.1 (n=3) | 8.2 ± 0.1 (n=3) |
| nearest | linear + replay, same MB | 5.0 (n=1) | 5.1 ± 0.1 (n=3) | 5.0 ± 0.1 (n=3) | 5.2 ± 0.1 (n=3) |
| nearest | linear, joint | 153.4 (n=1) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) |
| nearest | linear, task by task, no replay | 0.1 (n=1) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) |
| uniform | 1-NN | 153.4 (n=1) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) |
| uniform | NCM | 0.1 (n=1) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) |
| uniform | SLDA | 0.7 (n=1) | 0.7 ± 0.0 (n=3) | 0.7 ± 0.0 (n=3) | 0.7 ± 0.0 (n=3) |
| uniform | keyframe memory | 5.2 (n=1) | 5.3 ± 0.1 (n=3) | 5.5 ± 0.0 (n=3) | 5.6 ± 0.1 (n=3) |
| uniform | linear + replay, including delta budget | 8.2 (n=1) | 8.3 ± 0.1 (n=3) | 8.4 ± 0.1 (n=3) | 8.7 ± 0.1 (n=3) |
| uniform | linear + replay, same MB | 5.0 (n=1) | 5.1 ± 0.1 (n=3) | 5.4 ± 0.1 (n=3) | 5.5 ± 0.1 (n=3) |
| uniform | linear, joint | 153.4 (n=1) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) | 153.4 ± 0.0 (n=3) |
| uniform | linear, task by task, no replay | 0.1 (n=1) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) | 0.1 ± 0.0 (n=3) |

Files used:

- clean 0%: clean_s0.txt
- nearest 5%: nearest_p5_s0.txt, nearest_p5_s1.txt, nearest_p5_s2.txt
- nearest 10%: nearest_p10_s0.txt, nearest_p10_s1.txt, nearest_p10_s2.txt
- nearest 20%: nearest_p20_s0.txt, nearest_p20_s1.txt, nearest_p20_s2.txt
- uniform 5%: uniform_p5_s0.txt, uniform_p5_s1.txt, uniform_p5_s2.txt
- uniform 10%: uniform_p10_s0.txt, uniform_p10_s1.txt, uniform_p10_s2.txt
- uniform 20%: uniform_p20_s0.txt, uniform_p20_s1.txt, uniform_p20_s2.txt
