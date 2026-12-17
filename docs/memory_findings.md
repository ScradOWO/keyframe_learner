# Why the memory rejected more crops from newer classes

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 16, 2026

For Section V-E we used a December 1 pilot with ground-truth crops from VOC 2007 and COCO val2017. We fitted a fixed PCA basis on Task 1 VOC features. The cost of the discarded dimensions is the same for every class, so it can push a crop below the acceptance threshold without changing which class wins.

## Cost of discarded dimensions

The [pilot CSV](results/pilots/crop_diagnostic.csv) preserves the original run names and selected fields from each run’s `metrics.csv`. The five Task 4 rows give the mean cost per crop in the `off` column for K = 256, q = 16, seed 0.

| Class group | Crop source | Mean cost, rounded to bits |
|---|---|---:|
| Task 1 | VOC | 21 |
| Task 1 | COCO | 109 |
| Task 2 | COCO | 258 |
| Task 3 | COCO | 482 |
| Task 4 | COCO | 251 |

## Acceptance after Task 3

We set the threshold to accept 95% of known calibration crops. The Task 3 rows with `novelty=raw` give the fraction of each test group that passed this threshold, regardless of the predicted class.

- With K = 256 and q = 16, seed 0, the memory accepted **99.3%** of Task 1 VOC crops, **97.3%** of Task 1 COCO crops and **74.1%** of Task 3 crops. The 99.3% figure refers to VOC alone.
- With K = 768 and q = 4, Task 3 acceptance was **95.3 ± 0.5%**. This is the mean and population standard deviation of `kept T3` across seeds 0, 1 and 2. Both K and q changed, so the comparison cannot isolate the effect of the projection.

This early pilot used a COCO split whose training images overlap some ORE test IDs. We use it to examine crop scores only. The [four-task detection results](results/README.md) come from separate runs.
