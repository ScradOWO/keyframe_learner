# M-OWODB evaluation protocol

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 14, 2026

## Splits and labels

The [ORE lists](../eval/splits/ore_m_owodb/) and [upstream evaluator](../eval/ore_ref/) retain their original formats at revision `23890f188cd1a6801c6ac0e3dacd78b8572b8c29`. The project wrapper in [owod_eval.py](../eval/owod_eval.py) supplies file access and single-process equivalents of the Detectron2 interfaces and calls ORE's evaluation functions. The reference sources and published files remain unchanged.

Each task introduces 20 classes. Training uses only nondifficult boxes of that task's new classes in its training list. Images assigned to test or calibration are excluded from training, even when the published lists overlap. The 3,978 unique calibration images supply thresholds and model selection. The other classes remain unknown during evaluation until their task arrives.

All methods score the same proposals. The evaluator retains all 10,246 entries of [all_task_test.txt](../eval/splits/ore_m_owodb/all_task_test.txt), including repeats, while extraction runs once per unique image. As in the upstream evaluator, repeated entries affect the count of positives. COCO annotations are converted locally to VOC XML with floor plus one for the top left, ceiling for the bottom right and crowd annotations marked difficult. Differences from the authors' converted XML are possible.

## Detection and metrics

The main comparison uses geometric and feature-based objectness fitted on the first 60 task 1 training shards. Every proposal survives the objectness filter. The best class score is compared with a calibration cutoff, then detection confidence and objectness receive equal geometric weight. Class-wise non-maximum suppression uses IoU 0.5. A separate α = 1 experiment ranks proposals solely by objectness. Each method has its own cutoff.

- Known mAP50 averages the per-class AP at IoU 0.5 over all classes seen so far. Previous-class AP and current-class AP report the two subsets separately.
- Task 1 loss measures the drop on the same first 20 classes. It does not compare averages over changing class sets.
- U-Recall measures detection recall for the pooled unknown class. Unknown AP50 also reflects precision.
- A-OSE counts open-set errors where unknown objects receive known labels. WI measures the impact of unknown objects on precision at recall 0.8. Both use the same all-task test list in this study. A separate WR1 evaluation was not run.
- Task 4 has no unknown classes. The comparison leaves unknown metrics blank for that task.

The [published comparisons](../eval/published/CITATIONS.md) use different backbones and proposals. The memory does not refine the SAM boxes. DINOv2 pretraining may have exposed the encoder to categories that the incremental classifier treats as unknown.
