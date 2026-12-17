# SAM proposal coverage in the Task 1 pilot

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 16, 2026

For Section V-D we checked the first 2,000 images in the test cache, all from COCO val2017. SAM generated 190,204 proposals. We used IoU ≥ 0.5 for both measurements.

| What we counted | Denominator | Result |
|---|---|---:|
| Known-class boxes covered by at least one proposal | All known-class ground-truth boxes | 63.4% |
| Proposals overlapping at least one labeled box | All SAM proposals | 8.9% |

The first percentage tells us how often a classifier had a suitable box to label. The second tells us how many candidate boxes matched any annotation. A proposal can overlap an unlabeled object, so low overlap alone does not establish that the proposal contains only background.

The [source row](results/pilots/proposal_diagnostic.csv) comes from `20261125-011044_report_diagnose_pinned_s0/diagnose.csv`, setting `stats`. We rounded `proposal_recall_iou50_pct` and `proposals_matching_gt_iou50_pct` to one decimal place. This November 25 pilot covered a subset of the [full evaluation](results/README.md).
