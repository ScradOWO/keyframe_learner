# What limits the keyframe memory, and what to change

Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-01. CS 7170 Advanced Perception.

> Historical crop experiments. The old COCO val2017 training split overlaps ORE test IDs. The [December 13 study](local_study.md) and current crop script use disjoint image roles. Use those for all new comparisons.

This follows PR #2, which found that the memory loses old classes' boxes to new keyframes and that one shared unknown
cutoff drops the newest classes first. Both effects show up locally on a small crop-level copy of M-OWODB that runs the
same `kfmem` binary and driver (`baselines/keyframe.py`). The copy separates the causes and tests fixes. Every number
below comes from a `metrics.csv` under `results/` (run ids in brackets; the script is `scripts/kfmem_mini_owod.py`). Every
choice reads calibration crops only; test crops are only scored.

## Summary

| finding | evidence (test crops) | fix | cost |
|---|---|---|---|
| The newest classes fall below the unknown cut because the task-1 object space drops what makes them different, and the dropped part is charged the same way for every class | task-3 classes keep 0.741 at the 95% cut, task-1 classes 0.993; their dropped part costs 482 bits vs 21 | `--kf-K 768` (no projection): kept 0.953 ± 0.005 | about 1.7x the bytes (1.59 vs 0.95 MB) |
| `q = 16` makes new keyframes too expensive, so the memory is close to one keyframe per class | 24 keyframes for 20 classes after task 1 | `--kf-q 4`: task-1 accuracy 0.745 to 0.806, macro after task 4 0.616 to 0.645 | 0.07 MB |
| Old classes lose their COCO-image boxes to new classes. Most of this is domain shift (VOC-trained classes, COCO crops) and every method has it | task-1 classes on COCO crops after task 4: memory 0.354, SLDA 0.503, NCM 0.351 | no fix found; calibration offsets move errors from old to new classes | |
| The memory's bits are the best unknown score we have | unknown AUROC 0.875 / 0.857 / 0.751 after tasks 1-3, SLDA 0.833 / 0.810 / 0.708 | keep | |

Best configuration found: `--kf-K 768 --kf-q 4`, the rest as in the M-OWODB runs.

## The test bed

`scripts/kfmem_mini_owod.py` builds a crop-level M-OWODB from the local pilot features (DINOv2 ViT-B/14, same crops as the
pilots):

- Task 1: the 20 VOC classes from VOC 2007 train crops (10,483 rows).
- Tasks 2-4: the M-OWODB task-2, 3 and 4 classes from COCO val2017 train crops of our pilot split (2,116, 1,781 and 2,118
  rows). VOC classes inside COCO images stay unlabelled, as in M-OWODB.
- Calibration: the crops of the calibration images of both datasets (3,725). Test: 15,645 crops (11,516 VOC, 4,129 COCO).
- Object space: a PCA of 36,656 unlabelled VOC crops (ground-truth and background), like the task-1 proposals of the
  cluster runs.
- Unknowns after task t: test crops of the classes of later tasks.

The script rebuilds every bit score in Python from the saved state and asserts it matches kfmem's own output, then splits
each score into its terms. It reproduces the cluster result: task-1 classes on COCO crops fall to 0.398 after task 2
[20261201-112517], where PR #2 measured 0.377 on calibration boxes.

Limits: ground-truth crops only (no background proposals, so no detection AP). One split of COCO val2017, with about 100
crops per class in tasks 2-4 (M-OWODB has far more). The effects below should be checked on the cluster.

## 1. Why the newest classes get flagged

The object space is fitted once on task-1 proposals. A row's part outside it (its dropped squared length) is charged by
one isotropic term that is the same for every keyframe, so it never changes a label (`docs/memory.md`). But it does change
the best score, and so the unknown decision. Mean dropped-part bits per group (K = 256, q = 16) [20261201-112517]:

| task-1 classes, VOC crops | task-1 classes, COCO crops | task 2 | task 3 | task 4 |
|---|---|---|---|---|
| 21 | 109 | 258 | 482 | 251 |

Later classes sit far from the task-1 space, so their own boxes look as novel as unknowns do. At the 95% calibration cut
after task 3, the memory keeps 0.993 of task-1 boxes and 0.741 of task-3 boxes. This is PR #2's rule (b) collapse (0.332
of task-2 boxes kept, NCM 0.663): NCM has no object space.

Two fixes, measured after task 3:

| | task-3 boxes kept | unknowns flagged | unknown AUROC |
|---|---|---|---|
| K = 256 (now), 3 seeds | 0.729 ± 0.009 | 0.166 ± 0.005 | 0.764 |
| K = 256, dropped-part variance per keyframe, used for the novelty only | 0.832 | 0.205 | 0.766 |
| K = 768 (no projection), q = 4, 3 seeds | 0.953 ± 0.005 | 0.291 ± 0.011 | 0.752 |

[20261201-112517, 20261201-113220, 20261201-113243; 20261201-112355; 20261201-112814, 20261201-113233, 20261201-113350]

- **The per-keyframe variance** stores one more number per keyframe: the mean dropped length of its members, shrunk
  toward the shared value like the other variances. It is simulated in Python here and would need a kfmem change.
  Used for labels it hurts: task-1 classes on COCO crops fall from 0.667 to 0.544 after task 1. So it fits only the novelty.
- **K = 768** removes the term entirely. This branch makes `--kf-K 768` work. Before, it charged a 768 x 768 identity
  basis (about 1.2 MB), and the gate rule clipped every known row to 0.

## 2. q = 16 under-grows the memory

The description-length test charges q bits per stored number. A 40-row pool fits a candidate with r = 4 directions
(r is capped at n / 10). At K = 256 that costs 16 x (256 + 4 x 256 + 5) = 20,560 bits, or 514 bits per pooled row, so
pools almost never pay. Task 1 ends with 24 keyframes for 20 classes. Two-part MDL usually prices a parameter at about
(1/2) log2 n bits, 3 to 5 bits for 40 to 1,000 rows. That is a model-selection price; storage is counted in bytes either way.

| K, q | keyframes after task 4 | MB | task 1: VOC / COCO crops | after task 4: macro over the 5 groups | runs |
|---|---|---|---|---|---|
| 256, 16 (now) | 104 | 0.88 | 0.745 ± 0.020 / 0.681 ± 0.018 | 0.616 ± 0.010 | 3 seeds |
| 256, 8 | 107 | 0.90 | 0.785 / 0.720 | 0.637 | 20261201-112856 |
| 256, 4 | 118 | 0.95 | 0.806 ± 0.001 / 0.738 ± 0.003 | 0.645 ± 0.003 | 3 seeds |
| 256, 2 | 180 | 1.10 | 0.804 / 0.749 | 0.655 | 20261201-112849 |
| 768, 16 | 98 | 1.46 | 0.781 / 0.729 | 0.646 | 20261201-112804 |
| 768, 4 | 100 | 1.59 | 0.812 ± 0.003 / 0.761 ± 0.004 | 0.660 ± 0.002 | 3 seeds |
| NCM | | | 0.723 / 0.689 | 0.617 | 20261201-112517 |
| SLDA | | | 0.836 / 0.801 | 0.692 | 20261201-112517 |

MB counts keyframes and basis at 2 bytes per number. Lower q mostly helps the old classes. The task-2 classes lose about
3 points (0.717 to 0.685 at K = 256).

## 3. Old classes losing boxes to new ones

After task 2, the task-1 classes on COCO crops drop from 0.667 to 0.398 (K = 256, q = 16). For the wrongly labelled ones,
the winning new keyframe is both a closer fit (22 bits less Mahalanobis) and tighter (29 bits less log-det)
[20261201-112517]. The old classes were learned from VOC crops only, and new classes learned from COCO crops fit COCO-style
crops better. NCM (0.689 to 0.501) and SLDA (0.801 to 0.622) lose the same boxes, so this is mostly the VOC-to-COCO shift
of M-OWODB, not the memory.

Calibration offsets (`--kf-bias cal`) trade old for new. After task 2 at K = 256, q = 16, task-1 COCO crops rise from
0.398 to 0.680, while task-2 crops fall from 0.743 to 0.619. At K = 768, q = 4 the macro after task 4 does not move (0.650
with offsets, 0.661 without) [20261201-112814].

## 4. What did not help

- **Whitening the object space** by its own spread, or by the pooled task-1 within-class covariance: +1 to +3 points at
  K = 256. At K = 768 it costs 7 to 23 points on task-1 classes [20261201-112119, 20261201-112922].
- **An object space fitted on task-1 ground-truth crops only**, with labels unused: macro 0.650 vs 0.646, and the newest
  classes kept 0.688 vs 0.720 [20261201-113045].
- **Shrinkage κ from 30 to 1,000** at K = 768, q = 4: macro 0.661 to 0.666 [20261201-113018, 20261201-113029,
  20261201-113040].
- **Labelling by Mahalanobis distance without the log-det**, as FeCAM does: +5 to +8 points after task 1. But the newest
  classes collapse once broad old keyframes compete (task 3: 0.760 to 0.363). A log-det weight chosen on calibration
  changes accuracy by about 1 point.
- **One in-space residual variance for every keyframe** (HDDA's "common b"), frozen after task 1, at scoring time only:
  macro after task 4 goes 0.612 to 0.620 (K = 256, q = 16), 0.646 to 0.653 (K = 256, q = 4) and 0.662 to 0.664
  (K = 768, q = 4). The unknown scores do not improve [20261201-113812, 20261201-113754, 20261201-113801].
- **One offset per task** (BiC-style), chosen on calibration crops for the best mean per-task accuracy: +3 macro points
  after task 2 at K = 256, q = 16 (0.604 to 0.634), and at most +1 after task 4 in every configuration (same runs).

So score calibration is worth 1 to 3 points. The large changes come from q and K, which are about the memory's capacity
and its input space.

## 5. Memory vs SLDA, best configuration

| | memory (K = 768, q = 4) | SLDA |
|---|---|---|
| macro accuracy after task 4 | 0.660 | 0.692 |
| task-4 classes (about 100 crops each) | 0.588 | 0.672 |
| unknown AUROC after tasks 1 / 2 / 3 | 0.875 / 0.857 / 0.751 | 0.833 / 0.810 / 0.708 |
| unknowns flagged at the 95% cut, tasks 1 / 2 / 3 | 0.491 / 0.488 / 0.277 | 0.341 / 0.424 / 0.369 |

SLDA labels better, mostly on the small new classes, where its covariance pooled over all classes helps most. The memory
is better at telling known from unknown, which is the project's claim.

## 6. Quirks in the detection code (from reading it, not measured)

1. **One score does two jobs.** `detect.make_detections_nv` uses the rule's novelty both to flag unknowns and as the
   confidence that ranks known detections (`logistic(|nv| / scale)`). A rule that flags better can still lose known mAP
   through worse ranking, so the PR #2 rule table mixes the two. Ranking every rule's known detections by one fixed score
   would separate them. This affects every method.
2. **Confidences tie.** They lie in [0.5, 1) and ORE's evaluator writes them with 3 decimals.
3. **kfmem has no background model.** About 91% of SAM proposals are background (`docs/pilot_report.tex`), and only the
   shared objectness ranker can tell them apart. The COCO pilot memory scores a proposal by the bits it saves over
   background keyframes (`scripts/coco_detect.py`). How background is handled is an open team question (CLAUDE.md).

## 7. Methods from the literature

From a literature search on 2026-12-01. The ids are arXiv ids, and the paper numbers were not re-checked here.

| method | what it does | bears on | status |
|---|---|---|---|
| FeCAM (Goswami et al., NeurIPS 2023, 2309.14062) | per-class Mahalanobis without log-det, covariance shrinkage, correlation normalisation | per-class bit scales | tested: labelling without log-det helps task 1 only (section 4) |
| HDDA (Bouveyron et al., 2007) | our classifier: subspace plus residual per class; a shared residual variance often does better | per-keyframe σ² | tested: +1 point (section 4) |
| BiC (Wu et al., CVPR 2019, 1905.13260), logit adjustment (Menon et al., ICLR 2021, 2007.07314) | per-task or per-class correction of new-class scores on held-out data | old vs new classes | tested: +1 to +3 points (section 4); PR #2's offsets are the per-class version |
| C-FeCAM (Goswami et al., CVPRW 2024, 2404.06622), RDA (Friedman, 1989) | shrink a new class toward similar old classes' covariances, not toward a sphere | small new classes (where SLDA wins) | not tested; needs a kfmem change |
| Relative Mahalanobis (Ren et al., 2021, 2106.09022) | novelty = score under the class minus score under one global Gaussian | unknown rule | close to PR #2's null rule, which had the best known mAP under rule (b) |
| ViM (Wang et al., CVPR 2022, 2203.10807) | the residual outside the principal subspace as a novelty signal | why the dropped part flags unknowns | consistent with section 1: at K = 256 that residual is the strongest unknown signal, and it also flags new classes |
| PROB (Zohar et al., CVPR 2023, 2212.01424) | one class-agnostic Gaussian for objectness, times the class probability | background proposals | an "any object" memory, like the null memory, could be used the same way |
| No Time to Train (Espinosa et al., 2507.02798) | frozen SAM2 and DINOv2-L, features pooled inside each mask from one full-image pass, no training: 71.2 nAP50 on VOC novel classes | known mAP | the closest training-free result; matches stretch goal 4 (pool inside the box vs crop then encode) |

The last row matters most for known mAP. Our crops each take a separate DINOv2 pass (about 95 per image) and lose
context. Pooling inside masks from one full-image pass is cheaper and, in that paper, far more accurate. It is a stretch
goal, so it needs the team's go-ahead.

## 8. Next runs on Explorer

Each is a flag change on the current code; choose on calibration columns only.

1. `--kf-q 4` at K = 256, plus q = 8. This is the cheapest change.
2. `--kf-K 768 --kf-q 4`. This should end the newest-class collapse; check that bytes stay acceptable.
3. Run both with `--rules all`, so PR #2's rule decision is made on the better memory.
4. If known mAP is to move, try mask-pooled DINOv2 features (stretch goal 4) on the VOC pilot first.

## For the team to decide

- q is part of the description-length formula, which CLAUDE.md lists as a team question.
- K = 768 is outside the planned K in {32, 64, 256} ablation.
- A per-keyframe dropped-part variance, if K stays below 768, is a kfmem change.
- Ranking all rules' known detections by one score changes the detection rule shared by every method.
- How background proposals are handled.
