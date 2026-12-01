# Progress report: pipeline, evaluator, baselines and proposal ranking

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-25
CS 7170 Advanced Perception

This covers the work up to the end of the baselines phase. Every number here comes from a results CSV on Explorer
under `/scratch/basak.r/keyframe/results/`. The folder is named next to each table. All detection numbers are task 1 only,
on a 2,000-image test subset, with one seed (details in "What these numbers are and are not").

## Summary

- The proposal and feature pipeline runs on Explorer and writes one shared cache. The test set (9,119 images) and the
  calibration set (3,978 images) are fully extracted. The task-1 training images are 23% done, and the COCO training images
  for tasks 2 to 4 have not started yet.
- The ORE evaluator is wired in, and four baselines (NCM, streaming LDA, 1-NN, linear head) run on the shared cache.
- Out of the box every baseline gets a known-class mAP of only 3.9 to 5.7. The cause is background: 91% of SAM proposals
  overlap no labelled object, and none of the methods has a way to say "this is not an object".
- Of the fixes tried so far, the best is **ranking by objectness**. A small class-agnostic objectness model scores every
  proposal, and that score is mixed into the detection confidence. No proposal is thrown away. This takes known mAP to
  12.1 to 13.9, 2.4 to 3.1 times the plain value, with no loss of unknown recall. Throwing low-objectness proposals away
  (a hard cut) does worse on every count.
- Several protocol questions need a team decision before we report anything final (end of this document).

## 1. What was built

**Code survey.** `docs/code_survey.md` maps the old Keyframe Learner onto the design in `CLAUDE.md`: what we can reuse,
what needs adapting and what is new. It ends at a stop point. Nothing in `keyframe_learner/` has been changed, and the Rust
memory work waits until the team signs off on the survey.

**Cluster.** Everything lives in `/scratch/basak.r/keyframe` (code, venv, model weights, datasets, cache, results), on
account `cs7170.202710`. Weights and data were downloaded on the login node, and the compute jobs run offline.
`docs/runbook.md` has the commands.

**Pipeline and cache.** `pipeline/extract.py` runs SAM ViT-B automatic masks, turns them into boxes, crops each box and
encodes it with frozen DINOv2 ViT-B/14 (sRGB, fp16, 768-d). It also encodes every ground-truth box. Images are split into
shards of 50. A shard's `.done` file is written last, so a killed job picks up where it stopped. The format is in
`docs/cache_format.md`, and every method reads the same files. Images are grouped into four queues:

| Queue | What | Images |
|---|---|---|
| `q0_test` | M-OWODB test list (`all_task_test`) | 9,119 |
| `q1_val` | calibration images (`all_task_val`), used only for tuning | 3,978 |
| `q2_t1` | task-1 training images (VOC) | 15,551 |
| `q3_coco` | COCO training images for tasks 2 to 4 | 95,481 |

**Evaluator.** `eval/owod_eval.py` wraps the evaluation code from the ORE repo (known mAP50, U-Recall, A-OSE, WI) rather
than reimplementing mAP.

**Baselines.** `baselines/` holds NCM, streaming LDA, 1-NN and the linear head (joint, task-by-task fine-tune, and replay at a
byte budget), all reading the shared cache. `eval/bytes.py` counts stored bytes the same way for every method. Shrinkage
for LDA and the learning rate and weight decay for the linear head are picked on calibration images. `docs/baselines.md`
describes the learning sets and the detection rule.

The detection rule is the same for every method. A proposal's best class score is compared with a threshold. The threshold
is set so that 95% of the calibration ground-truth boxes of seen classes stay known; anything below it is reported as
`unknown`. Confidence is a logistic of the distance from the threshold, and class-wise NMS runs at IoU 0.5. Nothing in this
rule reads labels of later classes.

## 2. Extraction status and cost

Progress (`20261125-015908_report_extraction_s0/extraction.csv`):

| Queue | Shards done | Images done | Done |
|---|---|---|---|
| `q0_test` | 183 / 183 | 9,119 | 100% |
| `q1_val` | 80 / 80 | 3,978 | 100% |
| `q2_t1` | 72 / 312 | 3,600 | 23.1% |
| `q3_coco` | 0 / 1,910 | 0 | 0% |

The remaining `q2_t1` and `q3_coco` jobs are submitted and waiting in the GPU queue.

Measured speed per image (`20261124-220314_report_extraction_s0/timing.csv`):

| GPU (node) | Queue | Seconds per image | SAM | DINOv2 |
|---|---|---|---|---|
| V100-SXM2 (d1019) | `q2_t1` | 3.15 | 3.00 | 0.15 |
| V100-SXM2 (d1007) | `q0_test` | 3.32 | 3.09 | 0.18 |
| V100-PCIE (c2206) | `q0_test` | 4.22 | 4.03 | 0.18 |
| T4 (d1025) | `q1_val` | 6.44 | 6.03 | 0.40 |
| V100-PCIE (c2204) | `q0_test` | 28.94 | 27.89 | 1.02 |
| V100-PCIE (c2207) | `q2_t1` | 19.44 | 18.72 | 0.70 |

SAM takes about 95% of the time. Nodes c2204, c2205 and c2207 ran six to nine times slower than other V100s, so the job
scripts now exclude them. At the d1019 rate, the 107,432 images still to do come to about 94 GPU-hours (107,432 × 3.15 s).

## 3. Baseline results without any fix

Setup for everything in sections 3 to 5:

- **Test:** the first 2,000 images of the test cache (shards 0 to 39). These are COCO val2017 images, not VOC: COCO ids
  start with `000000` and sort first.
- **Learning set:** 8,892 ground-truth boxes of the 20 task-1 classes. They come from 72 task-1 training shards, pinned in
  `results/report_train_shards.json` so every run learns from exactly the same boxes. Calibration and test images are
  excluded.
- **Calibration:** all 3,978 `all_task_val` images. Thresholds, method settings and the mixing weight below are chosen here,
  never on test.

Task 1, plain detection rule (`20261125-005743_report_plain_s0/metrics.csv`):

| Method | Known mAP50 | U-Recall | A-OSE | WI | Closed-set accuracy on test GT boxes | Stored bytes |
|---|---|---|---|---|---|---|
| NCM | 3.86 | 8.83 | 4,229 | 0.0305 | 67.7 | 30,800 |
| Streaming LDA | 4.68 | 8.99 | 4,190 | 0.0338 | 80.8 | 1,210,448 |
| 1-NN | 4.87 | 14.44 | 3,588 | 0.0315 | 69.7 | 13,667,004 |
| Linear head (joint) | 5.68 | 12.09 | 4,013 | 0.0333 | 80.1 | 13,697,764 |

The fine-tune and replay variants of the linear head give the same numbers as joint training in task 1, because there is
only one task so far. They will separate from task 2 onward.

The classifiers are fine: given a real object box, LDA and the linear head name the right class 80% of the time. The
detection numbers are low for another reason.

## 4. Why the numbers are low: background proposals

`20261125-011044_report_diagnose_pinned_s0/diagnose.csv`, same 2,000 test images:

| Measurement | Value |
|---|---|
| SAM proposals per image | 95.1 |
| Known-class test boxes covered by some proposal at IoU ≥ 0.5 | 63.4% |
| Same, at IoU ≥ 0.7 | 52.7% |
| Proposals that overlap any labelled box at IoU ≥ 0.5 | 8.9% |

So about 91 of every 100 proposals are background: parts of objects, pieces of the floor or sky, and so on. Each of them
still gets the nearest class label, and many get a confident one.

| Setting (NCM unless stated) | Known mAP50 | U-Recall | A-OSE | WI |
|---|---|---|---|---|
| Plain NCM | 3.86 | 8.83 | 4,229 | 0.0306 |
| NCM, background proposals removed using test labels | 24.10 | 9.38 | 4,467 | 0.3887 |
| Oracle labels on matched proposals (ceiling for these proposals) | 53.92 | 41.17 | 108 | 0.0114 |

Removing the background proposals with the test labels (which no real method can do) lifts NCM from 3.9 to 24.1. That gap
is what background costs. The oracle row is the best any labeller could get from SAM's boxes in this evaluator. These two rows
use test labels and are there only to explain the gap; nothing was tuned on them.

## 5. Fixing it with objectness

The idea (option 2 in our earlier discussion) is to score each proposal for "how much does this look like a whole object",
without caring which class it is. Two ways of using that score were tested:

- **Cut:** throw away proposals whose objectness is below a threshold, then run the normal detection rule.
- **Ranking:** keep every proposal and every label, and only change the confidence used to sort detections.

### 5.1 The objectness model

`baselines/objectness.py` fits a small logistic regression on proposals of task-1 training images. A proposal counts as an
object if it overlaps a labelled task-1 box at IoU ≥ 0.5, and as background otherwise. Four versions:

- `sam_iou`: SAM's own predicted mask quality, used directly.
- `geom`: geometry only. SAM's mask quality, how much of its box the mask fills, the box's size relative to the image (and
  its square), elongation, whether it sits inside a bigger proposal, and whether it touches the image border.
- `feat`: the DINOv2 feature of the crop.
- `geom+feat`: both.

How well each separates objects from background on calibration images
(`20261124-195927_objectness_study_s0/objectness.csv`). AUC is object vs background. The last column is the share of
later-class objects kept when the threshold keeps 90% of seen-class objects. That column uses later-task labels, so it is for
analysis only and chose nothing.

| Scorer | AUC | Background kept at 90% object recall | Later-class objects kept |
|---|---|---|---|
| `sam_iou` | 0.637 | 77.9% | 87.7% |
| `geom` | 0.761 | 65.8% | 87.1% |
| `feat` | 0.842 | 40.3% | 64.1% |
| `geom+feat` | 0.874 | 33.8% | 65.8% |

The feature-based scorers separate better, but they have a catch. They learn "looks like one of the 20 task-1 classes", so
they also push down objects of classes that are not known yet: only about 64 to 66% of later-class objects survive, against
87% for geometry. Geometry knows nothing about classes, so it does not have this bias.

### 5.2 Cut: small gain, costs unknown recall

Threshold set so 90% of calibration seen-class object proposals survive. Known mAP50 / U-Recall on test.
Folders: `20261125-010057_report_cut_sam_iou_s0`, `20261125-010515_report_cut_geom_s0`,
`20261125-010935_report_cut_feat_s0`, `20261125-011250_report_cut_rank_gf_s0` (alpha 0 rows).

| Method | Plain | Cut `sam_iou` | Cut `geom` | Cut `feat` | Cut `geom+feat` |
|---|---|---|---|---|---|
| Proposals kept | 100% | 78.6% | 65.9% | 43.9% | 37.7% |
| NCM | 3.86 / 8.83 | 4.12 / 8.40 | 4.31 / 8.38 | 4.77 / 6.14 | 5.78 / 6.41 |
| Streaming LDA | 4.68 / 8.99 | 5.37 / 8.55 | 5.20 / 8.24 | 5.45 / 5.29 | 6.98 / 5.72 |
| 1-NN | 4.87 / 14.44 | 5.27 / 13.85 | 5.20 / 13.57 | 5.58 / 10.15 | 6.67 / 10.63 |
| Linear head | 5.68 / 12.09 | 6.47 / 11.36 | 6.53 / 11.07 | 6.34 / 8.16 | 8.06 / 8.55 |

Even the strongest cut adds at most 2.4 points of known mAP, far below the 24 we saw with perfect removal. It also loses up
to 4.3 points of U-Recall, because unknown objects get thrown away along with the background. WI gets worse too (linear head:
0.0333 plain, 0.0592 with the `geom+feat` cut).

### 5.3 Ranking: the approach that works

**How it works.** The detection rule runs as before, so every proposal keeps its label (a known class or `unknown`) and
its confidence `c`. The objectness probability `o` is then mixed in:

```
confidence = c^(1 - alpha) × o^alpha
```

With alpha = 0 this is the plain rule. With alpha = 1 the order depends only on objectness. In between, a proposal needs to be
both a confident match and object-like to rank high. Class-wise NMS runs after the mixing. The code is `make_detections` in
`baselines/detect.py` (flag `--obj-alpha`).

**Why this helps known mAP.** AP measures order: it asks whether the true detections of a class come before the false ones.
With 91% background, many confident false detections sit at the top of each class's list. Ranking moves them down without
deleting anything.

**Why it leaves U-Recall alone.** U-Recall only asks whether an unknown object got an `unknown` box at all. It does not look
at confidence. Ranking changes no labels and removes no proposals, so the set of unknown boxes stays the same. U-Recall moves
only slightly, because NMS now keeps a different box out of some overlapping pairs.

**How alpha is chosen.** Each run tries alpha in {0, 0.25, 0.5, 0.75, 1}. For each method we pick the alpha with the best
known mAP50 on the 3,978 calibration images (`cal_known_map50` column) and report test numbers for that alpha only.

**Results, `geom+feat` objectness, no cut** (`20261125-012343_report_rank_gf_s0/metrics.csv`):

| Method | Alpha (chosen on calibration) | Calibration mAP50 | Test known mAP50 | Plain | U-Recall (plain) | A-OSE | WI (plain) |
|---|---|---|---|---|---|---|---|
| NCM | 0.75 | 18.10 | **12.06** | 3.86 | 9.08 (8.83) | 4,323 | 0.0385 (0.0305) |
| Streaming LDA | 0.5 | 21.14 | **13.89** | 4.68 | 9.28 (8.99) | 4,267 | 0.0397 (0.0338) |
| 1-NN | 0.5 | 20.34 | **13.69** | 4.87 | 14.81 (14.44) | 3,653 | 0.0363 (0.0315) |
| Linear head | 0.75 | 21.80 | **13.57** | 5.68 | 12.29 (12.09) | 4,049 | 0.0397 (0.0333) |

**Results, geometry-only objectness, no cut** (`20261125-014136_report_rank_geom_s0/metrics.csv`):

| Method | Alpha (chosen on calibration) | Calibration mAP50 | Test known mAP50 | U-Recall | A-OSE | WI |
|---|---|---|---|---|---|---|
| NCM | 0.75 | 15.86 | **10.44** | 9.08 | 4,345 | 0.0358 |
| Streaming LDA | 0.5 | 18.37 | **12.46** | 9.32 | 4,285 | 0.0363 |
| 1-NN | 0.75 | 17.45 | **11.59** | 14.88 | 3,674 | 0.0336 |
| Linear head | 0.75 | 18.54 | **11.45** | 12.40 | 4,061 | 0.0358 |

### 5.4 Why ranking is the best option so far

1. **It gives the biggest known-mAP gain.** With `geom+feat` and alpha picked on calibration, known mAP goes from 3.9 to 5.7
   up to 12.1 to 13.9, between 2.4 and 3.1 times the plain value. The best cut reached 5.8 to 8.1.
2. **It costs no unknown recall.** U-Recall goes up slightly for every method (by 0.2 to 0.4 points). Every cut lowered it.
3. **Cutting on top of ranking adds nothing.** Combining the `geom+feat` cut with ranking
   (`20261125-011250_report_cut_rank_gf_s0`, alpha chosen on calibration) gives NCM 11.96, LDA 13.72, 1-NN 13.58 and linear
   13.44 known mAP. That is no better than ranking alone (12.06, 13.89, 13.69, 13.57), and U-Recall falls to 6.51, 5.84, 10.81
   and 8.74. WI is also 1.6 to 1.7 times higher (linear head 0.0633 against 0.0397).
4. **The choice of alpha holds up on test.** Choosing alpha on calibration loses little compared with choosing it on test,
   which we are not allowed to do and checked only to see whether calibration is a good stand-in. In the `geom+feat` run, the
   test-best alpha would give NCM 12.06, LDA 14.07, 1-NN 13.69 and linear 14.35. The calibration choice is within 0.8 points
   for every method and identical for two of them. The same alpha range (0.5 to 0.75) wins for every method in both runs.
5. **It holds across all four methods,** from the smallest (NCM, 30,800 bytes) to the one that stores every example
   (1-NN, 13.7 MB). The memory will sit in the same detection rule, so the same fix should apply to it.

**Geometry-only or geometry plus features?** `geom+feat` gives 1.4 to 2.1 more points of known mAP. Geometry-only avoids
the class bias from section 5.1, and it shows: unknown AP50 at the chosen alpha is higher with geometry only for every method
(NCM 1.57 vs 1.06, LDA 1.85 vs 1.56, 1-NN 3.14 vs 2.90, linear 2.31 vs 2.09; plain is 0.40 to 0.80; `unknown_ap50` column
in the same two folders). U-Recall is about the same either way. Our recommendation is to keep both in the tables and treat
geometry-only as the cleaner open-world choice, but this is for the team to decide.

**The cost.** WI rises a little under ranking (NCM 0.0305 to 0.0385, linear 0.0333 to 0.0397 with `geom+feat`). WI counts
unknown objects that receive known labels, measured at a fixed known recall. Ranking lifts object-like proposals of every kind,
including unknown objects that were wrongly labelled as known. This is a small effect next to the cut's.

## 6. What these numbers are and are not

- **Task 1 only, one seed, 2,000 test images.** The subset is the first 40 test shards, which are COCO val2017 images.
  Tasks 2 to 4 need the COCO training extraction. No forgetting numbers exist yet.
- **Partial training data.** The task-1 learners and the objectness model use 72 of 312 task-1 training shards
  (8,892 boxes). The objectness model is fit on the first 60 of those shards.
- **WI is computed on `all_task_test`, not on ORE's `wr1` list.** Only 4,952 of the 9,903 `wr1` images are cached so
  far (`docs/eval_protocol.md`, item 8), so these WI values are not comparable with published ones.
- **Duplicates in the test list are counted twice**, as ORE's evaluator does (item 2). A `--dedupe` option exists.
- **Not comparable with published OWOD numbers.** These baselines use SAM proposals and frozen DINOv2 features, not a
  trained detector. They are for comparing methods with each other on the same cache.
- **Only option 2 has been tried.** The other two background options from our discussion (a learned background class, and
  treating background as unknown) have not been run.
- **The feature-based objectness model is trained on task-1 classes,** so it is not truly class-agnostic (section 5.1).
  It reads no labels of later classes, so it does not break the rules, but it biases against unknowns.

## 7. Decisions needed from the team

1. **Sign-off on `docs/code_survey.md`.** The Rust memory work (subspace keyframes, K-dim object space, description-length
   test) starts only after that.
2. **Background handling** (`docs/eval_protocol.md`, item 6). The baselines and the memory must treat background the same
   way. Our suggestion is objectness ranking as in section 5, with the choice between `geom` and `geom+feat` still open.
3. **Unknown threshold and post-processing** (item 7). The current default is 95% of calibration seen-class boxes kept
   known, plus class-wise NMS at 0.5.
4. **The other protocol items** in `docs/eval_protocol.md`: the test list per task (1), duplicates (2), calibration images
   removed from the training lists (3), our COCO-to-VOC XML conversion (4), whether the memory may use ORE's exemplar lists
   (5), and the WI image list (8).
5. **The description-length formula** for creating keyframes, still open from the proposal.

## 8. Next steps

- Finish extraction of the task-1 and COCO training images (jobs queued), then the missing `wr1` images for WI.
- Rerun all baselines on the full task-1 set and the full test list, then tasks 2 to 4, with more than one seed.
- After the survey sign-off, adapt the Rust memory and plug it into the same detection rule and evaluator.
- If the team agrees, try the other two background options on the same pinned data for comparison.

## Where to find things

| What | Where |
|---|---|
| Results (CSV, config, logs per run) | `/scratch/basak.r/keyframe/results/<run_id>/` |
| Commands to rerun everything | `docs/runbook.md` |
| Baseline methods and flags | `docs/baselines.md` |
| Cache format | `docs/cache_format.md` |
| Open protocol questions | `docs/eval_protocol.md` |
| Old code and reuse plan | `docs/code_survey.md` |
