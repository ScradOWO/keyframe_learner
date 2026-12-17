# Baselines

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 14, 2026

Code in `baselines/`. Every baseline reads the same cache (`docs/cache_format.md`), learns from the same boxes, uses the same
unknown rule and is scored by the same ORE evaluator. The methods differ only in how they score a feature.

## Methods

| Name | What it keeps | Score of class c |
|---|---|---|
| `ncm` | one mean and one count per class | minus squared distance to the class mean |
| `slda` | class means, counts, one shared 768 x 768 covariance | LDA discriminant; shrinkage chosen on calibration boxes |
| `knn` | every training example | minus distance to the nearest example of class c |
| `linear_joint` | every training example, plus the head | logit of a head retrained from scratch on all seen classes |
| `linear_ft` | the head only | logit of one head trained task by task on new data only |
| `linear_replay_<B>MB` | head plus a class-balanced random buffer, B MB in total | logit of a task-by-task head that also trains on the buffer |

Streaming LDA keeps running sums, so its covariance after task t equals the one computed from all data up to t; a test checks
this. The linear heads use AdamW for 30 epochs with logits of unseen classes masked out. Their learning rate (1e-3, 1e-2
or 1e-1) and weight decay (1e-4 or 1e-2) are picked once, by joint-head accuracy on calibration boxes. Storage comes from `eval/bytes.count_bytes`, the counter every method uses, with floats
at 2 bytes. Replay budgets include the head, and each stored example costs 768 f16 values plus a one-byte label.

The [four-task study](reproduce.md) selects linear hyperparameters on task 1 only. The `--match-replay` option takes a reference metrics CSV and recomputes the total replay limit at each task, including the head. With `--fixed-alpha`, each requested ranking is evaluated independently. Use the same alpha across methods, without selecting on test AP.

## What a task learns from

Task t learns from the ground-truth boxes of its own 20 classes in the images of the [ORE training lists](../eval/splits/ore_m_owodb/) (`t1_train.txt` through `t4_train.txt`). Test and calibration images
are excluded, and so are difficult or crowd boxes. Boxes of other classes in those images are never read
(`data.learning_set`, with a test). Features are scaled to RMS 1 per row before any method sees them.

## From scores to detections (`baselines/detect.py`)

1. Each SAM proposal gets the best score over the classes seen so far.
2. The threshold tau is set on calibration ground-truth boxes of the seen classes so that 95% of them score at or above it
   (`--accept`).
3. A proposal at or above tau keeps its best class. Below tau it is reported as unknown.
4. The confidence is a logistic of the distance to tau, scaled by the spread of the calibration scores.
5. Class-wise NMS at IoU 0.5 runs per image (`--nms`, 1 disables it).

`--objectness sam_iou|geom|feat|geom+feat` adds a class-agnostic filter before step 1 (`baselines/objectness.py`). It is fit on task-1 training proposals, and its threshold keeps `--obj-keep` of the seen-class object
proposals on calibration images. `baselines/objectness_study.py` measures how well each signal separates objects from
background on calibration images. `--obj-alpha 0,0.25,...` also mixes objectness into each detection's confidence
(confidence^(1-alpha) times objectness^alpha) and evaluates every alpha on calibration images too (`cal_known_map50`), so alpha
is chosen there. `--obj-keep 1` turns the cut off and leaves only the ranking.

There is no background class and no unknown head. A proposal on background therefore ends up either as a low-confidence
known detection or as an unknown. The team chose ranking by objectness (`--obj-keep 1` with `--obj-alpha`) to handle
background, so object-like proposals rank first, known and unknown alike.

## Two rules for the unknown threshold (`--threshold`)

- `share` (rule a, the default): tau keeps `--accept` (0.95) of the calibration ground-truth boxes of the seen classes.
- `heldout` (rule b): the acceptance share is learned instead. Each task's 20 classes are dealt into 4 folds with a fixed
  seed (`detect.heldout_folds`). Next to the main learner, 4 extra copies are trained task by task, and each copy never sees
  the classes of one fold. After each task, every copy scores the calibration ground-truth boxes of the seen classes, and
  `detect.heldout_share` picks the threshold with the best balanced accuracy: the mean of the share of known boxes kept and
  the share of hidden-class boxes flagged. That threshold is turned into the share of known boxes it keeps, and the 4 shares
  are averaged (`detect.choose_accept_heldout`). The main learner then uses that share as in rule a. Only seen-class labels
  and calibration images are read. `heldout_shares` and `accept` in `metrics.csv` record what each run chose.

The keyframe memory (`--methods keyframe`, `docs/memory.md`) goes through the same steps.

## Comparing threshold rules (`--rules`)

`--rules all` (or a comma-separated list) learns each method once and then evaluates every rule from the same scores,
with one row per rule in `metrics.csv` (column `threshold_rule`). It overrides `--threshold` and `--accept`. The rules are
in `baselines/rules.py`. Each is a novelty score plus a cutoff, written `<novelty>:<cut>`.

Every rule labels a proposal with the method's best class, as before. It calls the proposal unknown when the novelty score
falls below the cutoff.

| novelty | what it is |
|---|---|
| raw | the best class score (rules a and b so far) |
| norm | the best class score, centred and scaled per class by the median and spread of that class's own calibration boxes |
| perclass | the best class score against a per-class cutoff that keeps 95% of that class's calibration boxes |
| margin | best class score minus the second best |
| energy | log-sum-exp of the seen classes' scores |
| gate | memory only: the gate z-score of the closest keyframe of the best class, or how unusual the row's dropped part is, whichever is lower |
| null | memory only: bits the best class saves over a class-agnostic "any object" memory |

| cut | how it is set |
|---|---|
| s95 | keep 95% of calibration known boxes (rule a) |
| hmean | the held-out share of rule b, averaged over the 4 folds |
| hmedian | the same, with the median over the folds |
| zero | 0 (perclass only, whose cutoffs are already per class) |

The fold copies are built for every rule. Besides setting the held-out cuts, they give a calibration-only check for every
rule: `cal_fold_ba` is the balanced accuracy of known boxes kept and hidden-class boxes flagged on the folds
(`cal_fold_kept` and `cal_fold_flagged` are its two halves). For the held-out cuts it is optimistic, since their share was
chosen on the same folds. `rule_bytes` counts what a rule stores on top of the method: 2 numbers per seen class for norm and
perclass, 2 per keyframe plus 2 for gate, and the "any object" memory's keyframes for null.
`experiments/summarize_rules.py` turns such runs into tables.

## Outputs

`results/<run_id>/` holds `config.json` (arguments, seed and run metadata), `metrics.csv` (one row per method and task),
`per_class.csv`, `eval_images.txt`, `run.log` and the evaluator's own log in `eval.log`. Columns in `metrics.csv` include
`known_map50`, `prev_map50`, `curr_map50`, `u_recall`, `a_ose`, `wi`, `bytes`, `learn_sec`, `tau`,
`cal_gt_acc_seen` (closed-set accuracy on calibration ground-truth boxes of the seen classes), `gt_acc_seen` (the same on
test ground-truth boxes) and `gt_acc_task1` (the same for task-1
classes, a direct forgetting measure). `eval_images` against `list_images` shows whether the run used the whole test list.
