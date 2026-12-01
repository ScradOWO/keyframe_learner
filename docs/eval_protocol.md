# Evaluation protocol and decisions to confirm

## What is evaluated

The metrics come from ORE's own evaluator (`eval/ore_ref/pascal_voc_evaluation.py`, vendored unchanged) through
`eval/owod_eval.py`. Known-class mAP is AP at IoU 0.5; U-Recall is recall of the `unknown` class at IoU 0.5; A-OSE counts
unknown objects detected as a known class; WI is read at recall 0.8, as in the ORE paper. Previously-known mAP after each task
comes from the same call.

After learning tasks 1..t, classes 20(t-1)..20t-1 are the newest known classes, every class beyond 20t is scored as `unknown` in the
ground truth, and a detection labelled 80 is an unknown detection.

## Splits

The split files in `eval/splits/ore_m_owodb/` are the ORE files at the commit in `SOURCE_COMMIT.txt`, unchanged.
Training images for task t are the images listed in `t<t>_train.txt`. Only boxes of the classes introduced in task t are labelled
during task t.

## Decisions for the team

These came up while setting the pipeline up and are not settled by `CLAUDE.md`.

1. Which test list per task. ORE's repo has `all_task_test.txt` (9,119 unique images, 10,246 lines), `t1_known_test.txt`,
   per-task COCO test lists, and `wr1.txt`. The ORE paper evaluates WI on VOC2007 + COCO "WR1" (its Table 4). The default here
   is `all_task_test` for U-Recall, A-OSE and mAP at every task and `wr1` for WI. Please confirm.
2. Duplicate lines in the published test list. `all_task_test.txt` has 1,127 duplicate lines (1,035 repeated ids). ORE's
   evaluator counts a repeated image twice in the positives, which lowers recall and AP a little. `evaluate_owod` reproduces that
   by default and has `dedupe=True` to count each image once. The report should say which one produced each table.
3. Calibration images overlap the training lists. `all_task_val.txt` (4,000 lines, 3,978 unique) shares about 1,000 to
   1,500 images with each task's train list. `CLAUDE.md` says tuning images are held out, so the plan is to cache them in their own
   queue (`q1_val`), use them only for tuning, and drop them from learning. That removes them from the published training lists,
   which departs slightly from "use the splits exactly as published". Please confirm.
4. COCO ground truth in VOC XML. The evaluator reads VOC-style XML. ORE's own COCO-to-VOC XML files are on Google Drive,
   not in the repo. `pipeline/build_index.py` writes them from COCO's JSON: box = floor(x)+1, floor(y)+1, ceil(x+w), ceil(y+h), crowd
   regions marked difficult (ignored). If ORE's conversion differs, numbers move slightly. The check is to compare against ORE's
   released annotations on a sample of images.
5. Exemplar lists. `t2_ft.txt` etc. hold ORE's small balanced fine-tuning sets (replay). They are indexed and cached, since
   the replay baseline needs a defined memory budget; whether our memory may use them is a team decision (it stores no images).
6. Background proposals. The baselines have no background class: every proposal gets a known label or `unknown`
   (`docs/baselines.md`). The old memory learned background as an extra class. The baselines and the memory must handle this
   the same way, so it needs one decision for both.
7. Unknown threshold and post-processing. The baseline default sets the threshold on calibration ground-truth boxes of the seen
   classes so that 95% of them stay known, then runs class-wise NMS at IoU 0.5. It reads no labels of later classes. Other
   choices (a different share, tuning on U-Recall with held-out classes as the old `open_world.py` did, no NMS) are flags.
   The memory should use the same procedure.
8. WI image list. `wr1.txt` has 9,903 images, and only 4,952 of them are in the test list we extracted. Until the rest are
   extracted (about 5 V100-hours), WI is computed on `all_task_test` like the other metrics, which is not the paper's
   protocol. Tables must say so.
