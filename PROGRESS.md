# Progress report: Open-World Keyframe Detection

## December 13, 2026 · Full test coverage with pilot training

The [four-task evaluation](docs/full_test.md) covered all 9,119 unique ORE test images, preserving all 10,246 published entries. Both keyframe configurations and all six baselines finished. The local audit matched all three tables downloaded from Modal. Training still omits VOC 2012 and samples COCO. A full training run requires additional features and a separate evaluation.

### Earlier local pilot

The [local study](docs/local_study.md) ran the memory, all six baselines, paired replay budgets, growth, dimension, threshold and ranking comparisons across all four tasks. The [eight-page report](output/pdf/keyframe.pdf) covers the findings. The presentation and the image demo are described in the study guide.

The pilot covered 2,248 of 9,119 unique ORE test images. The Explorer status and completion estimates below are historical.

## Archive from November 30

CS 7170 Advanced Perception. Atharva Keskar, Romit Basak, Darshan Kedari. Status as of 2026-11-30.

This file tracks where the project stands against the scope in `proposal.docx` and `CLAUDE.md`, and what is left. Every
metric below is copied from a document in this repo that names its source (a results CSV on Explorer, or a local run
described in `COCO.md` / `docs/memory-study.md`). Nothing was re-run to write this. The completion percentages are
judgement, not measurements.

## Deadlines

| Date | What | Status |
|---|---|---|
| Nov 19 | Pilot: VOC subset, memory vs 1-NN vs linear head | done (local VOC 2007 pilot, and M-OWODB task-1 baselines on Explorer) |
| before Nov 24 | Pilot check-in and 1-1 meeting with the professor | confirm it happened; not recorded here |
| Dec 7-8 | Main study: M-OWODB, all 4 tasks | **not started for the memory**; baselines at task 1 only |
| Dec 16 | Presentation, 10-12 min, 6-8 slides | not started |
| Dec 16-17 | 8-page CVPR/IEEE report: at least 3 peer-reviewed papers (no arXiv-only), comparison with prior work, LLM-usage statement | `docs/pilot_report.tex` is a start |

## Overall: roughly 45% done

| Part | Weight | Done | Notes |
|---|---|---|---|
| Proposal | 5 | 100% | `proposal.docx`, submitted |
| Proposal and feature cache (SAM + DINOv2) | 15 | ~75% | test, calibration and task-1 train done; COCO train for tasks 2-4 at 22% (Nov 29 pilot report) |
| ORE evaluator wrapper | 5 | 100% | `eval/owod_eval.py`, checked against upstream on a hand-worked fixture |
| Baselines (NCM, SLDA, 1-NN, linear joint / fine-tune / replay) | 10 | ~70% | task 1 on a 2,000-image test subset; tasks 2-4 wait for extraction |
| Keyframe memory for the benchmark (`memory/`, `kfmem`) | 10 | ~90% | built, the CLAUDE.md invariants have tests; threshold rules and per-class offsets on an unmerged branch |
| Memory on M-OWODB, tasks 1-4 | 15 | ~10% | smoke run only; no memory numbers on the benchmark yet |
| Forgetting (previously-known mAP per task), all methods | 10 | 0% | needs tasks 2-4 |
| Ablations: one keyframe per class vs DL growth, K in {32, 64, 256}, unknown threshold | 8 | ~15% | flags exist (`--kf-growth`, `--kf-K`, `--rules`); runs not done |
| Accuracy vs stored bytes, cost of adding one class | 4 | ~40% | `eval/bytes.py` on main; `plot_bytes.py`, `add_class_cost.py` on the unmerged branch |
| Report | 10 | ~10% | |
| Slides | 5 | 0% | |
| Demo on arbitrary images | 3 | ~70% | `scripts/coco_detect.py open IMG` runs SAM + DINOv2 + memory on CPU (`docs/memory-study.md`) |

## What has been measured

### M-OWODB task 1 on Explorer (Romit; `docs/progress_report.md`, `docs/pilot_report.tex`)

Baselines only, on the first 2,000 test images (COCO val2017), learning from 8,892 task-1 boxes (72 of 312 shards), one
seed. Settings chosen on the 3,978 calibration images only.

| Method | Known mAP50, plain | Known mAP50, objectness ranking (geom+feat) | U-Recall (ranking) | Stored bytes |
|---|---|---|---|---|
| NCM | 3.86 | 12.06 | 9.08 | 30,800 |
| Streaming LDA | 4.68 | 13.89 | 9.28 | 1,210,448 |
| 1-NN | 4.87 | 13.69 | 14.81 | 13,667,004 |
| Linear head (joint) | 5.68 | 13.57 | 12.29 | 13,697,764 |

- The classifiers are fine: 67.7-80.8% accuracy on ground-truth boxes. Detection is low because 91% of SAM proposals
  are background.
- Ranking by objectness (`confidence = c^(1-alpha) x o^alpha`, alpha picked on calibration) beats cutting proposals and
  costs no unknown recall. Geometry-only objectness gives 1.4-2.1 less mAP but is not biased against unknown classes.
- Ceilings on the same 2,000 images: background removed with test labels, NCM 24.10; oracle labels on SAM boxes 53.92 mAP50
  and 41.17 U-Recall. Only 63.4% of known test boxes are covered by a SAM proposal at IoU 0.5.

Published task-1 numbers (`eval/published/m_owodb_published.csv`): known mAP ORE 56.0, OW-DETR 59.2, PROB 59.5, CAT 60.0;
U-Recall 4.9, 7.5, 19.4, 23.7. These use trained detectors with box regression, so the report must say gaps do not isolate
the memory.

### Local pilots (Atharva; `COCO.md`, `docs/memory-study.md`)

- **COCO val2017, own 4-task split:** after 4 tasks, the memory keeps 73.9% on task-1 objects with 5.16 MB, against SLDA
  63.3, replay 43-45, fine-tuned linear 33.6, joint linear 79.6 (keeps all data). Task-1 keyframes are bit-identical after
  later tasks. SAM + memory detection AP50 19.8; U-recall 25.7% at 10 unknowns per image.
- **VOC 2007:** crops 20-way, memory 81.3% at 5.68 MB against linear 85.3, SLDA 81.4, 1-NN 79.3 (177 MB). SAM detection on
  1,000 test images: AP50 20.7 / mAP 10.4, and 28.7 / 15.4 with a logistic objectness ranker fitted on calibration folds.
- **Storage:** int8 packing of the COCO dictionary, 10.3 MB to 2.6 MB with no loss of accuracy. A reuse rule for
  frozen keyframes halves checkpoint size on repeated data (about 804 KB to 398-416 KB), changing old-class accuracy by -1.2 to +1.1
  points over 5 seeds.
- These use our own splits, not M-OWODB, so they are supporting evidence, not the main result.

## What is left, in order

1. **Get the COCO train extraction finished** (queue `q3_coco`, 95,481 images, 22% at the last report). This gates tasks
   2-4, forgetting and every multi-task table. Check with `scripts/teammates/status.sh`. At the measured 3.15 s per image
   on V100-SXM2, the remaining ~74,500 images are about 65 GPU-hours; split across the team's nodes, that is about a day.
   Also extract the missing `wr1` images (4,951) so WI is comparable with published values.
2. **Merge Romit's `threshold-rules-and-bias` branch** (threshold rules, gate z-scores, per-class offsets, bytes plot,
   add-one-class cost, published numbers in the tables). It merges onto the new root layout. Git places the new files
   automatically; the only text conflict is the sync line in `docs/runbook.md`. 58 Python and 12 Rust tests pass on the
   merged result.
3. **Team decisions still open** (`docs/progress_report.md` section 7, `docs/eval_protocol.md`): background handling
   (objectness ranking, `geom` vs `geom+feat`), unknown threshold rule, test list and duplicates, calibration overlap with
   training lists, use of ORE's exemplar lists, the WI list.
4. **Run the memory on M-OWODB task 1** with the same cache, detection rule and evaluator as the baselines (the `kf_full`
   command in `docs/memory.md`), on the full test list. Then tasks 2-4 for every method, with at least 3 seeds.
5. **Ablations:** `--kf-growth one` vs `dl`, K = 32 / 64 / 256, the threshold rules. All on calibration for choices,
   test for reporting.
6. **Bytes and add-one-class figures** for every method (scripts exist on the branch).
7. **Report, slides, demo.** Report: method, setup, the M-OWODB tables with forgetting, the bytes figure, ablations,
   limitations (box quality caps mAP; DINOv2 likely saw unknown classes in pretraining; SAM covers 63% of known boxes),
   comparison with ORE / OW-DETR / PROB / CAT, and the LLM-usage statement (Claude was used heavily for code and writing).
   Cite peer-reviewed versions: ORE CVPR 2021, OW-DETR CVPR 2022, PROB CVPR 2023, CAT CVPR 2023, SAM ICCV 2023, DINOv2 TMLR 2024,
   Tipping & Bishop 1999, SLDA CVPRW 2020, FeCAM / RanPAC NeurIPS 2023.
8. **Stretch, only with time left after the main study:** S-OWODB, lighting study, context ablation.

## Risks and housekeeping

- **Two implementations of the benchmark path.** Romit's (`pipeline/`, `memory/` `kfmem`, `baselines/`, Explorer cache) and
  Atharva's local one (`src/manifold.rs` `manifold owod`, `scripts/owod.py`, `owod_eval.py`, `owod_ncm.py`, `objectness.py`).
  Pick one for the main study. Romit's has the shared cache, ORE evaluator and invariant tests, so it is the natural
  choice. Port the local objectness ranker and the int8 / reuse findings into it if they help.
- **Uncommitted local work.** Atharva's machine has 11 modified and 18 new files from the local study, including
  `docs/memory-study.md`, which the README links to. Commit them, or the link breaks on GitHub and the work can be lost.
- **Time.** The main study is due Dec 7-8, 7-8 days from now, and needs the extraction finished first. If extraction
  slips, report task 1 and 2 in full and state the rest as a limitation, rather than running on partial data.
- **Cluster sync.** The study folders moved from `owod/` to the repo root on 2026-11-30. Sync only those folders, never
  `./` from the root (`docs/runbook.md`). The folder layout on Explorer (`$KF_ROOT/code/`) does not change.
