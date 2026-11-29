# CLAUDE.md — Open-World Keyframe Detection

CS 7170 Advanced Perception (Northeastern, Fall 2026) final project.
Team: Atharva Keskar, Romit Basak, Darshan Kedari.

Full title: *Open-World Keyframe Detection: Continual Object Detection with a Compressed Keyframe Memory.*
The submitted proposal is the source of truth for scope. If something here conflicts with it, the proposal wins;
flag the conflict instead of guessing.

## What we are testing

Hypothesis: a memory of keyframes over frozen self-supervised features can do open-world object detection
(OWOD) without gradient training. That means it must:
1. label the known classes,
2. flag everything else as **unknown**,
3. learn new classes over time without forgetting old ones.

We are **not** aiming for state-of-the-art known-class mAP. The memory labels SAM's boxes but never refines
them, so box quality caps mAP. The claim under test is: **low forgetting and competitive unknown recall, while
storing a fraction of what keeping past examples would take.**

## Existing code (read this first)

Atharva's earlier **Keyframe Learner** (a continual learner for image classification, written in Rust) is
provided in this repo. Before writing any new code:

1. Survey it and write `docs/code_survey.md`: module layout, entry points, data formats, and what each part does.
2. Map it onto the design below. The design has changed since that project: keyframes are now
   **subspaces (anchor + principal directions)**, and examples are stored as **PCA-compressed deltas**. The old code
   may use a different keyframe representation. List what can be reused as-is, what needs adapting, and what is
   new.
3. Stop and report back before refactoring or replacing existing modules.

Do not rewrite working Rust code in another language. The memory stays in Rust (multithreaded, CPU). The
perception pipeline, baselines and evaluation are Python.

## Pipeline

```
image → SAM ViT-B automatic masks → boxes → crop → DINOv2 ViT-B/14 (frozen, sRGB, fp16) → 768-d feature
      → keyframe memory (Rust) → per-box: known label or "unknown"
```

- **Proposals:** SAM ViT-B (`facebook/sam-vit-base`), automatic mask generation, masks stored in RLE; boxes
  derived from masks.
- **Features:** DINOv2 ViT-B/14 (`facebook/dinov2-base`), frozen, 768-d, stored as f16.
- **DINOv2 only ever receives standard sRGB crops.** Never feed it log-RGB or linearized input.
- Proposals and features are computed **once** and cached. Every method — ours and every baseline — reads the
  same cache. This is what makes the comparisons fair; never let a method use different proposals or features.

## The keyframe memory (the core contribution)

- **Keyframe** = a small subspace: an anchor plus a few principal directions (mixture-of-PPCA style).
- **P-frame:** an example that matches a keyframe is stored as a short delta from it, `r` numbers per example,
  in a PCA "object space" of dimension K (32 to 256).
- **I-frame:** an example that matches nothing becomes a new keyframe — only if a **description-length test**
  says the new keyframe pays for itself. Keyframe count should grow with data variety, not volume.
- **Sleep:** periodically merges, splits and freezes keyframes.
- **Frozen keyframes are immutable.** A keyframe that has been through sleep takes no new members, and a later
  sleep never refits, merges or splits it. New data, even more of an old class, only adds new keyframes.
- **Inference uses only keyframes.** Deltas can be dropped after sleep. Report storage both with and without them.
- **Scoring:** the label is the class whose keyframes encode a region in the fewest bits. A region that no
  keyframe encodes cheaply (above the unknown threshold) is reported as unknown. There is no separately trained
  unknown head.

### Invariants that must have tests
- Frozen keyframes are byte-identical before and after any later learning or sleep.
- Dropping deltas after sleep does not change any inference output.
- A keyframe is only created when the description-length test says total cost decreases.
- Bit scores are finite and deterministic for the same input and memory state.
- Learning task t never reads labels of classes from tasks after t.

## Data

| Data | Use |
| --- | --- |
| MS COCO 2017 train/val | main training and evaluation |
| PASCAL VOC 2007 + 2012 | M-OWODB splits (VOC classes in Task 1) |
| M-OWODB / S-OWODB split files | from the ORE and OW-DETR GitHub repos; use them exactly as published |
| ImageNet-100 | stretch only: pretraining our own encoder |
| Multi-Illumination Dataset | stretch only: real lighting changes |

Rules:
- A **calibration subset** of training images is held out for all tuning (thresholds, K, description-length
  settings). **Test images are never used to tune anything.**
- In each OWOD task, boxes of future-task classes are unlabeled during training, per the benchmark splits.
- Known limitation to state in the report: DINOv2's pretraining data probably includes classes that are unknowns
  in later tasks.
- Data, masks and features are never committed to git.

## Evaluation

Main benchmark: **M-OWODB, all tasks.** Use the standard evaluation protocol from the ORE codebase so numbers are
comparable with published results. Do not write a custom mAP implementation unless the official one cannot be used;
if so, validate it against the official one first.

Metrics:
- known-class mAP
- U-Recall
- A-OSE
- Wilderness Impact (WI)
- previously-known mAP after each task (forgetting)

Baselines, all on identical cached proposals and features:
- 1-nearest-neighbour (stores every example)
- nearest class mean
- streaming LDA
- linear head: joint training, fine-tuned task by task, and with replay at the same memory budget

Also required:
- **Accuracy vs. stored bytes** for every method, with one shared byte-counting function used for all methods.
- **Cost of adding one class** (time and bytes).
- **Ablations:** one keyframe per class vs. description-length growth; K ∈ {32, 64, 256}; the unknown threshold.
- **Published numbers** for ORE, OW-DETR, PROB and CAT on M-OWODB, copied from their papers with citations. These
  use different backbones and proposals, so the report must say the gaps do not isolate the memory.

## Stretch goals (only after the main study runs end to end)

1. **S-OWODB** benchmark.
2. **Our own encoder:** a self-supervised ResNet or small ViT pretrained on ImageNet-100, in sRGB and log-RGB
   versions, compared against DINOv2. The choice is made on the calibration subset only. Log RGB goes only into
   our own encoder, never into DINOv2. Resizing must happen in linear RGB, not log space.
3. **Hierarchical keyframes:** part keyframes, with object keyframes built from them, to distinguish known parts
   in a new combination from nothing familiar.
4. **Context ablation:** crop-then-encode vs. pooling from the whole image's DINOv2 feature map inside each box.
   Compare known mAP, U-Recall and A-OSE.
5. **Lighting study:**
   - A global color shift is a sanity check only, since global white balance undoes it by construction.
   - Real tests are local: synthetic two-light scenes (a smooth warm-to-cool illuminant applied in **linear** RGB,
     then re-encoded to sRGB), synthetic shadows following the BIDR model (the shadowed part keeps only ambient
     light), and real scenes from the Multi-Illumination Dataset, with proposals computed once and reused across
     lightings.
   - Metrics: label flip rate across lightings, and the rate at which a known object becomes "unknown."
   - With frozen DINOv2 only white balance applies. Log RGB is tested only with our own encoder.

Do not start a stretch goal without the team's go-ahead.

## Compute (Explorer cluster)

- V100 nodes on Northeastern's Explorer cluster (SLURM), about two per person; pilot work on laptops.
- Expected cost: SAM about 50–80 V100-hours for COCO train; DINOv2 features about 15–30 V100-hours. Split both into
  parallel, **resumable** jobs that skip images already done, so a killed job never restarts from zero.
- The keyframe learner runs on CPU and learns a task in minutes to tens of minutes.
- About 50 GB of storage. Keep caches out of home directories with small quotas; confirm the right scratch path.
- Compute nodes may lack internet: download all weights and datasets on a login node first.

## Repository conventions

- Suggested layout (adapt to the existing repo after the survey):
  ```
  memory/        # Rust keyframe memory (existing code, adapted)
  pipeline/      # SAM proposals, DINOv2 features, caching
  baselines/     # 1-NN, NCM, SLDA, linear heads
  eval/          # OWOD metrics wrapper, byte accounting
  experiments/   # configs, one per run
  scripts/       # SLURM job scripts
  docs/
  results/       # gitignored; CSVs and figures
  ```
- One cache format shared by Rust and Python, documented in `docs/cache_format.md`.
- Every run writes its config, seed, git commit and metrics CSV to `results/<run_id>/`.
- Follow the course code conventions: author names, date and "CS 7170 Advanced Perception" at the top of every
  file, a brief comment on each function, and section comments in long functions. Check the final-project
  submission instructions and adjust if they differ.

## Working style for Claude

- Pilot first: a VOC subset running end to end, with the memory vs. 1-NN vs. linear-head check, before scaling to
  full M-OWODB.
- Prefer small, reviewable changes. Explain design decisions in the PR or commit message.
- Ask before changing the memory's design, the evaluation protocol, or anything listed as a rule above.
- Open questions to raise with the team rather than decide alone: how background proposals are handled, the
  exact description-length formula, and the unknown-threshold selection procedure.
- **Never fabricate or estimate metric values.** Every number in a report, README or slide comes from a results CSV.
