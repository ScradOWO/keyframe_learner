# Code survey: Keyframe Learner (`keyframe_learner/`)

Survey of Atharva's earlier project, written before any refactoring. Nothing in `keyframe_learner/` has been changed.
Section 6 maps the code onto the design in `CLAUDE.md`. Work on the Rust memory is on hold until the team approves it.

## 1. What the repo is

`keyframe_learner/` is a research repo with several unrelated experiments. Only a small part matters for this project.

| Area | Files | Relevant? |
|---|---|---|
| Manifold keyframe memory (anchor plus PCA directions) | `src/manifold.rs` (955 lines) | Yes, core |
| COCO detection with that memory | `scripts/sam_props.py`, `coco_feats.py`, `coco_detect.py`, `open_world.py`, `cil_baselines.py`, `proposal_recall.py`; `COCO.md` | Yes |
| Earlier keyframe model, baselines, encoders, data loaders | `src/model.rs`, `baseline.rs`, `encoder.rs`, `data.rs`, `emnist.rs`, `concept.rs`, `audio.rs`, `main.rs` | Partly: `model.rs` supplies `Rng` and `Config`, which `manifold.rs` imports |
| Curiosity agent in grid and pixel worlds | `agent/` | No |
| ARC-AGI solver | `arc/` | No |
| Fonts, EMNIST helpers | `scripts/fetch_fonts.py`, `extract_emnist.sh` | No |

`Cargo.toml` makes one crate named `keyframe` (edition 2024) with `ab_glyph` and `candle-core`/`candle-nn` with the `cuda` feature.
`.cargo/config.toml` hard-codes `CUDA_ROOT=/opt/cuda` and `CUDA_COMPUTE_CAP=120` for a laptop RTX 5070 Ti.
`manifold.rs` does not use candle, but the crate as a whole will not build without a CUDA toolchain. This is the main build obstacle on the cluster.

## 2. Entry points

All Rust entry points go through `src/main.rs`; the one that matters is `cargo run --release -- manifold coco [tune|inc|part]`.
It calls `manifold::main` and then `coco_main` (`src/manifold.rs:713`).

| Command | What it does |
|---|---|
| `manifold coco` | Learns the 80 COCO classes plus background in 4 tasks, reports closed-set accuracy, forgetting and unknown AUROC, and writes `memory.bin` and `memory_t1.bin` |
| `manifold coco tune` | Grid over `q` (bits per stored float) and `shrink` on the calibration split |
| `manifold coco inc` | Writes `memory_inc1..4.bin`, one per task, for the class-incremental table |
| `scripts/sam_props.py masks\|feats test\|cal` | SAM masks (resumable, JSONL), then DINOv2 features of each mask's box |
| `scripts/coco_feats.py` | DINOv2 features for ground-truth boxes, random background, and selective-search proposals |
| `scripts/coco_detect.py eval\|sam\|infer\|show` | Detection with the exported memory, COCO-style AP, drawing |
| `scripts/open_world.py` | Unknown rule, tuned on calibration folds that hide 5 of 20 known classes at a time |
| `scripts/cil_baselines.py` | SLDA, NCM, linear head and replay on the same features |

## 3. Data formats

Feature files (`datasets/coco/feats/`): `NAME.f32` is N x D little-endian float32 rows, `NAME.tsv` has one line per row:
`image_id x y w h label [sam_iou mask_index]`. Names: `{train,test}_gt`, `{train,test}_bg`, `train_pos`, `train_hneg`,
`train_part`, `test_prop`, and `{cal,test}_sam` for SAM boxes. `meta.json` holds the category list and model name.
Features are stored as f32 here, where `CLAUDE.md` asks for f16.

SAM output (`datasets/coco/sam/{cal,test}.jsonl`): one JSON line per image with `id`, `boxes` (x y w h), `score`
(SAM predicted IoU), `area`, `rle` (pycocotools compressed RLE counts). Appending and skipping finished ids makes it resumable.

Memory file (`memory.bin`, written by `Mem::export`, read by `coco_detect.load_memory`): magic `KFM1`, K, D, then per
keyframe: label, r, `s2`, `logdet`, prior bits, `mu[D]`, `lam[r]`, `u[r][D]`, all little-endian. Compressed P-frame coefficients
are not exported, because inference does not use them.

Feature recipe (`coco_feats.py`): square crop around the box with 10% context, bicubic resize to 224, ImageNet mean and
std on sRGB, `facebook/dinov2-base` in fp16, `pooler_output` (CLS after layernorm), 768-d. This matches `CLAUDE.md`.
Rust then rescales every row to RMS 1 on load (`coco_read`).

Splits: val2017 only, by image id. Test is `id % 5 == 0`, calibration is `id % 10 == 1`, the rest is train.
This is the old project's own split, not M-OWODB.

## 4. How the memory works today (`src/manifold.rs`)

- `Kf`: label, anchor `mu`, up to `r` = 16 orthonormal directions `u`, variances `lam`, residual variance `s2`, cached `logdet`,
  raw members, compressed coefficients (`coef`, r numbers each), a spawn `gate`, and a refit counter.
- `Kf::bits`: probabilistic-PCA code length of x in bits. `bits_fast` and `bits_idx` compute the same value from cached dot
  products (dense and fly-code inputs). Unit tests check both against `bits`.
- `Mem::learn(x, label)`: x joins the cheapest unfrozen keyframe of its label if `bits <= gate`, where the gate is the mean plus
  `z` standard deviations of the members' costs. Otherwise x becomes a new keyframe (I-frame). A keyframe refits when its member count doubles.
  Keyframes younger than `YOUNG` = 20 members are isotropic and accept every match.
- `Mem::sleep`: per label and in parallel (one thread per label), fold small keyframes into big ones, split patches by 2-means,
  and merge same-label pairs while total bits drop. Then compress every P-frame to its `r` coefficients and drop the raw members.
  Keyframes that are already compressed are set aside before this step and never touched.
  `total_bits` = data bits, plus assignment bits, plus `q` bits per stored float.
- `Mem::predict`, `best_where`: label of the cheapest keyframe, with an optional FlyHash shortlist for speed.
  `cost_h` charges `-log2(share of the label)` on top of the code length.
- `fit`: power iteration for the PCA directions, then Ledoit-Wolf-style shrinkage of the variances with pseudo-count `shrink` = 300.

## 5. Results already in the repo (`COCO.md`)

One seed, val2017 only, own 4 x 20 split. These numbers are the regression target for the memory work, and they must not
go into the final report as M-OWODB results.

- Task-1 accuracy after 4 tasks: memory 73.9 at 5.16 MB; 1-NN 67.9 at 153 MB; SLDA 63.3; replay at the same bytes 43.0; joint linear 79.6.
- SAM proposals with memory labels: AP50 19.8, mAP 12.2. With ground-truth boxes: AP50 52.9. Box quality is the cap.
- Unknowns: U-recall 25.7 (K = 10 per image), A-OSE 229.

## 6. Mapping onto the `CLAUDE.md` design

### Reuse as is
- `Kf::bits`, `bits_fast` and the description-length bookkeeping in `total_bits`.
- `fit`, `split_patch`, `sleep_label`, the parallel-per-label sleep, and the "frozen keyframes are set aside first" logic in `Mem::sleep`.
- `Mem::export` and `coco_detect.load_memory` as the first Rust-to-Python bridge.
- The SAM mask generation settings (32 x 32 grid, predicted IoU >= 0.7, stability >= 0.8) and the resumable JSONL pattern.
- The crop and DINOv2 recipe in `coco_feats.crop_u8` and `embed`.
- Baseline logic in `cil_baselines.py` (SLDA with shrinkage, replay at a byte budget).

### Adapt
- Build. Make candle optional so the memory builds on CPU nodes. Remove the laptop CUDA settings from the cluster build.
- Splits and tasks. Replace the id-modulo split and 4 x 20 tasks with the published M-OWODB split files. Only ground-truth boxes of
  current-task classes may be labelled; later-task classes stay unlabelled during training.
- Background. The old memory learns background as an 81st class and keeps background keyframes. `CLAUDE.md` says unknown comes from
  one bit score with no separate head. How to treat background is an open question for the team.
- Unknown rule. The old rule combines a novelty percentile with mask-size and containment rules. `CLAUDE.md` describes a bits threshold only.
- Byte counting. `Mem::floats` and `cil_baselines.MB` count differently. Replace both with one shared function.
- Tests. `manifold.rs` has two tests (fast-vs-dense bits). The five invariants in `CLAUDE.md` have none yet.
  The old "all 143 task-1 keyframes are unchanged" check in `COCO.md` is a one-off script.
- Storage format. Features are f32 on disk and rows are rescaled in Rust. Move to f16 and document the rescale.
- Evaluation. `coco_detect.py` and `open_world.py` have their own AP code. Replace with the official ORE evaluator or validate against it.

### New
- A global PCA "object space" of dimension K in {32, 64, 256}, with P-frames stored as `r` numbers in it. Today each keyframe has its own `r` = 16 directions.
- A description-length test that decides whether a new keyframe is created. Today `learn()` uses the mean + 3 sd gate, and description length enters only in sleep.
- Reporting of storage with and without deltas.
- M-OWODB data loading, ORE metrics (U-Recall, A-OSE, WI, previous-class mAP), shared cache format, byte accounting, baselines on the shared cache (1-NN, joint and fine-tuned linear heads), and cost-of-one-class measurement.
- Resumable sharded jobs for SAM and DINOv2 over all of COCO train, and SLURM scripts.

## 7. Risks found during the survey

1. `Cargo.toml` needs CUDA to compile, so the memory cannot be built on the cluster as is.
2. Old results are on 5k images. Selective-search code in `coco_feats.py` (`cv2.ximgproc`) is not needed for SAM and will not be carried over.
3. `coco_feats.py` loads whole crop batches in RAM and writes one file per kind. At COCO-train scale this needs per-shard output.
4. SAM runs at about 2.5 s per image on a laptop GPU (`COCO.md`). The cluster time per image is not measured yet.
5. The old unknown-rule tuning picked the edge of its grid (p = 80), per `COCO.md`.

## 8. Stop point

The Rust memory is not touched until the team has read this and agreed. Open questions for the team:
1. How background proposals are handled.
2. The exact description-length formula for creating a keyframe.
3. How the unknown threshold is chosen.
