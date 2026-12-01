# COCO open-world detection with the keyframe memory

This is the CS 7170 project track: the keyframe memory used as the recognition part of an open-world object detector. It finds known classes, flags unknown objects, and learns new classes without forgetting old ones. The plan is in `proposal.docx`.

All numbers below come from saved runs on COCO **val2017** only (5k images; split by image id, see Data). They use one seed and our own task split, not M-OWODB yet. Negative results are kept.

## At a glance

| question | result | limit |
|---|---|---|
| Does it forget? | Task-1 accuracy 50.4 after T1, 48.6 after T4 (joint training 48.7). All 143 task-1 keyframes are unchanged | the check is close to constant by construction (frozen keyframes); the CIL table below is the real test |
| Against class-incremental baselines | 73.9 on task-1 objects after T4 with 5.16 MB, vs SLDA 63.3, replay 43-45, fine-tuned linear 33.6; joint linear (all data kept) 79.6 | all methods use the same frozen DINOv2 features |
| Memory size | 215 keyframes, 5.0 MB f16 (+3.2 MB optional deltas) vs 153 MB for 1-NN | frozen DINOv2 + SAM are about 720 MB f32 and not counted |
| Detection (known classes) | AP50 19.8 / mAP 12.2 with SAM proposals (7.3 / 2.7 with selective search) | box quality and objectness, not labels, are the bottleneck |
| Unknown objects | U-recall 25.7% at 10 unknowns per image (0.6% with the old rule) | A-OSE still high (229); not the M-OWODB split |

## Pipeline

```mermaid
flowchart LR
    I["Image"] --> S["SAM ViT-B<br/>automatic masks<br/>32x32 points, ~91 per image"]
    S --> C["Crop each mask's box"]
    C --> D["DINOv2 ViT-B/14<br/>CLS feature, 768-d<br/>(frozen)"]
    D --> M["Keyframe memory<br/>bits under every keyframe"]
    M --> R{"Decision"}
    R -->|"cheapest object keyframe<br/>saves bits over background"| K["Known label<br/>score = sigmoid(saved / T) x SAM IoU"]
    R -->|"too costly for every known class,<br/>whole mask, not too big"| U["Unknown"]
    R -->|"background wins"| X["Dropped"]
    K --> P["Part rule + per-class NMS 0.5<br/>top 100"]
    P --> O["Detections"]
    U --> O
```

SAM and DINOv2 are frozen neural models. Only the memory learns, without gradients.

## What a keyframe is

A keyframe is a probabilistic PCA patch of one class: an anchor plus up to r = 16 directions. An input's cost is its code length in bits under the patch.

```mermaid
classDiagram
    class Keyframe {
        +label
        +mu anchor 768 floats
        +U up to 16 directions of 768
        +lam variance per direction
        +s2 residual variance off the patch
        +logdet and prior share of its label
        +members P-frames of 16 coefficients
        +frozen after sleep
    }
    class Memory {
        +keyframes 215 = 134 object + 81 background
        +predict(x) label with the fewest bits
    }
    Memory "1" o-- "many" Keyframe
```

Cost of x under keyframe j:

$$
\text{bits}(x \mid j) = \frac{1}{2\ln 2}\Big(\sum_i \frac{c_i^2}{\lambda_i} + \frac{\lVert r \rVert^2}{s^2} + \log\det\Big) - \log_2 \text{share}(j)
$$

where c are the coordinates of x - mu along the directions and r is the residual off the patch.

## How it learns

```mermaid
flowchart TD
    X["New labelled crop x"] --> Q{"Cheapest unfrozen keyframe<br/>of its label: cost within<br/>gate (mean + 3 sd)?"}
    Q -->|yes| P["P-frame: join it<br/>refit the patch when members double<br/>(young, under 20 members: accept every match)"]
    Q -->|no| N["I-frame: new keyframe, anchor at x"]
    P --> E{"End of task?"}
    N --> E
    E -->|no| X
    E -->|yes| SL["Sleep, per label, while total bits drop"]
    SL --> F1["Fold tiny keyframes into big ones"]
    F1 --> F2["Split a patch in two (2-means)"]
    F2 --> F3["Merge same-label pairs"]
    F3 --> F4["Compress every P-frame to 16 coefficients<br/>drop raw members"]
    F4 --> FZ["Freeze: never joined, refit,<br/>split or merged again"]
```

Total bits = data bits + assignment bits + q = 4 bits per stored float. Patch variances shrink toward isotropic by k / (n + k), k = 300. Both q and k were picked on the calibration split.

Frozen keyframes are set aside before sleep starts (`Mem::sleep` in `src/manifold.rs`). New data, even more of an old class, can only add new keyframes. That is why old classes do not move.

## Data

- COCO val2017 images and annotations (5k images). Split by image id:
  - test: id % 5 == 0 (997 images)
  - calibration: id % 10 == 1 (504 images), never learned, used for every tuning choice
  - train: the rest (about 3.5k images)
- Training crops (99,877): ground-truth boxes (area at least 32²), random background boxes, proposal positives (IoU at least 0.7), hard negatives, and part-of-object proposals as background. Crowd regions are excluded from background, hard-negative and part crops.
- Weights: `facebook/dinov2-base` and `facebook/sam-vit-base` from Hugging Face.

## Where the errors come from

Selective-search proposals, test images. Each row swaps one part of the pipeline for ground truth.

| head | AP50 | mAP |
|---|---|---|
| full pipeline | 7.0 | 2.6 |
| ground-truth boxes, memory labels | 52.9 | 52.2 |
| proposals, oracle label and IoU (proposal ceiling) | 91.5 | 61.2 |
| proposals, memory labels, oracle objectness | 52.6 | 35.3 |
| only proposals with IoU at least 0.5, memory labels | 41.6 | |
| linear head on proposals | 6.9 | |
| linear head on ground-truth boxes | 54.9 | |

```mermaid
xychart-beta
    title "AP50 on test: what each oracle fixes (selective search)"
    x-axis ["pipeline", "linear head", "IoU>=0.5 only", "oracle objectness", "GT boxes", "proposal ceiling"]
    y-axis "AP50" 0 --> 100
    bar [7.0, 6.9, 41.6, 52.6, 52.9, 91.5]
```

Labels are fine once the box is right (52.9 on ground-truth boxes; a linear head gets 54.9). The gap is objectness: deciding which proposals are whole objects. A linear head on the same proposals is no better (6.9), so it is not a memory problem.

## Better proposals: SAM vs selective search

On 100 train images:

| proposer | recall@0.5 | @0.7 | @0.9 | boxes per image | s per image |
|---|---|---|---|---|---|
| SAM ViT-B | 91.0 | 75.9 | 34.3 | 168 | 2.47 |
| selective search | 90.1 | 67.1 | 23.9 | 908 | 0.77 |

```mermaid
xychart-beta
    title "Proposal recall vs IoU threshold (SAM bar, selective search line)"
    x-axis ["IoU 0.5", "IoU 0.7", "IoU 0.9"]
    y-axis "recall %" 0 --> 100
    bar [91.0, 75.9, 34.3]
    line [90.1, 67.1, 23.9]
```

Same recall at 0.5 with about 5x fewer boxes, and much tighter boxes. With the same memory:

| proposals | AP50 | mAP | image-level class recall / precision |
|---|---|---|---|
| selective search | 7.3 | 2.7 | 80.9 / 58.1 |
| SAM | 19.8 | 12.2 | 72.3 / 72.2 |
| SAM, oracle label (ceiling) | | | 88.9 / 67.3 |
| SAM, oracle objectness | 48.5 | 36.2 | |

SAM settings were picked on calibration images (best: T = 30, a = 1, θ = 0.8, ρ = 1, AP50 23.8 / mAP 13.9 there).

## Crop classification and memory size

Test ground-truth boxes plus background boxes:

| | 80-way objects | 81-way (background competing) | background | keyframes | MB |
|---|---|---|---|---|---|
| keyframe memory (q = 4, k = 300) | 65.5 | 45.0 | 71.4 | 215 | 8.2 |

```mermaid
xychart-beta
    title "Stored size in MB (f16)"
    x-axis ["linear head", "SLDA", "memory, task 1", "memory, 4 tasks", "memory + deltas", "1-NN (all crops)"]
    y-axis "MB" 0 --> 160
    bar [0.12, 0.72, 3.51, 5.16, 8.2, 153]
```

- `memory.bin`: 215 keyframes, 10.05 MB f32, 5.02 MB f16, plus about 3.2 MB of P-frame coefficients. Median 1 keyframe per class; person has 23.
- The deltas are only used while a keyframe is still being fit. Inference needs the keyframes alone.
- Not counted anywhere: DINOv2-base (about 346 MB f32) and SAM ViT-B (about 375 MB f32), both frozen.

## Class-incremental test

Four tasks of 20 classes each, learned in order, with background in task 1. Same features, same train crops and same test boxes for every method (`scripts/cil_baselines.py`).

```mermaid
flowchart LR
    T1["T1<br/>classes 0-19<br/>+ background"] --> T2["T2<br/>classes 20-39"] --> T3["T3<br/>classes 40-59"] --> T4["T4<br/>classes 60-79"]
    T1 -.->|"after each task:<br/>test task-1 objects<br/>against every seen class"| E["Score"]
    T4 -.-> E
```

| method | MB f16 | task-1 objects after T4 | all seen after T4 | mean, background competing |
|---|---|---|---|---|
| keyframe memory | 5.16 | 73.9 | 65.8 | 58.1 |
| SLDA (shared covariance) | 0.72 | 63.3 | 63.9 | 47.5 |
| nearest class mean | | 43.4 | 52.4 | 32.3 |
| linear + replay, same MB | 5.16 | 43.0 | 50.3 | 29.4 |
| linear + replay, 8.2 MB | 8.2 | 44.5 | 52.1 | 29.5 |
| linear, task by task, no replay | 0.12 | 33.6 | 42.3 | 45.5 |
| 1-NN (keeps every crop) | 153 | 67.9 | 60.3 | 55.6 |
| linear, joint (keeps all data) | | 79.6 | 68.8 | 59.3 |

```mermaid
xychart-beta
    title "Task-1 objects after all 4 tasks (higher = less forgetting)"
    x-axis ["linear, no replay", "replay, same MB", "NCM", "replay, 8.2 MB", "SLDA", "1-NN", "memory", "joint (upper bound)"]
    y-axis "accuracy %" 0 --> 100
    bar [33.6, 43.0, 43.4, 44.5, 63.3, 67.9, 73.9, 79.6]
```

The memory is the best method that does not keep old data. It beats store-everything 1-NN at 1/30 of the size and is 5.7 points under joint training.

Forgetting check inside the memory's own pipeline (task-1 objects scored by `predict` after each task):

```mermaid
xychart-beta
    title "Task-1 accuracy after each task (joint training: 48.7)"
    x-axis ["after T1", "after T2", "after T3", "after T4"]
    y-axis "accuracy %" 40 --> 55
    line [50.4, 49.6, 49.0, 48.6]
```

The small drop comes from new classes competing, not from old keyframes changing: all 143 task-1 keyframes (anchors, variances and residuals) are identical before and after.

## Unknown objects

Task-1 memory (20 known classes plus background), SAM proposals on test. Unknown objects are the other 60 classes.

What separates them (median bits):

| SAM box | object bits | background bits |
|---|---|---|
| known-class object | 214 | 230 |
| unknown-class object | 417 | 212 |
| no object | 442 | 255 |

- Object bits separate known from unknown well (AUROC 0.781).
- Background bits do not separate unknown objects from non-objects (AUROC 0.424, worse than chance). The old rule needed both and found almost nothing.
- For unknown object vs no object, SAM IoU gets 0.653 and mask area 0.767.

New rule:

```mermaid
flowchart TD
    B["SAM mask, not labelled known"] --> N{"novel: cheapest known-object<br/>keyframe costs more than t_nov<br/>(387 bits = p80 of known objects<br/>on calibration)"}
    N -->|no| D1["not unknown"]
    N -->|yes| W{"whole: not 80% or more<br/>inside a bigger mask"}
    W -->|no| D2["part of something: drop"]
    W -->|yes| A{"covers at most a_max = 1.0<br/>of the image"}
    A -->|no| D3["drop"]
    A -->|yes| K["unknown, ranked by area<br/>keep the top K per image"]
```

Picked on calibration images with 4 dev folds. Each fold hides 5 of the 20 known classes by dropping their keyframes, so the unknown classes of the test are never seen during tuning.

| rule (test) | known AP50 / mAP | U-recall | A-OSE | unknowns per image |
|---|---|---|---|---|
| old: novel and unlike background | 21.2 / 12.2 | 0.6 | 235 | 0.8 |
| new, K = 10 | 20.6 / 11.9 | 25.7 | 229 | 6.7 |
| new, K = 100 | 20.6 / 11.9 | 36.2 | 229 | 13.0 |

```mermaid
xychart-beta
    title "Unknown recall on test (%)"
    x-axis ["old rule", "new, K = 10", "new, K = 100"]
    y-axis "U-recall %" 0 --> 40
    bar [0.6, 25.7, 36.2]
```

Open issues:
- p = 80 is the edge of the grid (80, 90, 95). Dev U-recall was 41.2 at the pick.
- There was no known-AP constraint in tuning. Known AP50 drops 0.6.
- A-OSE stays high: unknown objects covered by a confident known box. Suppressing those is the next fix.

## Example images

SAM + memory detections on six test images, drawn by `coco_detect.py show` from the saved masks (80-class memory, `memory.bin`). White boxes are known-class detections, orange boxes are unknowns. Tinted regions are the SAM masks behind the drawn boxes.

The class lists are right more often than the boxes are: most images have the right objects named, but with extra boxes on parts and background. This is the objectness gap from the table above.

| | |
|---|---|
| ![285](docs/coco/000000000285.sam.jpg) | **285.** Found: bear. Truth: bear. One box, correct. |
| ![785](docs/coco/000000000785.sam.jpg) | **785.** Found: person, skis. Truth: person, skis. Wrong: the slope, the poles and the person's arm get extra "person" boxes. |
| ![1000](docs/coco/000000001000.sam.jpg) | **1000.** Found: person, tennis racket, backpack. Truth: person, tennis racket, handbag. The trophy (not a COCO class) is flagged unknown. Wrong: the handbags are missed, the green board is labelled person, and some kids get several boxes. |
| ![3845](docs/coco/000000003845.sam.jpg) | **3845.** Found: cup, fork, broccoli, carrot, chair. Truth: cup, fork, broccoli, carrot, dining table. Wrong: pieces of chicken are called broccoli, a chair is boxed at the edge, and the table is missed. |
| ![22705](docs/coco/000000022705.sam.jpg) | **22705.** Found: person, refrigerator, microwave, handbag. Truth: person, refrigerator, bottle, wine glass. Wrong: under purple light most of the kitchen is called refrigerator; the bottle and wine glass are missed. |
| ![54605](docs/coco/000000054605.sam.jpg) | **54605.** Found: cup, fork, chair, person. Truth: cup, fork, chair, person, cake, dining table. Wrong: the cake, the table and the milkshake glass are missed, and a shirt is labelled cup. |

Photos: COCO val2017, from Flickr. 285, 785, 1000, 22705 and 54605 are under [CC BY 2.0](http://creativecommons.org/licenses/by/2.0/); 3845 is under [CC BY-NC 2.0](http://creativecommons.org/licenses/by-nc/2.0/). Boxes and masks are drawn over the originals. Sources: [285](http://farm8.staticflickr.com/7434/9138147604_c6225224b8_z.jpg), [785](http://farm8.staticflickr.com/7015/6795644157_f019453ae7_z.jpg), [1000](http://farm5.staticflickr.com/4115/4906536419_6113bd7de4_z.jpg), [3845](http://farm1.staticflickr.com/221/492343191_d3a6407668_z.jpg), [22705](http://farm3.staticflickr.com/2338/1940631815_acd4f4458e_z.jpg), [54605](http://farm9.staticflickr.com/8396/8645114496_3c5bd1615f_z.jpg).

## Reproduce

```
# 1. features (DINOv2 crops of COCO val2017; writes datasets/coco/feats/)
.venv/bin/python scripts/coco_feats.py

# 2. memory: closed set, forgetting, unknown AUROC; exports memory.bin and memory_t1.bin
cargo run --release -- manifold coco
cargo run --release -- manifold coco tune     # q x shrink grid on calibration
cargo run --release -- manifold coco inc      # memory_inc1..4.bin for the CIL test

# 3. SAM proposals (slow, resumable), then their DINOv2 features
.venv/bin/python scripts/sam_props.py masks cal
.venv/bin/python scripts/sam_props.py masks test
.venv/bin/python scripts/sam_props.py feats cal
.venv/bin/python scripts/sam_props.py feats test

# 4. results
.venv/bin/python scripts/proposal_recall.py           # proposal recall on train images
.venv/bin/python scripts/coco_detect.py eval          # selective-search detection + oracle rows
.venv/bin/python scripts/coco_detect.py sam cal       # grid SAM score settings
.venv/bin/python scripts/coco_detect.py sam test rho=1  # COCO calibration pick, T=30, a=1, theta=0.8
.venv/bin/python scripts/cil_baselines.py             # class-incremental table
.venv/bin/python scripts/open_world.py                # unknown rule: dev tuning, then test
.venv/bin/python scripts/coco_detect.py show test docs/coco 285 785 1000 3845 22705 54605
```

SAM masks take about 2.5 s per image on a laptop GPU (about 40 minutes for cal + test).

## Limits and next steps

- Only COCO val2017, one seed, our own 4 x 20 task split. Next: M-OWODB and S-OWODB, several seeds.
- Known-class AP is capped by objectness and SAM's boxes. The memory never refines a box.
- Stronger baselines still to run: FeCAM, RanPAC, iCaRL-style replay.
- A-OSE: suppress known boxes that cover unknown objects; pick the novelty cutoff with a known-AP floor.
