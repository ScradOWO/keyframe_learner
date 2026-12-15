# Cache format

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 14, 2026

The [reproduction steps](reproduce.md) generate this cache locally. The submission contains the code and results. Python writes and reads the same shared cache for all methods. The memory adapter converts the appropriate rows into little-endian TSK1 and QRY1 files for the Rust binary.

The [earlier pilot](results/pilots/) used a separate external cache. Its ground-truth rows cover the selected training and calibration images. Proposal rows and mask records exist only for images with aligned legacy SAM output. That cache supported the fixed ranking comparison. A calibration proposal sweep needs broader coverage.

## Layout

```
$KF_ROOT/cache/<queue>/config.json        extraction settings, pinned on first write
$KF_ROOT/cache/<queue>/<shard>.feat.f16   N x 768 float16 rows (little-endian)
$KF_ROOT/cache/<queue>/<shard>.rows.tsv   N lines, row i describes feature row i
$KF_ROOT/cache/<queue>/<shard>.rle.jsonl  one line per image: SAM masks as COCO RLE
$KF_ROOT/cache/<queue>/<shard>.done       JSON written last; a shard without it is unfinished and gets redone
```

`<queue>` is `q0_test`, `q1_val`, `q2_t1` or `q3_coco` (`$KF_ROOT/data/index/queues/`). Each image is in exactly one queue.
`<shard>` is a six-digit number: shard k holds the k-th block of `shard_size` ids (default 50) of the sorted queue file.
Readers list a queue's shards by their `.done` files.

## rows.tsv columns

| column | meaning |
|---|---|
| image_id | ORE image id (6 chars VOC2007, 11 chars VOC2012, 12 chars COCO) |
| kind | `P` SAM proposal, `G` ground-truth box |
| label | for `G`: ORE class index 0..79 (see `pipeline/common.py`); for `P`: -1 |
| difficult | for `G`: VOC difficult flag or COCO crowd flag (ignored by the evaluator); 0 for `P` |
| x1 y1 x2 y2 | box in 0-based continuous pixels |
| sam_iou | SAM predicted IoU for `P`, -1 for `G` |
| area | mask area in pixels for `P`, -1 for `G` |
| mask | index of the proposal's RLE in the image's `rle` list for `P`, -1 for `G` |

Rows of one image are contiguous: proposals first, then ground truth.

## rle.jsonl

`{"id": ..., "h": ..., "w": ..., "rle": [counts, ...]}`. `rle[j]` is the COCO compressed-RLE counts string of proposal `j`;
decode with pycocotools using size `[h, w]`.

## Features

768-d DINOv2 ViT-B/14 CLS token after the final layernorm (`pooler_output`), computed in fp16 and stored as float16.
Crop: square around the box with 10% context on each side, bicubic resize to 224 x 224 in sRGB, ImageNet mean and std.
DINOv2 only ever sees standard sRGB crops. Rows are stored as the encoder produced them. The old Rust reader rescaled every
row to RMS 1 on load; any reader that does so must state it.

## What the cache contains about labels

`G` rows carry the class of every ground-truth box, including classes from later tasks, because the test set and the
joint-training baseline need them. The cache is not a promise about what a method may read. The learning code must take
only boxes of classes introduced up to the current task, and a test checks that (see `docs/eval_protocol.md`).

## Index and annotations (not part of the cache)

`$KF_ROOT/data/index/images.jsonl` lists every image with its source file, size, split roles and ground truth.
`$KF_ROOT/data/index/eval/Annotations/` holds VOC-style XML for the test and calibration images, for the ORE evaluator.

## Keyframe memory files (`memory/`, `baselines/keyframe.py`)

All little-endian. `kfmem` writes the state and the deltas. `baselines/keyframe.py` writes the task and query files.

| File | Layout |
|---|---|
| `object_space.npz` | `mean` (768), `basis` (768 x K), `s2_off`, `d_off`: the frozen PCA object space |
| task file (TSK1) | `TSK1`, rows (u64), K (u32), number of allowed classes (u32), the allowed classes (u32 each), then per row: label (u32) and K f32 |
| query file (QRY1) | `QRY1`, rows (u64), K (u32), then per row K f32 and the squared length the projection dropped (f32) |
| scores | rows x 80 f32: minus bits per class, `-inf` for classes with no keyframe |
| state (KFM2) | header: `KFM2`, version 2 (u32), K, r (u32), z, q, shrink (f32), growth (u32: 0 dl, 1 one, 2 gate), pool (u32), s2_off (f32), d_off (u32), running isotropic variance (f32, u64), generator state (u64), 80 class counts (u32 count, then u64 each), keyframe count (u32); then per keyframe: label (u32), r (u32), compressed-member count (u64), s2, logdet, member code-length mean and standard deviation (f32), anchor (K f32), variances (r f32), directions (r x K f32) |
| deltas (KFD1) | `KFD1`, keyframe count (u32), then per keyframe: member count (u64), r (u32), members x r f32 coefficients |

Version 1 files, without the two code-length numbers, still load; their keyframes then have no gate statistics.
Keyframe records are written from the stored values alone, so a frozen keyframe's record is byte-identical in every later
state. States are saved only between tasks, when every keyframe is frozen.
