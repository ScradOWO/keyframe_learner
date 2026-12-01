# When does a keyframe earn its storage?

The CS 7170 proposal asks whether a small, gradient-free memory can keep recognizing old classes, recognize unfamiliar objects, and store experiences as deltas. The original experiments already tested recognition. This study adds two questions that change the design. Can a familiar observation pass through without growing the learner? If the user later asks for a particular observation, how many bytes buy the detail needed to retrieve it?

## What the learner stores

A frozen DINOv2 encoder produces a 768-dimensional feature for each object crop. Each keyframe models a local distribution with a mean, a few principal directions and a residual variance. The Rust learner can grow a patch on surprise. At a task boundary it fits, splits or merges active patches and freezes them. Scores combine the local Gaussian cost and the patch's share of its class. The shared encoder and SAM proposer are required for raw-image detection and excluded from per-method memory sizes.

Mixtures of local probabilistic PCA and distribution-based classification on frozen features both have precedents. Compressed replay also has a substantial literature. The hypothesis worth testing here is that the *same frozen dictionary* can serve recognition, accommodate new classes, and make randomly accessible feature episodes cheaper at a specified retrieval quality. That claim has to survive charging for the dictionary and comparing conventional compression. [Mixtures of probabilistic PCA](https://www.microsoft.com/en-us/research/publication/mixtures-of-probabilistic-principal-component-analyzers/) · [FeCAM](https://papers.nips.cc/paper/2023/hash/15294ba2dcfb4521274f7aa1c26f4dd4-Abstract-Conference.html) · [REMIND](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123530460.pdf) · [Online learned compression](https://proceedings.mlr.press/v119/caccia20a.html)

Three sizes answer different questions. KFM1 or packed KFI1 is the inference dictionary. KFC1 also contains the state needed to resume training at a task boundary, including membership counts, config and RNG state. The episode archive assigns an address to each input row and charges for the offset table, labels or patch references, coefficients or literal payload, and integrity checks. Its decoder reconstructs RMS-normalized features. A caller that needs original images, crop coordinates, persistent external IDs or the original feature norm must store those separately.

## Frozen keyframe reuse

Previously, even a repeat of a mature, frozen pattern could open fresh storage at the next task. The experimental admission rule asks whether the cheapest existing patch predicts the supplied label and whether the observation's squared Mahalanobis distance lies below the Gaussian reference threshold of D + 3√(2D). If that patch is mature and frozen, the classification learner can skip the example. It neither changes the old patch nor increases its membership. Recording each encounter remains a separate choice for the episode archive. Real embeddings need empirical coverage checks because they need not follow the Gaussian reference. Earlier work also used online dictionary admission to bound model growth. [Kernel recursive least-squares](https://cris.technion.ac.il/en/publications/the-kernel-recursive-least-squares-algorithm-2/)

The four stages used half of each of ten classes, exact repeats, fresh crops of those same classes, then two new classes. Per seed, both policies saw the same examples in the same order and were scored on image-disjoint COCO calibration crops. The final accuracy is macro-averaged over old classes represented in that seed's holdout.

| Seed | Original checkpoint B | Reuse checkpoint B | Original old accuracy % | Reuse old accuracy % |
|---|---:|---:|---:|---:|
| 1 | 803,914 | 410,186 | 83.45 | 83.43 |
| 2 | 803,914 | 404,013 | 83.39 | 84.50 |
| 3 | 803,914 | 410,186 | 83.83 | 82.65 |
| 4 | 803,914 | 397,861 | 84.11 | 84.55 |
| 5 | 803,893 | 416,317 | 82.95 | 83.70 |

On seed 1, reuse skipped 701 of 770 exact repeats and 557 of 768 fresh old-class crops. It admitted all 88 new-class examples. Both runs finished with 33 patches. Fewer admitted points reduced the fitted ranks. These five runs share a source corpus and a deliberately repeated stream. They establish a mechanism to reduce growth and give a range of observed accuracy changes. The production M-OWODB trainer retains the original policy for a comparable baseline.

## Paying for classification and reconstruction

On a separate 12-class COCO stream, 1,626 training crops arrived over four class-incremental tasks. We held out 291 calibration crops from different images. The last column is the relative squared error of training episodes using the information retained for each episode at freeze time. The held-out projection error asks how well the true class's learned geometry represents a fresh example. It requires the input to compute its projection.

| Method | Bytes | Held-out accuracy % | Held-out projection error % | Training reconstruction error % |
|---|---:|---:|---:|---:|
| All coefficient rows in checkpoint | 559,106 | 80.1 | 57.5 | 41.3 |
| Retain rows reducing anchor error by at least half | 510,646 | 80.1 | 57.5 | 56.5 |
| Compact checkpoint | 471,286 | 80.1 | 57.5 | 76.5 |
| Class means and counts | 36,912 | 82.1 | 78.8 | 77.0 |
| Class-balanced 1-NN within compact budget | 442,948 | 64.6 | 116.8 | 103.4 |

The selective checkpoint kept 43.2% of rows. All 291 predictions agreed across the three keyframe variants, and pausing after task 2 yielded a byte-identical final compact checkpoint. The lower reconstruction error buys a real capability. Class means won on accuracy and size here. In the existing 80-class COCO crop benchmark, rerunning the baselines gave 65.8% object-only accuracy for keyframes, 52.4% for means, 63.9% for streaming LDA, 60.3% for all-example 1-NN and 68.7% for jointly trained linear classification. Which regime benefits from local directions is an empirical question.

With one patch per class, the small four-task stream also scored 80.1%, with 12 patches versus 13 under adaptive growth. In a one-class-at-a-time run with 40–200 cached examples per class, a new class added 15,401–52,313 checkpoint bytes and took about 1–22 ms for fitting plus consolidation on this CPU. That timing excludes feature extraction, serialization and evaluation. Rank settings of 32, 64 and 256 collapse to the same effective cap on this sample because fitting requires ten members per direction. Those runs cannot distinguish the proposal's three ranks.

## Packing the recognition dictionary

The final incremental COCO dictionary has 221 patches and 3,136 principal directions. The packed format uses one scale per int8 vector and retains the scoring metadata in float32. Python expands the vectors for inference. These are serialized file sizes. Execution RAM, the shared feature models and a resumable checkpoint are separate costs.

| Dictionary | Bytes | Accuracy on 2,165 calibration objects, object classes only % | Background accuracy % |
|---|---:|---:|---:|
| Original float32 | 10,329,680 | 63.65 | 72.06 |
| Float16 vectors | 5,173,328 | 63.65 | 72.06 |
| Int8 vectors | 2,608,580 | 63.70 | 72.10 |

Six object-only predictions changed after int8 packing. Removing directions according to their expected Gaussian likelihood contribution looked attractive until we measured background. At 1,768 directions the dictionary occupied 1,547,012 bytes and background accuracy fell to 33.22%. Reserving a proportional share for background recovered 69.44% background accuracy and reduced object-only accuracy to 57.00%. Full-basis int8 is the supported choice from this pilot.

## Remembering a category and retrieving an individual

The original Gaussian score is a negative log likelihood up to a constant. Its split/merge penalty approximates parameter cost with a fixed number of bits per float. Neither quantity tells us the size of a decodable episode. We built a codec that tries an anchor, a prefix of half-precision PCA coefficients, packed 1-, 2- or 4-bit scalar coordinates, and a raw fallback. It chooses the shortest packet whose *decoded* relative squared error satisfies a requested bound. A 0.50 ceiling permits squared error up to half the original feature energy. This is substantial information loss. The scalar-only control uses the same fidelity check, address table, labels and framing, with a fixed Gaussian Lloyd–Max quantizer. The hybrid can refer to a same-class patch because the encoder is given the gallery label. Query labels are hidden during retrieval. [Lloyd, least-squares quantization](https://ieeexplore.ieee.org/abstract/document/1056489/)

On the first 512 calibration crops, raw float16 features and labels occupied 788,480 B. At a 0.50 ceiling, a keyframe/PCA codec with only raw escapes used 416,504 B. Adding scalar escapes cut the archive to 32,024 B. It selected 77 anchors, 168 PCA packets and 267 scalar packets, preserved all labels, and reloaded with identical decoded features. The standalone scalar codec used 53,816 B. Charging the hybrid's full 2,608,580 B dictionary brings its total to 2,640,604 B. If future crops have the same coding mix, it would take approximately 61,289 rows to amortize the dictionary against scalar-only. This is an extrapolation. A recognition system already shipping that exact dictionary pays only the incremental archive cost.

We queried the 512-row gallery with two more blocks of 512 calibration crops each. No image appears in more than one block. Reference-neighbor agreement means recovering the same row as cosine nearest-neighbor search on the original float32 features. Category accuracy compares the retrieved row's label to the query's ground truth. Query block A exposed a failure: at the 0.50 ceiling, hybrid compression reduced reference-neighbor agreement to 32.23% while improving category accuracy. This motivated a per-row error limit, computed from the gallery alone. Block B was reserved from that investigation.

| Policy, maximum error 0.50 | Episode archive B | Dictionary B | Original neighbor recovered on B % | Query class correct on B % | Original gallery rows retrieving themselves % |
|---|---:|---:|---:|---:|---:|
| Original float32 features | 1,574,912 incl. labels | 0 | 100.00 | 42.97 | 100.00 |
| Scalar | 53,816 | 0 | 74.22 | 42.19 | 100.00 |
| Scalar + one compact anchor per class | 49,700 | 64,164 | 51.95 | 39.84 | 93.36 |
| Scalar + full keyframe dictionary | 32,024 | 2,608,580 | 38.87 | 44.14 | 78.52 |
| Scalar with per-row angular limit | 165,560 | 0 | 84.57 | 42.58 | 100.00 |
| Full keyframe dictionary with the same limit | 164,847 | 2,608,580 | 84.38 | 42.58 | 100.00 |

The angular limit preserves the identity of distinct clean gallery directions. For a row whose nearest other direction makes angle α, constrain its relative squared reconstruction error to less than sin²(α/2). Its decoded direction then moves less than halfway to its closest competitor. By the angular triangle inequality, querying with the original row retrieves itself. Identical directions are inherently tied. The implementation uses a small strict margin and computes distances in batches. This is an offline gallery operation with quadratic comparison cost. It guarantees clean self-retrieval only. The measured 84.38% agreement describes *different-image* queries.

**Design decision.** Use compact classification checkpoints for learning. Give the episode writer an explicit choice between recognizing a category and preserving the identity of an observation. At the strict instance-preserving setting the full dictionary saved just 713 B across 512 rows versus scalar-only. For a recognition service already paying for the dictionary, the more permissive hybrid bought cheaper category-level recall. A storage-only service has a strong dictionary-free option. For a larger experiment, fix a required neighbor-recovery rate first, then compare total bytes against scalar and a trained product quantizer on an untouched image stream. Fit the quantizer on training images and charge its codebook. [Product Quantization for Nearest Neighbor Search](https://inria.hal.science/inria-00514462v2)

## Detecting objects

The proposal uses novelty and objectness for different decisions. A costly crop can be an unfamiliar object, a familiar object's part or background. A supervised logistic ranker learned from proposal geometry, SAM scores and memory costs materially improved *known-class* localization on VOC. The memory stayed gradient-free. Calibration covered 627 VOC images with five image-disjoint folds for fitting and validating the ranker. The baseline settings and unknown cutoffs were already derived from calibration. We then applied the saved ranker and settings to the first 1,000 VOC 2007 test images, including 72,181 proposals, with no test-time refit.

| VOC pilot | Baseline | With ranker |
|---|---:|---:|
| Calibration out-of-fold AP50 | 21.4 | 28.6 |
| Held-out AP50 | 20.7 | 28.7 |
| Held-out COCO-style mAP | 10.4 | 15.4 |
| Held-out detections per image | 44.5 | 44.4 |

The COCO unknown-detector pilot reproduced 20.6 known AP50 and 25.7% unknown recall at K=10. Its historical A-OSE of 229 counts unknown *objects* hit by confident known boxes. ORE's A-OSE counts *detections*, including repeated overlaps. The official-layout evaluator implements the latter. A separate calibration experiment with four hidden-class folds and two disjoint image halves found little gain from class-specific novelty cutoffs. Mean AP50 changed from 27.88 to 27.83, unknown recall from 42.16% to 42.48%, and pilot A-OSE from 5.50 to 5.62 per fold-half. The global cutoff remains the default. [ORE](https://openaccess.thecvf.com/content/CVPR2021/papers/Joseph_Towards_Open_World_Object_Detection_CVPR_2021_paper.pdf) · [ORE evaluator](https://github.com/JosephKJ/OWOD/blob/master/detectron2/evaluation/pascal_voc_evaluation.py) · [PROB](https://openaccess.thecvf.com/content/CVPR2023/papers/Zohar_PROB_Probabilistic_Objectness_for_Open_World_Object_Detection_CVPR_2023_paper.pdf)

The arbitrary-image path ran SAM, DINOv2 and the task-1 memory on CPU, including proposals, calibration, suppression, drawing and JSON export. On COCO image 285 a whole bear received an unknown box. Bear is outside that pilot memory's 20 known classes. This checks the user-facing pipeline on a real image.

## Reproduce the contained runs

From the repository root, with the existing Python environment, frozen model weights and the cached COCO or VOC features:

```fish
cargo build --release --locked --offline --no-default-features
cargo test --release --locked --offline --no-default-features
cargo test --manifest-path agent/Cargo.toml --target-dir target --release --locked --offline --no-default-features
cargo test --manifest-path arc/Cargo.toml --release --locked --offline
.venv/bin/python -m unittest discover -s scripts -p 'test_*.py'
.venv/bin/python scripts/test_objectness.py
.venv/bin/python scripts/test_sam_infer.py
target/release/keyframe manifold storage coco n=200 seed=1
target/release/keyframe manifold storage coco one n=200 seed=1
target/release/keyframe manifold storage classes coco n=200 seed=1
for seed in 1 2 3 4 5
    target/release/keyframe manifold storage admission coco n=200 seed=$seed
end
.venv/bin/python scripts/memory_tradeoff.py
.venv/bin/python scripts/memory_format.py datasets/coco/feats/memory_inc4.bin /tmp/keyframe-int8.bin --precision int8
.venv/bin/python scripts/episode_codec.py --memory /tmp/keyframe-int8.bin --rows 512 --save /tmp/keyframe-episodes.kfe
.venv/bin/python scripts/episode_codec.py --memory /tmp/keyframe-int8.bin --rows 512 --self-margin --save-scalar /tmp/keyframe-instances.kfe
.venv/bin/python scripts/episode_retrieval.py --memory /tmp/keyframe-int8.bin --confirm
.venv/bin/python scripts/novelty_ablation.py
env KF_DATA=datasets/voc .venv/bin/python scripts/objectness.py --evaluate datasets/voc/feats/objectness.json
.venv/bin/python scripts/coco_detect.py open datasets/coco/val2017/000000000285.jpg /tmp/bear.jpg device=cpu json=/tmp/bear.json
```

Generate a new ranker with `scripts/objectness.py --save NEW.json` under `KF_DATA=datasets/voc`. Generate a new COCO calibration with `scripts/open_world.py calibrate`. New calibration artifacts bind the decision thresholds to the memory's SHA-256. The scripts for fitting a ranker, fitting novelty and evaluating their held-out images are separate entry points.

## Official-layout build

The adapter uses the published VOC/COCO class order and six aliases. It filters future and earlier-task annotations from the current training list before selecting positives, negatives and parts. Real objects with hidden labels can therefore occur in sampled background, as they would under partial annotation. Calibration membership is a stable hash of the official image ID across tasks. Test images keep all labels. The trainer learns only new foreground classes and any background rows from each task. It exports a classifier and a resumable state at every boundary. [ORE dataset loader](https://github.com/JosephKJ/OWOD/blob/master/detectron2/data/datasets/pascal_voc.py)

A contained two-task run used four real VOC training images and two real COCO training images arranged in the official XML/list layout. It extracted 94 and 51 training rows and grew from six to eleven keyframes. Training in one process and restarting from the first checkpoint produced identical final inference and resume files. A separate three-image detection fixture includes an image with no masks, a missed unknown, and a correct unknown. Its exported detections gave the hand-computed 50% unknown recall. These fixtures exercise the build. Published comparisons require the actual official lists and test set.

We also ran both the keyframe and nearest-class-mean detectors through calibration, inference export and evaluation with real SAM/DINO features. Both saw the same 816 proposals on 12 calibration images and 417 proposals on five separate test images. The five-image fixture checks execution only. The NCM control uses online class means and counts, calibration-only distance scaling, the same hidden-class tuning grid and geometric suppression. Both exporters reserve the selected unknown detections inside the 100-box total per image. The two-task NCM snapshots occupied 15,432 and 27,768 B.

On a hand-worked fixture with an unknown hit, a duplicate prediction, and a difficult object, we ran the upstream ORE XML parser, AP, detection matching and WI functions directly with local file I/O. Both implementations produced dog AP50 77.2727%, unknown recall 50%, A-OSE 1 and WI 0.25. The reference file SHA-256 was `de62835f157b92b67055edabcf51b4367679b9c592f983cda26d97d7364bc6af`. [Upstream evaluator source](https://github.com/JosephKJ/OWOD/blob/master/detectron2/evaluation/pascal_voc_evaluation.py)

The following fish example expects the merged ORE dataset, local model weights and a new output directory. Run from the repo root. Feature extraction for the official dataset is the expensive part.

```fish
set source_root /path/to/official/OWOD
set run_dir (pwd)/datasets/owod/run
function run_official
set task_dirs
for t in 1 2 3 4
    set data (pwd)/datasets/owod/t"$t"_train
    .venv/bin/python scripts/owod.py $source_root t"$t"_train --out $data; or return 1
    env KF_DATA=$data COCO_SPLITS=train COCO_KINDS=gt,bg,pos,hneg .venv/bin/python scripts/coco_feats.py; or return 1
    set -a task_dirs $data/feats
end
target/release/keyframe manifold owod $run_dir $task_dirs; or return 1
.venv/bin/python scripts/owod_ncm.py train $run_dir-ncm $task_dirs; or return 1
# A stopped run with one completed task can instead continue with just the remaining feature directories.
# target/release/keyframe manifold owod --resume 1 $run_dir $run_dir $task_dirs[2..4]
for t in 1 2 3 4
    set data (pwd)/datasets/owod/t"$t"_train
    env KF_DATA=$data .venv/bin/python scripts/sam_props.py masks cal; or return 1
    env KF_DATA=$data .venv/bin/python scripts/sam_props.py feats cal; or return 1
    if test $t -eq 1
        env KF_DATA=$data .venv/bin/python scripts/sam_props.py masks test; or return 1
        env KF_DATA=$data .venv/bin/python scripts/sam_props.py feats test; or return 1
        set first $data
    else
        # Same official test list, integer IDs, proposals and frozen encoder across all four tasks.
        for f in sam/test.jsonl feats/test_sam.f32 feats/test_sam.tsv
            ln -s $first/$f $data/$f; or return 1
        end
    end
    env KF_DATA=$data .venv/bin/python scripts/open_world.py calibrate mem=$run_dir/memory_inc$t.bin known=(math 20 x $t) out=$data/cal.json; or return 1
    env KF_DATA=$data .venv/bin/python scripts/open_world.py export cal=$data/cal.json out=$data/dets.json; or return 1
    .venv/bin/python scripts/owod_eval.py $source_root $t $data/dets.json --data $data; or return 1
    env KF_DATA=$data .venv/bin/python scripts/owod_ncm.py calibrate $run_dir-ncm/ncm_inc$t.bin $data/ncm-cal.json; or return 1
    env KF_DATA=$data .venv/bin/python scripts/owod_ncm.py export $data/ncm-cal.json $data/ncm-dets.json; or return 1
    .venv/bin/python scripts/owod_eval.py $source_root $t $data/ncm-dets.json --data $data; or return 1
end
end
run_official
```

The official-layout evaluator reports current, previous and all known mAP at IoU 0.5, unknown recall, A-OSE and WI at recall 0.8. It documents empty-class averaging, strict overlap, ties and rounding. Before citing a result, run the original ORE evaluator on the same predictions. The current labels for all reported numbers are VOC pilot, COCO pilot or fixture. The four-task benchmark, comparison against published detectors and the proposal's larger effective-rank ablation are outstanding.

## Next study

1. Freeze the reuse policy and measure bytes, per-class forgetting and admission frequency on an untouched stream containing both revisits and new modes. Include a class-mean learner, a byte-matched exemplar buffer and class order permutations.
2. For episodic storage, sweep the distortion limit on development data. Preselect an instance-retrieval target and a category-retrieval target, then compare the codecs at each target on independent images. Report dictionary, archive and external addressing bytes separately and together. An evolving dictionary must retain each referenced version or re-encode its dependent episodes. The current archive binds one immutable dictionary by hash.
3. Run the actual four M-OWODB tasks for the course comparison, using the same proposal cache for competing heads. Report previous/current mAP, unknown recall, open-set errors, serialized state and time per added class, alongside the shared model costs. Prioritize this over the hierarchy and lighting stretch goals. Run the larger corpus only for claims whose precision, amortization length or effective PCA rank requires it.
