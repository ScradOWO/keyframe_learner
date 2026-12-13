# Reproducing the four-task study

Atharva Keskar, Romit Basak, Darshan Kedari. CS 7170 Advanced Perception. December 13, 2026.

The [latest results](full_test.md) cover the complete ORE test list with pilot training. The [earlier report](../output/pdf/keyframe.pdf) and local presentation at `output/slides/keyframe.pptx` describe the smaller pilot. For a fresh checkout, start with [pilot setup](#reproduce-locally), then extend the test cache.

## Data boundary

Use the checked-in [ORE lists](../eval/splits/ore_m_owodb/) at the recorded upstream commit. Reserve all published test and validation IDs before sampling training. Include available VOC 2007 and take the lowest SHA-256 hashes of COCO image IDs per role, up to 1,000 validation and 1,500 per training task. A COCO image can occur in several training lists. Only its current, non-difficult classes reach the learner at that step. Task 1 uses VOC 2007 only.

The pilot test set is the intersection of the published list and the earlier local SAM cache. The extension adds all remaining test images. Keep the original order and duplicate entries. See `coverage.csv`. Some test photos appeared in older pilot calibration work. The new calibration split is disjoint, but this is an exploratory evaluation. The training subset and omitted VOC 2012 data preclude a full benchmark claim.

## Extend evaluation to every published test image

From the repository root run `bash experiments/full_test.sh` on the local CUDA machine. It reads the existing pilot, local JPEGs and offline weights. Keep the terminal open. The new cache lives in `datasets/ore_full_test`. It keeps the original 45 test shards and appends one shard per additional image in sorted ID order. The extraction bar counts the 6,871 additional images and displays the remaining extraction time. For a second terminal use `tail -f results/full_test/progress.log` to see milestones every 50 images and per-task results.

The command runs K=768 q=4, K=256 q=16 and the six baselines over all four tasks. The two memories and linear methods use seeds 0, 1 and 2. Class means, streaming LDA and 1-NN run once. Replay uses the reference budget. The runner skips saved images and completed jobs on restart. An interrupted evaluation job restarts from task one. Only one runner can hold the lock at a time.

The final audit requires the exact published test list, including repeated IDs. Share `results/full_test/tables/study.csv` and `results/full_test/tables/coverage.csv`. The original pilot training and calibration subsets remain fixed. Describe this as **full test coverage with partial training**.

### Modal extraction and full-test evaluation

Use a clean checkout of the study code, the release build of `memory/target/release/kfmem`, and an initialized `datasets/ore_full_test` with the pilot queues and complete evaluation annotations. Stop the local runner first. The existing snapshot in `results/modal` and volume `keyframe-ore-test-v1` belong together. Keep them for resume. Only run the following setup for a new, empty volume.

```bash
.venv/bin/python -B pipeline/modal_cache.py snapshot
modal volume create keyframe-ore-test-v1
modal volume put keyframe-ore-test-v1 results/modal/prior.zip /prior.zip
modal run experiments/modal_study.py::stage
modal run experiments/modal_study.py::extract_batches
```

The first batch measures H100 throughput and counts toward extraction. Check remaining credits and the workspace spending limit before starting or resuming. Each extraction launch permits up to ten H100s for 25 minutes per call. Timeouts limit runtime and cannot enforce a billing cap. To monitor, use `modal app logs -f APP_ID` with the ID printed by each command.

```bash
modal run --detach experiments/modal_study.py::extend
modal run --detach experiments/modal_study.py::evaluate --commit "$(git rev-parse HEAD)"
```

The second command can start in another terminal during extraction. It waits up to 25 minutes for all checkpoints. Extraction skips completed batches of 25. Modal schedules 18 runs by separating NCM, SLDA and the three linear methods. Only replay waits for the matching seed's reference budget. The local runner groups these methods into 11 runs. Both produce the same 60 comparison cells and check every published test line. Each command skips completed work on resume. Use a separate volume for changed inputs or methods.

After both finish, retrieve the original masks and features plus the audited tables and checkpoints into fresh output paths. The merge checks the local cache configuration, IDs, dimensions, labels and feature rows. It preserves completed images.

```bash
modal volume get keyframe-ore-test-v1 /parts results/modal/
.venv/bin/python -B pipeline/modal_cache.py merge
modal volume get keyframe-ore-test-v1 /full_test.zip results/modal/full_test.zip
.venv/bin/python -B -m zipfile -e results/modal/full_test.zip results/modal/full_test
.venv/bin/python -B experiments/local_tables.py results/modal/full_test --full-test
```

### Optional Colab T4 extraction

Stop the local job with Ctrl+C. From the project root run `.venv/bin/python -B pipeline/colab_test.py make`. Upload only `results/colab/Keyframe_T4.ipynb` to Colab. It includes extraction code and public annotation records for the currently missing images. Choose Python 3, T4 GPU, Latest and Run all. The worker fetches the original image archives, checks their hashes and uses the same model revisions and extraction settings. GPU and runtime differences can still affect numerical results.

Allow the browser to download ZIPs every 250 images. Keep the tab open and verify the downloads before leaving the runtime. Save the completed ZIPs intact in `results/colab/`. If a download is missed, use the Colab Files pane under `/content/keyframe/output`. No Drive mount is used. Rerunning the final cell reuses completed images in the same runtime.

Run `.venv/bin/python -B pipeline/colab_test.py merge` locally to import saved ZIPs. This skips completed images, checks the returned records and refreshes the notebook for any remaining work. After losing a session, upload that refreshed notebook or run `bash experiments/full_test.sh` to finish locally. When all images are present, that same shell command goes straight to the four-task comparisons after checking coverage.

## Reproduce locally

Run from the repository root using the existing project environment. Use a fresh results directory when rerunning. The recorded runs are in `results/local`. The scripts read frozen model weights offline for extraction and the demo. Model files must already be available in the Hugging Face cache.

```bash
export KF_ROOT="$PWD/datasets/ore_pilot" KF_RESULTS="$PWD/results/repeat"
export TMPDIR="$PWD/results/work/tmp" XDG_CACHE_HOME="$PWD/results/work/cache"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export CARGO_HOME="$XDG_CACHE_HOME/cargo" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
cargo build --manifest-path memory/Cargo.toml --release --locked --offline
.venv/bin/python -m unittest discover -s tests
cargo test --manifest-path memory/Cargo.toml --release --locked --offline
```

The local cache is already built. To reconstruct it, supply the original VOC 2007 tree under `datasets/voc/VOCdevkit`, COCO 2017 annotations and images under `datasets/coco`, and both original SAM caches. The VOC adapter is `scripts/voc_to_coco.py`. For each dataset the adapter needs `annotations/instances_val2017.json`, `sam/{cal,test}.jsonl` and `feats/{cal,test}_sam.{tsv,f32}` from `scripts/sam_props.py` using the original image limits. For COCO both splits are complete. For VOC use all of cal and the first 1,000 test IDs in sorted order with `KF_DATA=datasets/voc`. Changing the legacy coverage changes the study. Only on a fresh build, run `pipeline/local_pilot.py download` with the project Python for missing COCO training JPEGs, then `pipeline/local_pilot.py build` for the shared shards. The builder checks proposal alignment and shard IDs. Start a separate cache if any source content changes under the same IDs.

```bash
set -e
for seed in 0 1 2; do
    for job in ref linear K32 K64 one q4 q8 fullwidth rules; do
        bash experiments/local_study.sh "$job" "$seed"
    done
done
for job in simple knn cost; do
    bash experiments/local_study.sh "$job"
done
.venv/bin/python experiments/local_tables.py "$KF_RESULTS"
.venv/bin/python scripts/kfmem_mini_owod.py K=256 q=16 variants=base
.venv/bin/python scripts/kfmem_mini_owod.py K=768 q=4 variants=base
```

The 1-NN job benefits from CUDA. Each run saves config, seed, commit, logs and CSVs. Some initial runs record `c4ba758+dirty` while the study code was being developed. Commit `6856859` captures the pilot implementation. The audit checks seed coverage, training shard lists, test ID order and replay caps. It assumes the same immutable cache across runs. Its outputs are `tables/study.csv`, `cost.csv`, `coverage.csv` and `runs.csv`. Use each run's `per_class.csv` to inspect original-task AP. Cost is the median of independent additions from task 1, with a fixed task-1 budget for replay. The two crop diagnostics write separate metrics CSVs.

## Image demo

```bash
export KF_RESULTS="$PWD/results/local"
demo_dir=$(mktemp -d "$PWD/results/demo-XXXXXXXX")
for name in ref fullwidth; do
    .venv/bin/python scripts/keyframe_demo.py "$KF_RESULTS"/*_${name}_s0 \
        datasets/coco/val2017/000000000285.jpg "$demo_dir/$name" --top 1
done
```

Substitute another image or add `--device cpu` as needed. Each invocation reuses a single set of proposals and embeddings across four checkpoints. The image shows the requested top detections and each JSON contains the full post-NMS list. The pre-rendered seed-zero reference example is in `results/demo-bear`, and the exploratory example is in `results/demo-fullwidth`.

### Earlier memory atlas

The [atlas](atlas/keyframe-atlas.html) visualizes the original VOC and COCO crop experiments. It requires the earlier local memories and crops described in [COCO.md](../COCO.md). Generate the thumbnails locally and open `http://127.0.0.1:8000/keyframe-atlas.html`.

```bash
.venv/bin/python -B scripts/memory_atlas.py docs/atlas/memory.json
.venv/bin/python -B -m http.server 8000 --bind 127.0.0.1 --directory docs/atlas
```

## Interpretation

Keep K=256, r=16, q=16, description-length growth and raw:s95 (logged as share) as the reference. K=768 with q=4, cheaper growth penalties and alternative rejection rules are exploratory. The q parameter changes the cost used to admit keyframes. It does not quantize the files. For cross-method comparisons use `total_bytes`, which charges every float at two bytes. For real file sizes use `checkpoint_bytes`. Both have variants including deltas. Shared detector and ranking weights are excluded.

The immediate research priorities are measuring unknown precision at a fixed proposal budget, testing recognition of old classes across image sources, and validating the full data split. Any change to filtering, thresholds or the first-keyframe rule needs team review. Use the full raw index and [pipeline](runbook.md) in a separate root for a complete run, keeping the local pilot intact.


## Presentation source

The [slide builder](local_slides.mjs) uses the December 13 tables and annotated examples in `results/demo-fullwidth`. The rendered PowerPoint stays local because it embeds the example photo. With Node and `@oai/artifact-tool` available, run `node docs/local_slides.mjs` from the root to write a separate copy under `results/`. The narration describes this specific run. Recheck it before presenting a different sample or set of runs. The local PDF builder is in `results/work/report.py` and uses ReportLab.
