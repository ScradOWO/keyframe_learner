# Runbook: pipeline on Explorer

All paths are on scratch: `KF_ROOT=/scratch/basak.r/keyframe`. The study folders sit at the root of the keyframe_learner
repo (they were in `owod/` until 2026-11-30). From the repo root, sync only those folders there with
`rsync -az --exclude target --exclude __pycache__ --exclude .DS_Store baselines eval experiments memory pipeline scripts tests explorer:/scratch/basak.r/keyframe/code/`.
Never sync `./` from the repo root: it would upload `datasets/`, `fonts/` and the Rust build folders.
Docs stay off the cluster; jobs only need the code.
Login-node processes get killed when they use much memory, so anything heavier than `curl` runs as a SLURM job.

## One-time setup (done 2026-11-24)

1. Datasets downloaded on the login node by `$KF_ROOT/download_data.sh` (resumable `curl -C -`): COCO annotations, val2017,
   train2017, VOC2007 trainval and test, VOC2012 trainval.
2. Python environment: `$KF_ROOT/setup_env.sh` builds `$KF_ROOT/env/venv` with PyTorch 2.14.1 for CUDA 12.6. The CUDA 13 wheels
   that pip picks by default dropped Volta, and Explorer has V100 nodes, so the cu126 index is used.
3. Weights: `scripts/slurm/weights.sbatch` puts SAM ViT-B and DINOv2 ViT-B/14 in `$KF_ROOT/weights`. Jobs run with `HF_HUB_OFFLINE=1`.
4. `scripts/slurm/prep_data.sbatch` unpacks the archives (train2017 only for the images the split files name) and runs
   `pipeline/build_index.py`.

## Extraction

```
sbatch --array=0-7 --export=ALL,QUEUE=q0_test  scripts/slurm/extract.sbatch    # test images first
sbatch --array=0-7 --export=ALL,QUEUE=q1_val   scripts/slurm/extract.sbatch    # calibration images
sbatch --array=0-7 --export=ALL,QUEUE=q2_t1    scripts/slurm/extract.sbatch    # VOC train images (task 1)
sbatch --array=0-15 --export=ALL,QUEUE=q3_coco scripts/slurm/extract.sbatch    # COCO train images (tasks 2-4), as time allows
```

Workers share a queue by shard number. A killed or timed-out worker loses at most the shard it was working on. Resubmitting the
same command skips finished shards (those with a `.done` file). Size the array from the s/img in `smoke.sbatch` output, not from an estimate.

The course partition (`-p courses-gpu --gres=gpu:p100:1 --time=23:50:00`) gives each person 2 P100s that usually start at
once, at about half a V100's speed. The main `gpu` queue can wait for days.

### Sharing extraction with teammates

Each person's GPU allowance is separate, so teammates can run part of a queue in their own scratch folder (`scripts/teammates/`):

1. Stop your own jobs on that queue, then sync the code and build the split (run on the Mac from the repo root):
   `FROM=0,1,2,3 NAMES=romit,atharva,darshan WEIGHTS=44,30,30 bash scripts/teammates/make_bundle.sh`.
   `select_shards.py` deals the unfinished shards out by weight. Your share goes to `$KF_ROOT/lists/romit_shards.txt`. Each
   teammate gets `handoff/kf_bundle_<name>.tar.gz` with code, their part of the index, the shard list and `INSTRUCTIONS.txt`.
2. Run your share: `sbatch ... --export="ALL,QUEUE=q3_coco,EXTRA=--shard-list $KF_ROOT/lists/romit_shards.txt --worker i --workers 2"`
   for i = 0 and 1, each followed by an `--dependency=afterany:<job>` copy in case it runs out of time.
3. Teammates unpack the bundle in `/scratch/$USER` and run `bash keyframe/run_extraction.sh`. It submits a setup job and two
   P100 jobs, and gives `basak.r` read access to their results.
4. `bash scripts/teammates/collect.sh` copies their finished shards into the shared cache. It can be rerun at any time.
5. If a teammate can't run their share, copy the `shards.txt` from their bundle to `$KF_ROOT/lists/` and queue
   `scripts/teammates/takeover.sbatch` behind your own jobs (usage at the top of the file). It checks first and exits if the
   teammate has started after all.

The per-user GPU caps are set separately for each partition: 2 on `courses-gpu` and another 2 on the 1-hour `sharing`
partition. `extract.py --dynamic` has each worker claim one shard at a time with a `.claim` file, so jobs on both partitions
can work through the same list without repeating a shard. Faster GPUs end up doing more of the shards. `takeover.sbatch`
with `RESUBMIT=1` queues a fresh 1-hour job each time one ends.

## Baselines

```
sbatch --account=cs7170.202710 scripts/slurm/baselines.sbatch --tasks 1 --max-test-shards 40 --name smoke_t1
sbatch --account=cs7170.202710 scripts/slurm/baselines.sbatch --tasks 4 --replay-mb 1,5,20 --name full
```

Runs on a CPU node and writes to `$KF_ROOT/results/<run_id>/`. With a partial cache it evaluates only the test images already
extracted and records how many in each CSV row. Method details: `docs/baselines.md`.

## Keyframe memory

Rust is installed in `$KF_ROOT/rust` (rustup, stable). `sbatch scripts/slurm/memory_build.sbatch` builds `kfmem` on a CPU node
and runs the Rust and Python tests; rsync leaves `memory/target` out, so always build on the cluster. Runs use
`baselines.sbatch` with `--methods keyframe` and the `--kf-*` flags (`docs/memory.md`). `scripts/slurm/memory_pilot.sh`
submits the VOC check, and `experiments/pick_config.py` makes the calibration-only choices from its CSVs.

To run another branch beside the main code, sync it to its own folder (for example `$KF_ROOT/code_thr`) and pass that
folder to every job with `sbatch --export=ALL,KF_CODE=$KF_ROOT/code_thr ...`. `common.sh` then points `KF_MEM_BIN` at that
folder's own `kfmem`, so build it there first with `memory_build.sbatch`.

## Analysis scripts

- `experiments/summarize.py RESULTS --scorer geom+feat` prints the tables, the published M-OWODB numbers included.
- `experiments/plot_bytes.py RESULTS --rule share|heldout --out results/bytes_share` draws accuracy against stored bytes.
- `experiments/add_class_cost.py` measures the time and bytes of learning one new class after task 1, per method.
- `experiments/diag_threshold.py` shows which calibration boxes and proposals each threshold rule keeps, by task group.

## Evaluation

`python3 -m unittest discover -s tests` runs the evaluator, byte-counter and cache-writer tests.
`eval/owod_eval.py: evaluate_owod(...)` scores detections with ORE's evaluator. Run folders come from `eval/runlog.py`.
