# Reproducing the full study

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 14, 2026

Use the [README](../README.md) for the tests and single-image demo. The commands below are for rebuilding the benchmark. They assume the same release build, Python environment and public model downloads. Start at the repository root, in Bash (`bash` from fish), with fresh output directories.

## Prepare the shared cache

Use the public PASCAL VOC 2007 trainval and test archives, VOC 2012 trainval and MS COCO 2017 train, validation and instance annotations. Preserve the original directory names. The project includes the [ORE ID lists](../eval/splits/ore_m_owodb/). Supply the external data in the layout below. The commands generate the index, cache and run directories locally. Full extraction needs a GPU and considerable local storage. It is unnecessary for the bundled demo.

```text
datasets/ore_explorer/data/raw/
  VOCdevkit/VOC2007/{JPEGImages,Annotations}/
  VOCdevkit/VOC2012/{JPEGImages,Annotations}/
  coco/train2017/
  coco/val2017/
  coco/annotations/instances_train2017.json
  coco/annotations/instances_val2017.json
```

```bash
set -euo pipefail
export KF_ROOT="$PWD/datasets/ore_explorer"
export KF_RESULTS="$PWD/results/explorer"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python pipeline/build_index.py
for queue in q0_test q1_val q2_t1 q3_coco; do
    .venv/bin/python pipeline/extract.py --device cuda --queue "$queue" --shard-size 50
done
```

Extraction skips completed shards. The expected queues have 183, 80, 312 and 1,910 completed shards respectively. The [cache documentation](cache_format.md) describes alignment and formats. If the complete Explorer snapshot is available, place its `data/index/` and `cache/` under `datasets/ore_explorer/` and skip extraction. New model or library versions can change the proposals. The submitted coverage check intentionally rejects changed counts.

## Reference, exploratory memory and matched replay

Each learner sees the same training boxes. The first task uses 37,594 boxes. The next three use 109,847, 109,291 and 132,689. The reference fits a 256-dimensional object space on at most 200,000 unlabelled task 1 proposals. Full width keeps all 768 coordinates. Both use up to 16 local directions, a pool of 40 and description-length growth. The shared objectness ranker uses 60 task 1 training shards.

```bash
for seed in 0 1 2; do
    bash experiments/local_study.sh ref "$seed" --explorer
    bash experiments/local_study.sh fullwidth "$seed" --explorer
    bash experiments/local_study.sh linear_replay "$seed" --explorer
done
.venv/bin/python experiments/local_tables.py results/explorer --explorer
```

Use a clean `results/explorer` for each series. Replay reads the completed reference for its seed to set the byte limit for each task. The audit verifies seeds, ranking weights, budgets, test order, proposals and training coverage. Compare `results/explorer/tables/study.csv` with the [archived study](results/study.csv). CPU thread counts and GPU arithmetic can affect timing and numerical results.

## Other baselines and ablations

These commands exercise the current code at the same fixed ranking setting as the comparison. The earlier Explorer sweeps also measured other α values. [Run settings](results/settings.json) record those arguments. For runs marked `no-git`, we could not verify the exact code version used. Results may differ when you repeat those runs.

```bash
common=(--tasks 4 --seed 0 --objectness geom+feat --obj-train-shards 60
        --obj-keep 1 --obj-alpha 0.5 --fixed-alpha --require-full-test)
.venv/bin/python baselines/run_baselines.py "${common[@]}" --name base \
    --methods ncm,slda,knn,linear_joint,linear_ft,linear_replay --replay-mb 1,5,20
for job in K32 K64 one; do
    bash experiments/local_study.sh "$job" 0 --explorer
done
for keep in 0.80 0.90 0.99; do
    .venv/bin/python baselines/run_baselines.py "${common[@]}" --methods keyframe \
        --kf-K 256 --accept "$keep" --name "accept_$keep"
done
.venv/bin/python experiments/add_class_cost.py --kf-run "$KF_RESULTS"/*_ref_s0 \
    --base-run "$KF_RESULTS"/*_base_s0 --out "$KF_RESULTS/add_class_cost.csv"
```

The cost experiment independently adds one class to the same task 1 state. The original study used a 5 MB replay setting for this measurement. It is separate from the per-task matched replay comparison.

## Implementation and provenance

- [Data preparation](../pipeline/build_index.py) and [feature extraction](../pipeline/extract.py) produce the shared input. All crop pixels are standard sRGB.
- [Rust memory](memory.md), [other learners](baselines.md) and [ORE protocol](eval_protocol.md) describe fitting, detection and evaluation.
- The archived full study ran the same local scripts in parallel on Modal. [The cloud runner](../experiments/modal_study.py) is optional and requires a configured Modal account and volumes. No network service, cluster or private account is required to audit the submitted metrics. Optional plotting uses Matplotlib.
- The pilot, Colab and cloud utilities document earlier ways to build or distribute the cache. They are outside the local full-study execution path. Do not mix pilot and full-study features.
