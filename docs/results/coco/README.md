# COCO label noise and class discovery

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 15, 2026

Darshan's study asks how well a learner remembers earlier objects when later training labels are unreliable. It uses precomputed DINOv2 crops from COCO val2017 and the earlier KFM1 memory. Classes follow the order in the local feature folder, with four groups of 20 and a background class introduced in Task 1. This differs from the [M-OWODB detection study](../README.md) in its data, class order, memory and task. Crop accuracy and detection mAP50 measure different outcomes.

## Results and evidence

- [Label noise](noise_local.md) compares uniform random relabeling and substitution by the closest other class mean in the same task. Matching positive proposals follow their annotated object. Calibration, test and background labels remain intact.
- [Cluster promotion](promote_local.md) groups provided object crops in Tasks 2–4. A simulated teacher inspects up to five members per cluster and assigns the majority label. Ground truth determines which crops belong to each task. This tests naming groups after objects have been isolated. It cannot establish how often a detector discovers unknown objects in real scenes.
- The optional screen audits disagreement with the supplied training label once the class has enough examples. An audit records flags without correcting them. Separate runs can drop or relabel flagged crops before they are learned. The screen only acts on incoming training crops: it never edits or removes a frozen keyframe.
- [Label review](review_local.md) measures the audit screen with 20% nearest-class noise. A simulated reviewer gives the N most suspicious training crops (ranked by bits saved under another label) their true label, then the memory learns the corrected copy. Reviewing 10,000 crops fixed 3,945 wrong labels and raised Task 1 accuracy after Task 4 from 67.7 to 71.6% (clean labels: 73.9%).

Darshan Kedari recorded aggregate results for the noise, promotion and review studies. The individual run logs are unavailable. In the promotion experiment, we let the classifiers predict only labels the simulated teacher assigned. We still count every test object when calculating accuracy. We average cluster purity within each seed before measuring variation across seeds.

### Clean replication

We rebuilt the four clean checkpoints locally. All four matched the original saved KFM1 files byte for byte. After Task 4, keyframes classified **73.9%** of Task 1 objects and **65.8%** of all objects correctly. These figures use object labels only. The [clean rerun CSV](clean_bytes.csv) includes eight methods. The plotted budgets come from rounded MB values at two bytes per stored number. The [class cost CSV](class_cost.csv) counts parameters directly from the checkpoints and includes background.

![Accuracy on the original 20 classes and all 80 classes compared with the storage budget](clean_bytes.png)

The original comparison tuned SLDA shrinkage and linear weight decay using all four tasks together on calibration images. The submission selects shrinkage on currently observed classes and chooses weight decay on Task 1 calibration images. The clean linear results can differ from the archive. This change affects the local comparison only. The archived noise and promotion sweeps were not rerun in full.

## Reproduce the study

From the repository root use the [main Python environment](../../../README.md) and Rust with edition 2024 support. The tests work without COCO. Matplotlib is optional for the plot and its rendering test.

```bash
cargo test --manifest-path local_coco/Cargo.toml --release --locked --offline
.venv/bin/python -m unittest discover -s tests
```

The sweeps need the original local COCO crop cache under `datasets/coco/feats`. Supply paired `.f32` and `.tsv` files for `train_gt`, `train_pos`, `train_bg`, `train_hneg`, `test_gt` and `test_bg`. Each row contains 768 little-endian float32 values. Its matching TSV row contains the numeric image ID, x, y, width, height and label. Object IDs run from 0 to 79 and background is 80. The learner withholds training images whose numeric ID ends in 1 for calibration. The submission excludes this cache and its original extraction pipeline. Only the optional rerun needs these inputs. The sweeps below create the files under `results/coco/`, including the clean log and feature copies used by the later commands.

```bash
bash scripts/noise_local_sweep.sh datasets/coco/feats results/coco
env BUDGETS=5 bash scripts/promote_local_sweep.sh datasets/coco/feats results/coco
.venv/bin/python experiments/summarize_noise_local.py results/coco --out results/coco/noise.md
.venv/bin/python experiments/summarize_promote_local.py results/coco --out results/coco/promotion.md
.venv/bin/python scripts/add_class_cost_local.py results/coco/feats/clean_s0 --out results/coco/cost.csv
.venv/bin/python -m pip install matplotlib
.venv/bin/python experiments/plot_bytes_local.py results/coco/clean_s0.txt --out results/coco/clean_bytes
```

The two sweeps can share a clean reference. Use a fresh output directory for different settings or an interrupted run. Existing completed tables are skipped. Training copies share unchanged inputs through symbolic links. Set `DRY=1` to preview commands. To exercise screening on one noise condition, run the following command.

```bash
env SCREEN=audit KINDS=uniform RATES=10 SEEDS=0 bash scripts/noise_local_sweep.sh datasets/coco/feats results/audit
```

To test simulated review on that audit, use matching noise settings and a review budget of 1,000 rows. The script writes the comparison table and a JSON review log under `results/review/`.

```bash
env KIND=uniform RATE=10 SEEDS=0 NS=1000 bash scripts/review_local_sweep.sh datasets/coco/feats results/audit/feats results/review
```

For the separate detection pipeline, `baselines/run_baselines.py` accepts `--label-noise 0.1 --noise-kind uniform --noise-seed 0`. The default rate is zero. Each task's training labels are corrupted once and shared across the selected methods. See [reproduction instructions](../../reproduce.md) for that cache.
