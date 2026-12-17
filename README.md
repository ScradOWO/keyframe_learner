# Open-World Keyframe Detection

Atharva Keskar, Romit Basak, Darshan Kedari<br>
CS 7170 Advanced Perception · Northeastern University · December 16, 2026<br>
**Operating systems** · Linux, Windows

We built a detector that names objects it knows, flags unfamiliar objects as unknown and learns new classes over time. We wanted to see how much of the training data we could discard while still recognizing the first classes we taught it.

We tested it on M-OWODB, adding 20 classes at a time until we reached 80. Counting two bytes per value, our reference memory used **1.58 MB** for all 80 classes. Keeping all the training features for nearest-neighbor search used **598.54 MB**. Both methods use the same frozen vision models, which we exclude from these figures. After we added the last 60 classes, average precision on the first 20 had dropped by **0.78 points**. That was the smallest drop we saw in our experiments.

[Presentation](presentation/Open-World-Keyframe-Detection.pptx) · [Results](#results) · [Compile and test](#compile-and-test) · [Run on a photo](#run-detection-on-a-photo)

The course project is on `main`. We kept the earlier learner and research prototypes on [experimental](https://github.com/ScradOWO/keyframe_learner/tree/experimental).

## How it works

SAM proposes boxes and DINOv2 turns each crop into 768 numbers. We keep both networks frozen. Our Rust learner fits the class memory directly from those features without gradient updates. We also fit a separate logistic regression on Task 1 to rank the boxes and keep it fixed for every method.

A keyframe summarizes a group of similar examples from one class. It stores their center, the directions they vary in and how much they vary. To label a crop, we find the keyframe that can describe it in the fewest bits. If the cost is still above a cutoff we set on held-out images, we label the crop **unknown**.

We freeze the keyframes after each task. Adding a class can still change a prediction because the new keyframes compete with the old ones.

![The dog keeps its label. The same Frisbee is labeled person in Task 2 and frisbee in Task 3.](docs/detections/dog-frisbee.jpg)

In Task 2, the detector should have called the Frisbee unknown. It called it a person. Once we introduced Frisbees in Task 3, it got the same box right and kept the dog label. The numbers on the boxes are ranking scores.

[More predictions and photo credits](docs/detections/README.md) · [Keyframe diagrams](docs/figures/README.md) · [Memory design](docs/memory.md)

## Results

We trained on 389,421 labeled boxes and held out 3,978 images for calibration. After each task, we evaluated every method on the same 9,119 test images using the same 763,155 proposed boxes. We set the ranking weight to 0.5 and calibrated the cutoff to accept 95% of known boxes.

Task 4 mAP50 covers all 80 classes. We measure forgetting by the drop in AP on the first 20 classes between Tasks 1 and 4.

| Method | Seeds | Task 4 mAP50 ↑ | Task 1 AP loss ↓ | Inference MB ↓ |
|---|---:|---:|---:|---:|
| Keyframes, K=256, q=16 (reference) | 3 | 8.55 | 0.78 | 1.581 |
| Keyframes, K=768, q=4 (exploratory) | 3 | 10.48 | 1.86 | 9.567 |
| Linear replay at reference budget | 3 | 6.98 | 12.23 | 1.476 |
| 1-nearest neighbor | 1 | 9.76 | 2.51 | 598.540 |
| Nearest class mean | 1 | 8.87 | 1.91 | 0.123 |
| Streaming LDA | 1 | 10.26 | 2.52 | 1.303 |
| Joint linear head | 1 | 11.33 | 1.46 | 598.663 |
| Fine-tuned linear head | 1 | 1.02 | 23.72 | 0.123 |

We used the same accounting rule for every method, counting two bytes per floating-point value and excluding the shared SAM and DINOv2 models. The Rust checkpoints on disk use 32-bit floats. In the table, K is the number of feature dimensions and q sets the cost of adding a keyframe.

We gave up some accuracy to save space. With every training example available, 1-NN scored 9.76 mAP50 against our 8.55. Streaming LDA also scored higher and used less memory, but lost 2.52 AP points on the first 20 classes. We ran several baselines with a single seed, so we’re cautious about small differences.

We also measured how often the detector found objects from classes it had yet to learn. Our reference model’s unknown recall was 12.04% after Task 1, 14.76% after Task 2 and 6.19% after Task 3. By Task 4 all 80 classes were known.

[Full results and limitations](docs/results/README.md) · [Comparison CSV](docs/results/comparison.csv) · [Evaluation protocol](docs/eval_protocol.md)

### Label noise

In [Darshan’s COCO study](docs/results/coco/README.md), we tested how well the memory classified individual crops when some training labels were wrong. With 20% nearest-class label noise, we ranked the crops by how strongly the memory favored a different label. A [simulated review of the top 10,000](docs/results/coco/review_local.md) corrected 3,945 labels. When we trained again on the corrected copy, accuracy across all classes rose from 60.6% to 63.6%.

## Compile and test

```bash
git clone --branch main --single-branch https://github.com/ScradOWO/keyframe_learner.git
cd keyframe_learner
```

Open [docs/memory_demo.html](docs/memory_demo.html) from your local copy in a browser. Try **Empty gap** to see how keyframes and class means differ. Then select **Close call** and switch tasks to see how a new class can change a prediction. The demo uses synthetic points and runs offline.

Run the commands below from the folder containing this README. We tested them on Linux with Python 3.12.15 and Rust 1.99.1. On Windows, use a Linux shell through WSL for the full test suite and photo demo. Some scripts depend on Bash and Unix file locking.

### Check the saved results

This check uses only the Python standard library. It verifies the benchmark counts, recomputes the reported comparisons and checks the four checkpoint headers and file sizes. Expect three tests and an `OK` summary.

```bash
python3 -m unittest discover -s tests -p test_submission.py
```

### Build and test the Rust code

We use [kfmem](memory/) for detection and [coco-inc](local_coco/) for the separate COCO crop experiments. Both build offline with Cargo.

```bash
cargo build --manifest-path memory/Cargo.toml --release --locked --offline
cargo build --manifest-path local_coco/Cargo.toml --release --locked --offline

cargo test --manifest-path memory/Cargo.toml --release --locked --offline
cargo test --manifest-path local_coco/Cargo.toml --release --locked --offline
memory/target/release/kfmem info --state demo/reference/kf/main/state4.kfm
```

The last command reads our [Task 4 checkpoint](demo/reference/kf/main/state4.kfm). It should report 137 keyframes, 256 dimensions and up to 16 directions per keyframe.

### Run the full test suite

Build the Rust programs first so the Python tests can call them. Installing the [Python dependencies](requirements.txt) requires internet access. Matplotlib is only needed for the plotting test. The tests run on CPU without downloading model weights or datasets.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install matplotlib
.venv/bin/python -m unittest discover -s tests
```

## Run detection on a photo

We included [the four trained memories](demo/reference/README.md). After the setup above, download the SAM and DINOv2 weights once. The example below uses a [sample photo from scikit-image](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/chelsea.png).

```bash
.venv/bin/python pipeline/download_weights.py
mkdir -p results
curl -fL https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/chelsea.png -o results/chelsea.png
.venv/bin/python scripts/keyframe_demo.py demo/reference results/chelsea.png results/photo --device cpu --top 3
```

Open `results/photo/task1.jpg` through `results/photo/task4.jpg` to compare the top three detections after each task. Each image has a matching JSON file with all detections left after duplicate boxes were removed.

To use your own photo, replace `results/chelsea.png` with its path and choose a new output folder. If you have an NVIDIA GPU and a CUDA build of PyTorch, you can use `--device cuda`.

## Reproducing our experiments

The repository includes the code, split lists, results and four trained checkpoints. The full benchmark also needs the VOC and COCO datasets and a GPU for feature extraction. The tests and single-photo demo run without those datasets.

- [Detection benchmark](docs/reproduce.md) covers the VOC and COCO data layout, feature extraction, training and evaluation. We used the original [ORE evaluator](eval/ore_ref/) and [splits](eval/splits/ore_m_owodb/).
- [COCO crop experiments](docs/results/coco/README.md#reproduce-the-study) use a separate feature cache for label noise, review and cluster promotion.

We used DeckCraft CLI to [build the slides](presentation/build_deck.py). The optional [cloud experiments](experiments/modal_study.py) require the Modal Python package, a configured account and volumes.

## Code

| Directory | Purpose |
|---|---|
| [pipeline](pipeline/) | Build the split index, generate SAM proposals and cache DINOv2 features |
| [memory](memory/) | Rust learner, checkpoint formats, scoring and invariant tests |
| [local_coco](local_coco/) | Standalone Rust learner for the COCO crop and screening studies |
| [baselines](baselines/) | Memory adapter, comparison methods, objectness and detection |
| [eval](eval/) | ORE reference evaluator, published splits, byte accounting and run metadata |
| [experiments](experiments/) | Local runs, optional cloud jobs, ablations and tables |
| [scripts](scripts/) | Run the photo demo, prepare noisy labels and evaluate the COCO crop studies |
| [tests](tests/) | Data isolation, scoring, calibration, evaluator and submission checks |

[Baseline methods](docs/baselines.md) · [Cache format](docs/cache_format.md)
