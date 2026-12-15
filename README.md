# Open-World Keyframe Detection

**CS 7170 Advanced Perception** · Northeastern University · Fall 2026

| Final project | Details |
|---|---|
| Team members | Atharva Keskar, Romit Basak, Darshan Kedari |
| Date | December 15, 2026 |
| Operating system | CachyOS Linux (x86-64). We also ran evaluations on Linux on Explorer and Modal. |
| Time travel days | 0 requested. The final project has a fixed deadline. |

[Compile and test](#compile-and-test) · [Run the detector](#run-detection-on-a-photo) · [Results](docs/results/README.md) · [PowerPoint](presentation/Open-World-Keyframe-Detection.pptx)

## Project overview

Can a detector recognize familiar objects, flag unfamiliar ones and learn new classes without retaining every past example? We tested this on 80 classes introduced in four M-OWODB tasks. SAM proposes boxes. Frozen DINOv2 encodes each image crop as 768 numbers. A Rust learner represents each class with one or more local groups called keyframes. Each stores a center, directions of variation and a measure of spread.

The cheapest encoding wins. If even that encoding costs too much, the crop is unknown. The learner freezes old keyframes after each task. New classes can still win predictions on old objects.

![On the same COCO test photo the model labels the dog correctly in both tasks. The second box changes from person to frisbee after Task 3 introduces the class.](docs/detections/dog-frisbee.jpg)

The model keeps the dog label and corrects its mistake on the Frisbee. The numbers are ranking scores. See [eight test images with predictions and photo credits](docs/detections/README.md) or explore [how the memory works](docs/figures/README.md).

## Compile and test

Open [the interactive demo](docs/memory_demo.html) in a browser after downloading the project. Move the query, try **Empty gap**, then select **Close call** and switch tasks. The 2D examples illustrate nearest neighbor, class means and keyframes with synthetic inputs.

Run the commands below from the repository root in Bash or fish. We tested Python 3.12.15 and Rust 1.99.1 with Cargo. Both Rust programs build offline with the standard library. The checks below need no GPU, model downloads or training data.

The [memory manifest](memory/Cargo.toml), [COCO manifest](local_coco/Cargo.toml), [Python requirements](requirements.txt), [submission tests](tests/test_submission.py) and [trained checkpoints](demo/reference/kf/main/) are included. All commands use paths relative to the submission root. The commands create the virtual environment, build directories and demo outputs locally.

### Compile both Rust programs

```bash
cargo build --manifest-path memory/Cargo.toml --release --locked --offline
cargo build --manifest-path local_coco/Cargo.toml --release --locked --offline
```

The build produces `memory/target/release/kfmem` for detection and `local_coco/target/release/coco-inc` for the separate COCO crop study.

### Check the submitted results and run the memory

```bash
python3 -m unittest discover -s tests -p test_submission.py
cargo test --manifest-path memory/Cargo.toml --release --locked --offline
cargo test --manifest-path local_coco/Cargo.toml --release --locked --offline
memory/target/release/kfmem info --state demo/reference/kf/main/state4.kfm
```

The Python check verifies the archived results and checkpoints using only the standard library. The final command reads the supplied Task 4 memory. Expect 137 keyframes, 256 dimensions and up to 16 directions per keyframe.

### Install Python dependencies and run all tests

Use Python 3.12 with `venv` and `pip`. Package installation requires internet access. Matplotlib enables the optional chart test.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install matplotlib
.venv/bin/python -m unittest discover -s tests
```

## Run detection on a photo

After the build and Python setup above, download the pretrained SAM and DINOv2 weights once. The [reference model guide](demo/reference/README.md) describes the included files. The commands download the weights to `datasets/ore_explorer/weights/` by default and a [public sample photo](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/chelsea.png) to `results/` using curl. You can run this example on a CPU without the COCO or VOC datasets.

```bash
.venv/bin/python pipeline/download_weights.py
mkdir -p results
curl -fL https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/chelsea.png -o results/chelsea.png
.venv/bin/python scripts/keyframe_demo.py demo/reference results/chelsea.png results/photo --device cpu --top 3
```

To try another photo, pass its path instead of `results/chelsea.png` to the demo. Use a new output directory for each run. For an NVIDIA GPU with a CUDA-enabled PyTorch build, replace `--device cpu` with `--device cuda`.

Open the generated images `results/photo/task1.jpg` through `results/photo/task4.jpg` to compare the three highest-ranked detections after each task. The matching JSON files contain all detections after duplicate suppression, including labels, ranking scores and box coordinates.

### Reproduce the experiments

- [Full detection benchmark](docs/reproduce.md) covers the VOC and COCO data layout, feature extraction, training, evaluation and ablations.
- [COCO crop study](docs/results/coco/README.md#reproduce-the-study) explains how to run label noise, screening and cluster promotion with the separate crop cache.

The training images, masks and feature caches are external to the submission.

## Results on the full benchmark

The study uses **389,421 labeled training boxes**, 3,978 calibration images and **9,119 unique test images**. The shared test cache contains 763,155 proposals. Results below use the same ranking weight (α = 0.5) and a cutoff calibrated to accept 95% of known calibration boxes. Loss is the decrease in AP on the original 20 classes from task 1 to task 4. Lower loss is better.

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

The reference lost fewer AP points than matched replay. The exploratory memory used 98.4% fewer inference bytes than 1-NN. Streaming LDA came within 0.22 mAP50 points while using substantially less storage than the exploratory memory. Single-seed baselines limit the conclusions we can draw from small gaps.

Memory budgets charge two bytes per float across methods. The actual Rust checkpoints use 32-bit floats. The parameter q affects the decision to grow the memory. A [separate INT8 export experiment](docs/results/int8_calibration.csv) measured actual file sizes and label changes on known calibration crops. It reduced the mean K=256 checkpoint from 3.165 MB to 1.404 MB and K=768 from 19.135 MB to 4.838 MB. These files expand to FP32 for scoring. Full-test mAP50 after packing remains unmeasured.

[All results and limitations](docs/results/README.md) · [Comparison CSV](docs/results/comparison.csv) · [Full reproduction instructions](docs/reproduce.md)

## What happens when labels are wrong?

[Darshan’s COCO study](docs/results/coco/README.md) covers noisy labels, screening and a simulated teacher that names clusters of unfamiliar objects. In the [clean rerun](docs/results/coco/clean_bytes.csv), keyframes correctly named 73.9% of the original classes’ test crops after learning all four tasks. This separate study measures classification on annotated crops. Rerunning the crop sweeps requires a separate COCO feature cache that is excluded from the submission. Naming 80 clusters per task instead of 20 raised all-class accuracy from 59.3% to 62.0% (clean labels: 65.8%). In the [label review study](docs/results/coco/review_local.md), reviewing the 10,000 training crops the memory found most suspicious fixed 3,945 of the wrong labels and recovered most of the loss from 20% label noise. The simulated reviewer corrected a copy of the training labels. We then trained a fresh memory on that copy.

## Code map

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

[Memory design](docs/memory.md) · [Baseline methods](docs/baselines.md) · [Cache format](docs/cache_format.md) · [Evaluation protocol](docs/eval_protocol.md)
