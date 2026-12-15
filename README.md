# Open-World Keyframe Detection

**Atharva Keskar, Romit Basak, Darshan Kedari** · CS 7170 Advanced Perception · Northeastern University · December 14, 2026<br>
**Development OS** CachyOS Linux (x86-64). Evaluation also ran on Linux on Explorer and Modal.<br>
**Time travel days requested** 0. The final deadline is fixed.

Can a detector recognize familiar objects, flag unfamiliar ones and learn new classes without retaining every past example? We tested this on 80 classes introduced in four M-OWODB tasks. SAM proposes boxes. Frozen DINOv2 encodes each image crop as 768 numbers. A Rust learner represents each class with one or more local groups called keyframes. Each stores a center, directions of variation and a measure of spread.

The cheapest encoding wins. If even that encoding costs too much, the crop is unknown. The learner freezes old keyframes after each task. New classes can still win predictions on old objects.

![On the same COCO test photo the model labels the dog correctly in both tasks. The second box changes from person to frisbee after Task 3 introduces the class.](docs/detections/dog-frisbee.jpg)

The model keeps the dog label and corrects its mistake on the Frisbee. The numbers are ranking scores. See [eight test images with predictions and photo credits](docs/detections/README.md) or explore [how the memory works](docs/figures/README.md).

## Try it without the datasets

Open [the interactive demo](docs/memory_demo.html) in a browser after downloading the project. Move the query, try **Empty gap**, then select **Close call** and switch tasks. The 2D examples illustrate nearest neighbor, class means and keyframes with synthetic inputs.

Run these commands from the repository root. The first command checks the archived results with Python 3.12 alone. The Rust crate uses the standard library and builds offline. We tested Rust 1.99.1.

```bash
python3 -m unittest discover -s tests -p test_submission.py
cargo build --manifest-path memory/Cargo.toml --release --locked --offline
cargo test --manifest-path memory/Cargo.toml --release --locked --offline
memory/target/release/kfmem info --state demo/reference/kf/main/state4.kfm
```

The last command reads the included task 4 reference checkpoint. It should report 137 keyframes, K=256 and a maximum of 16 directions per keyframe.

## Run detection on a photo

Use a Linux environment with Python 3.12, venv, pip and the Rust build above. The following commands work in Bash and fish. The first setup needs internet access to install packages and download the two public model snapshots. A CPU works for the demo. For an NVIDIA GPU, install a compatible PyTorch build and use `--device cuda`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python pipeline/download_weights.py
.venv/bin/python scripts/keyframe_demo.py demo/reference /path/to/photo.jpg results/photo --device cpu --top 3
```

Replace the image path with a local RGB photo. Choose a fresh output directory on each run. The program writes annotated images `task1.jpg` through `task4.jpg` and matching JSON files with every post-NMS detection, confidence and box. It scores the same proposals at each stage. The [reference model](demo/reference/README.md) contains learned parameters for inference. Training images, cached crop features, masks and member deltas stay out of the submission.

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

Memory budgets charge two bytes per float across methods. The actual Rust checkpoints use 32-bit floats. The parameter q affects the decision to grow the memory. It does not quantize the saved model.

[All results and limitations](docs/results/README.md) · [Comparison CSV](docs/results/comparison.csv) · [Full reproduction instructions](docs/reproduce.md)

## What happens when labels are wrong?

[Darshan’s COCO study](docs/results/coco/README.md) covers noisy labels, screening and a simulated teacher that names clusters of unfamiliar objects. In the [clean rerun](docs/results/coco/clean_bytes.csv), keyframes correctly named 73.9% of the original classes’ test crops after learning all four tasks. This separate study measures classification on annotated crops. The study notes identify unreliable rows in the original promotion table.

## Code map

| Directory | Purpose |
|---|---|
| [pipeline](pipeline/) | Build the split index, generate SAM proposals and cache DINOv2 features |
| [memory](memory/) | Rust learner, checkpoint formats, scoring and invariant tests |
| [local_coco](local_coco/) | Standalone Rust learner for the COCO crop and screening studies |
| [baselines](baselines/) | Memory adapter, comparison methods, objectness and detection |
| [eval](eval/) | ORE reference evaluator, published splits, byte accounting and run metadata |
| [experiments](experiments/) | Local runs, optional cloud jobs, ablations and tables |
| [tests](tests/) | Data isolation, scoring, calibration, evaluator and submission checks |

[Memory design](docs/memory.md) · [Baseline methods](docs/baselines.md) · [Cache format](docs/cache_format.md) · [Evaluation protocol](docs/eval_protocol.md)
