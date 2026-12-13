# Open-World Keyframe Detection

**Atharva Keskar, Romit Basak, Darshan Kedari** · CS 7170 Advanced Perception · Northeastern University · December 13, 2026

Can a detector learn new classes, flag unfamiliar objects and still recognize old classes without keeping every training example? We test this across four tasks and 80 classes with a compressed memory written in Rust.

## How it works

1. SAM proposes boxes. Frozen DINOv2 turns each crop into a 768-dimensional feature. Every method uses the same cached proposals and features.
2. The memory represents each class with one or more keyframes. Each stores an anchor and a few directions of variation. A new keyframe must reduce the total cost of encoding the examples.
3. After each task, the learner consolidates and freezes its keyframes. It can discard individual examples without changing predictions.
4. At inference, the class that encodes a crop in the fewest bits wins. If even the best match exceeds a calibrated threshold, the detector labels it **unknown**.

## Results

We evaluated all **9,119 unique M-OWODB test images** with a **subset of the training and calibration data**. The exploratory memory used **94.6% less inference storage than 1-NN** and scored 0.92 points higher on known-class mAP50 after task 4.

| Method | mAP50 ↑ | Inference memory ↓ | Task 1 AP loss ↓ |
|---|---:|---:|---:|
| Keyframes · K=256, q=16 (reference) | 7.65 | 1.03 MB | 0.09 |
| Keyframes · K=768, q=4 (exploratory) | 10.08 | 2.08 MB | 0.59 |
| 1-nearest neighbour | 9.16 | 38.19 MB | 0.85 |
| Streaming LDA | 10.06 | 1.30 MB | 1.28 |
| Joint linear head | 10.46 | 38.31 MB | −0.02 |

AP loss measures the change on the first 20 classes from task 1 to task 4. Memory uses the same two-byte accounting per float for every method and excludes shared models. [All six baselines, unknown recall, actual checkpoint sizes and limitations](docs/full_test.md)

## Run the project

With Rust and Cargo installed, the memory tests run without datasets or a GPU.

```bash
cargo test --manifest-path memory/Cargo.toml --release --locked
```

For data preparation, evaluation and the image demo, follow the [reproduction guide](docs/local_study.md). Datasets, model weights and feature caches stay outside Git.

[Memory design](docs/memory.md) · [Evaluation protocol](docs/eval_protocol.md) · [Earlier experiments and original README](README_OLD.md)
