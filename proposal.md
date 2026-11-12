# Open-World Keyframe Detection: Continual Object Detection with a Compressed Keyframe Memory

**CS 7170 Advanced Perception: Final Project Proposal**

**Group members:** Atharva Keskar, Romit Basak, *[third member]*

---

## 1. Problem and Hypothesis

Standard object detectors are trained once on a fixed set of classes. They fail in three ways when deployed in an open world:

- They label objects they have never seen as a known class, or ignore them.
- They cannot add new classes without retraining.
- When they are retrained on new classes alone, they forget the old ones (catastrophic forgetting).

Open-world object detection (OWOD) asks a detector to do three things:

1. Detect the known classes.
2. Flag objects it does not recognize as "unknown".
3. Learn new classes over time without losing the old ones.

**Hypothesis.** A gradient-free memory of compact *keyframes* over frozen, self-supervised image features can meet all three requirements:

- learn new classes incrementally with little or no forgetting;
- detect unknown objects from how poorly the memory explains them;
- use far less storage than keeping past training examples.

Each keyframe is a small probabilistic subspace (an anchor plus a few principal directions). Matched examples are stored only as low-dimensional deltas from their keyframe.

We address four questions:

- **Why memory?** It avoids catastrophic forgetting, because old knowledge is never overwritten by gradient updates.
- **What is stored?** Keyframe embeddings plus compressed deltas.
- **How is the memory initialized and updated?** It grows by a description-length criterion and is consolidated in a periodic "sleep" phase.
- **How does it affect inference?** Classification and unknown detection both use a single encoding-cost score.

## 2. Key Related Prior Work

**Open-world detection**

- **ORE** (Joseph et al., CVPR 2021) defined the OWOD task and the M-OWODB benchmark.
- **OW-DETR** (Gupta et al., CVPR 2022) introduced the S-OWODB split and attention-based pseudo-labelling of unknowns.
- **PROB** (Zohar et al., CVPR 2023) and **CAT** (Ma et al., CVPR 2023) improve objectness modelling for unknown recall.

**Class-incremental learning**

- **iCaRL** (Rebuffi et al., CVPR 2017) stores exemplars for replay.
- **Streaming LDA** (Hayes & Kanan, CVPRW 2020), **FeCAM** (Goswami et al., NeurIPS 2023) and **RanPAC** (McDonnell et al., NeurIPS 2023) keep prototypes or covariances over frozen pretrained features. They are our closest baselines.

**Foundation models**

- **SAM** (Kirillov et al., ICCV 2023) gives class-agnostic region proposals.
- **DINOv2** (Oquab et al., 2023) gives frozen self-supervised features.

**Modelling foundations**

- Mixtures of probabilistic PCA (Tipping & Bishop, 1999).
- The Minimum Description Length principle (Rissanen, 1978).
- Open-set recognition (OpenMax, Bendale & Boult, CVPR 2016).

**Prior work by the team.** The keyframe memory builds on Atharva Keskar's earlier "Keyframe Learner" project, a continual learner for image classification. This project extends it to open-world detection.

## 3. Novel Aspects

1. **Video-codec-style memory.** Inspired by I-frames and P-frames in video compression:
   - A new example either becomes a new keyframe (I-frame), if it is unlike anything stored.
   - Otherwise it is stored as a compressed delta from its nearest keyframe (P-frame).
   - Deltas are compressed with PCA into a low-dimensional "object space" (32 to 256 dimensions).
2. **Growth by description length.** Keyframes are created, split and merged only when this lowers the total encoding cost of the memory. Capacity therefore grows with the variety of the data, not its volume.
3. **One score for labels and unknowns.** The label is the class whose keyframes encode a region most cheaply (fewest bits). A region that no known keyframe encodes cheaply is reported as unknown. There is no separately trained unknown head.
4. **No gradients and no stored images.** The memory is updated without backpropagation, and past training images are never revisited. Old keyframes are frozen after consolidation, so forgetting is limited by construction.
5. **Lighting robustness study.** We test whether white-balance and log-RGB normalization of crops stabilize keyframe matching under illumination change.

## 4. Data Requirements and Sources

All data is public:

| Data | Use | Source | Approx. size |
|---|---|---|---|
| MS COCO 2017 train/val (118k / 5k images, 80 classes) | Main training and evaluation | cocodataset.org | ~20 GB |
| PASCAL VOC 2007 + 2012 | M-OWODB task splits (VOC classes in task 1) | host.robots.ox.ac.uk/pascal/VOC | ~3.6 GB |
| M-OWODB and S-OWODB split files | Standard task and class splits | ORE and OW-DETR GitHub repositories | < 10 MB |
| DINOv2 ViT-B/14 weights | Frozen feature encoder | Hugging Face `facebook/dinov2-base` | ~350 MB |
| SAM ViT-B weights | Class-agnostic proposals | Hugging Face `facebook/sam-vit-base` | ~375 MB |

**Derived data**

- SAM masks in RLE format.
- 768-d DINOv2 features (stored as f16) for ground-truth boxes, proposals and background regions.
- We estimate 5 to 15 GB for the full COCO training set.

We will hold out a calibration subset of training images for hyperparameter tuning. Test images are never used for tuning.

## 5. Computational Requirements and Resources

**Proposal generation.** SAM automatic mask generation is the dominant cost.

- It takes about 2 to 3 seconds per image on a consumer GPU.
- That is roughly 80 to 100 GPU-hours for all of COCO train, plus a few hours for the evaluation sets.

**Feature extraction.** DINOv2 ViT-B on region crops in fp16 needs about 20 to 30 GPU-hours for the full training set.

**Memory learning and inference**

- The keyframe learner is written in Rust and runs on the CPU, with multithreading.
- Learning a task takes minutes to tens of minutes on a laptop CPU.
- Baselines (1-NN, NCM, SLDA, linear heads) are trained on cached features in PyTorch and need little GPU time.

**Resources**

- Team members' laptops, at least one with an NVIDIA GPU *[model / VRAM]*, for development and the pilot study.
- Northeastern's Research Computing HPC cluster (Explorer) GPU nodes for full-scale SAM and DINOv2 extraction, split across parallel jobs.
- About 50 GB of disk for datasets, masks and features.

## 6. Products and Results That Meet Expectations

**Meeting expectations**

1. **An end-to-end pipeline:** SAM proposals, then frozen DINOv2 features, then keyframe memory. It outputs boxes with known-class labels and unknown flags.
2. **Evaluation on M-OWODB across all tasks**, with the standard metrics:
   - known-class mAP;
   - unknown recall (U-Recall);
   - Absolute Open-Set Error (A-OSE) and Wilderness Impact (WI);
   - previously-known mAP after each task, to measure forgetting.
3. **Baseline comparison on identical features and proposals:**
   - 1-nearest-neighbour (stores every example);
   - nearest class mean;
   - streaming LDA;
   - a linear head (joint training, task-by-task fine-tuning, and replay at equal memory budget).
4. **Memory-size analysis:** accuracy against stored bytes per method, and the cost of adding one new class.
5. **Ablations:**
   - one keyframe per class versus description-length growth;
   - PCA delta dimension K (32 / 64 / 256);
   - the unknown-detection threshold.
6. **Deliverables:** a final report and presentation, the released code, and a demo that runs on arbitrary images.

**Stretch goals**

- The S-OWODB benchmark.
- The lighting-normalization experiments.
- Comparison with published OWOD numbers (ORE, OW-DETR, PROB).

**Milestones**

| Date | Milestone |
|---|---|
| Nov 19 | Pilot on a VOC subset, including the memory vs. 1-NN vs. linear-head diagnostic |
| Dec 7–8 | Main M-OWODB study |
| Dec 16–17 | Final report and presentation |

We do not require state-of-the-art known-class mAP. The aim is to show whether a compact, gradient-free memory gives low forgetting and competitive unknown recall at a small fraction of the storage needed to keep past examples.
