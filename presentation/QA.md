# Questions to expect

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 15, 2026

Short answers for the 2–3 minutes of questions. Each one is true according to the file named in brackets. Paths are relative to the repository root.

**Why is known-class mAP so low (8.6 against 25 to 32)?**
The memory labels fixed SAM boxes using frozen DINOv2 features. Joint training on these inputs also reaches only 11.33 mAP50. We would need controlled changes to the boxes and encoder to isolate their effects. [docs/results/README.md]

**What is new compared with SIMCA, mixtures of PPCA, HDDA, FeCAM or streaming LDA?**
The parts are known. SIMCA already used class-wise PCA with a residual cutoff for outliers, each keyframe is a probabilistic PCA model, and FeCAM keeps per-class covariances on frozen features. What we add is the combination: one cost in bits gives the label, the unknown decision and the rule for adding keyframes, with keyframes frozen after each stage, evaluated on all four M-OWODB stages with ORE's evaluator. Avoiding gradients and stored examples is not new, since class means and streaming LDA do that too. [docs/memory.md]

**Isn't low forgetting just low plasticity?**
Partly, yes. On the classes added in stage 4 the memory reaches 2.55 mAP50, below class means (3.67) and streaming LDA (4.47), and over all 60 earlier classes at stage 4 it scores 10.55, level with class means (10.60) and below LDA (12.19). Its edge is on the first 20 classes. [docs/results/comparison.csv]

**You say no gradients, but the objectness ranker is a logistic regression.**
The memory makes no gradient updates. The objectness ranker is a small class-agnostic logistic regression fitted once on stage 1 proposals, then frozen, and every method uses the same one. [baselines/objectness.py, docs/eval_protocol.md]

**The baselines ran once, with an earlier script. Is the comparison fair?**
They used the same training shards, test list, cutoff rule and evaluator. Only keyframes and replay have three runs, so we do not claim small mAP gaps. The AP-loss gap against replay (0.78 against 12.23) is far larger than the run-to-run spread we saw (standard deviation at most 0.10 mAP50). [docs/results/README.md]

**Replay with 5 or 20 MB reaches 9.05 or 9.99 mAP50. Doesn't a bigger buffer beat you?**
On overall mAP50, yes. At 20 MB, about 12 times our budget, replay still loses 2.99 AP on the first 20 classes against our 0.78, and it has to keep stored features. [docs/results/README.md]

**Streaming LDA has higher mAP (10.26) with less memory (1.30 MB). Why not use it?**
On mAP, it is better. Our memory lost less AP on the first 20 classes (0.78 against 2.52). LDA and the other baselines were run once, so small gaps are uncertain. [docs/results/README.md]

**Nearest class mean reaches 8.87 with 0.12 MB. Doesn't that beat you?**
On mAP, yes. It keeps less of the first 20 classes' AP after stage 4 (16.45 against 19.75). [docs/results/comparison.csv]

**If keyframes are frozen, why is there any forgetting?**
Frozen keyframes stay byte-identical, and a test checks this. Predictions can still change, because new classes compete for the same boxes (the monitor that becomes a keyboard). This illustrates one way AP can fall even when stored keyframes stay fixed. [docs/memory.md, memory/src/tests.rs]

**Is "smallest AP drop" fair when you start lower?**
A lower start can make the drop smaller. On the original classes, K=256 started at 20.54 and finished at 19.75. Replay started at 23.72 and finished at 11.49. Joint training finished highest at 22.26. [docs/results/comparison.csv]

**How precise are the unknown predictions?**
Unknown AP50 summarizes precision across recall levels. It is 1.9, 1.7 and 0.4 for K=256 at stages 1 to 3. Background and duplicate boxes are also labeled unknown. [docs/results/README.md]

**Is the higher unknown recall the memory's doing?**
The wider memory reached 16.97% unknown recall in stage 1. The joint linear head reached 15.29% on the same boxes. Both use SAM, so these figures cannot isolate its contribution. [docs/results/comparison.csv]

**DINOv2 may have seen the unknown classes during pretraining. Isn't that a leak?**
Possibly. It applies equally to every method on the same pipeline, so the internal comparison is fair, but the published comparison is not a clean open-world number. [docs/eval_protocol.md]

**How was the cutoff chosen without test data?**
It accepts 95% of known objects on 3,978 calibration images that are used for neither training nor testing. The same rule and the same ranking weight apply to every method. [docs/eval_protocol.md, docs/baselines.md]

**What exactly are the bits?**
The negative log2-likelihood of the 256 numbers under the keyframe's Gaussian, plus the bits to say which keyframe of the class is used, plus a shared charge for the part the 768-to-256 projection drops. They compare keyframes with each other. They are not a file size. [memory/src/lib.rs]

**Why q=16 and K=256? And what is K=768?**
q is the bits charged per stored number, and 16 matches the 2-byte storage count. In the seed-0 sweep (single run, not the 3-run means on the slides) larger K helped (K=32: 6.14, K=64: 6.80, K=256: 8.58). K=768 also uses q=4 and was run after the main study, so its gain cannot be attributed to either setting. [docs/results/README.md]

**Does the description-length growth rule actually help?**
Only a little in our runs: one keyframe per class reached 8.37 mAP50 against 8.58 with the growth rule (one seed). It does keep the memory small. [docs/results/README.md]

**Is the storage comparison fair?**
Every method is charged 2 bytes per floating-point value, the projection is included, and SAM and DINOv2 are excluded for all. The saved float32 file is 3.2 MB, and 28 MB with the optional per-crop codes. [docs/results/README.md]

**Would INT8 preserve detection quality?**
We have no full-test detection result for INT8. The submitted checkpoints use FP32. Slide 7 applies a common two-byte budget to floating-point values for comparison. [eval/bytes.py, docs/results/comparison.csv]

**Would reviewing 10,000 random rows work as well?**
We did not run a random-review control. The result shows recovery after a simulated reviewer corrected the selected labels and we rebuilt the learner. We cannot quantify the advantage of the selection rule over random selection. [docs/results/coco/review_local.md]

**Did the label-noise study use the same memory?**
No. It used the earlier memory on COCO crops, with its own class order and a background class, and it measures classification. When background competes, LDA is much better (62.0 against 43.6). [docs/results/coco/README.md, docs/results/coco/promote_local.md]

**What would you do next?**
Per-class score offsets fitted on calibration boxes are implemented. In one seed-0 run (single run, not the 3-run means on the slides) they raised stage-4 mAP50 from 8.58 to 9.51 and cut the AP lost from 0.73 to 0.20, but that is a single run and is not replicated. [docs/memory.md, docs/results/all_full_runs.csv, runs 20261129-033438 and 20261130-040315]
