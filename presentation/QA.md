# Questions to expect

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 15, 2026

Short answers for the 2–3 minutes of questions. Each one is true according to the file named in brackets. Paths are relative to the repository root.

**Why is known-class mAP so low (8.6 against 25 to 32)?**
The memory labels fixed SAM boxes using frozen DINOv2 features. Joint training on these inputs also reaches only 11.33 mAP50. We would need controlled changes to the boxes and encoder to isolate their effects. [docs/results/README.md]

**What is new compared with mixtures of PPCA, HDDA, streaming LDA or prototype methods?**
Each keyframe is a probabilistic PCA model, and the class-specific subspaces are related to HDDA. What is new is the combination: one cost in bits gives the label, the unknown decision and the rule for adding keyframes, keyframes are frozen after each stage, there are no gradient updates and no stored examples, and we tested it on the full M-OWODB benchmark. [docs/memory.md]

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
q is the bits charged per stored number, and 16 matches the 2-byte storage count. In the seed-0 sweep larger K helped (K=32: 6.14, K=64: 6.80, K=256: 8.58). K=768 also uses q=4 and was run after the main study, so its gain cannot be attributed to either setting. [docs/results/README.md]

**Does the description-length growth rule actually help?**
Only a little in our runs: one keyframe per class reached 8.37 mAP50 against 8.58 with the growth rule (one seed). It does keep the memory small. [docs/results/README.md]

**Is the storage comparison fair?**
Every method is charged 2 bytes per floating-point value, the projection is included, and SAM and DINOv2 are excluded for all. The saved float32 file is 3.2 MB, and 28 MB with the optional per-crop codes. [docs/results/README.md]

**Why does slide 7 say 1.58 MB while slide 10 shows 3.165 MB and 1.404 MB?**
The first number is a common budget for comparing methods. The other two are average file sizes before and after packing the K=256 centers and directions. The projection and variances retain full precision. On known calibration crops, 0.57% of top labels changed. Runtime memory and full-test detection AP after export remain unverified. [docs/results/int8_calibration.csv]

**Would reviewing 10,000 random rows work as well?**
We did not run a random-review control. The result shows recovery after a simulated reviewer corrected the selected labels and we rebuilt the learner. We cannot quantify the advantage of the selection rule over random selection. [docs/results/coco/review_local.md]

**Did the label-noise study use the same memory?**
No. It used the earlier memory on COCO crops, with its own class order and a background class, and it measures classification. When background competes, LDA is much better (62.0 against 43.6). [docs/results/coco/README.md, docs/results/coco/promote_local.md]

**What would you do next?**
Per-class score offsets fitted on calibration boxes are implemented. In one run they raised stage-4 mAP50 from 8.58 to 9.51 and cut the AP lost from 0.73 to 0.20, but that is a single run and is not replicated. [docs/memory.md, docs/results/all_full_runs.csv, runs 20261129-033438 and 20261130-040315]
