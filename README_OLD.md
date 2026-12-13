# keyframe

A self-growing learner whose memory works like a video codec. Concepts are stored as keyframes and experiences as deltas against them. It grows on surprise, consolidates in sleep, and grades itself in bits.

The [memory storage and open-world detection study](docs/memory-study.md) gives measured checkpoint sizes, episode reconstruction and retrieval results, detector pilots, and commands to reproduce them.

## CS 7170 project: open-world keyframe detection

The repo is also the team's CS 7170 Advanced Perception final project (Atharva Keskar, Romit Basak, Darshan Kedari): the keyframe memory as the recognition part of an open-world object detector, on M-OWODB. Where we stand and what is left: [PROGRESS.md](PROGRESS.md). Scope and rules: [CLAUDE.md](CLAUDE.md) and `proposal.docx`.

**Local study, December 13.** The four-task [pilot and reproduction guide](docs/local_study.md) covers the keyframe memory, all six baselines, storage, class updates and ablations on a subset of the ORE lists. See the [report](output/pdf/keyframe.pdf). Full M-OWODB evaluation is outstanding. The older learner results below use a separate protocol.

The study code was in `owod/` until 2026-11-30 and now sits at the root:

| folder | what |
|---|---|
| `pipeline/` | SAM ViT-B proposals and DINOv2 ViT-B/14 features into one shared, sharded cache ([docs/cache_format.md](docs/cache_format.md)) |
| `memory/` | Rust keyframe memory for the benchmark, binary `kfmem` ([docs/memory.md](docs/memory.md)), adapted from `src/manifold.rs` |
| `baselines/` | NCM, streaming LDA, 1-NN, linear heads, objectness ranking, the shared detection rule ([docs/baselines.md](docs/baselines.md)) |
| `eval/` | ORE's evaluator wrapped (known mAP, U-Recall, A-OSE, WI), byte counting, M-OWODB split files, published numbers ([docs/eval_protocol.md](docs/eval_protocol.md)) |
| `experiments/` | config picking and summary tables |
| `scripts/slurm/`, `scripts/teammates/` | Explorer cluster jobs and teammate extraction bundles ([docs/runbook.md](docs/runbook.md)) |
| `tests/` | Python tests: `.venv/bin/python -m unittest discover -s tests` (Rust: `cd memory && cargo test --release`) |
| `scripts/*.py`, `src/manifold.rs` | the earlier single-machine pilots on COCO val2017 and VOC 2007 ([COCO.md](COCO.md), [docs/memory-study.md](docs/memory-study.md)) |

Sync only the study folders to the cluster, never `./` from the root (see the runbook).

## Status at a glance (2026-11-06)

All numbers are exam or verdict results from settings fixed in advance, on unseen data or never-seen seeds. Negative results are kept. Details per stage are below.

| track | best result so far | honest limit |
|---|---|---|
| Continual recognition (fonts + espeak) | no forgetting; 1 keyframe per 20-50 inputs; co-occurrence with 20 names ≈ full labels | pictures trail store-everything 1-NN by about 4 points (about 1 with the episodic fallback) |
| Real handwriting (EMNIST) | 82.3 letters / 78.9 digits (encoder trained on letters only) | 1-NN 84.8 / 78.8; published i.i.d. CNNs about 95% |
| Real voices (Speech Commands) | episodic fallback +12 points on raw audio | a synthetic-speech ear does not transfer to real voices |
| Memory pruning | none of boundary / coverage / error stores beats a random sample | episodic gains need most of replay |
| Pixel-world learner | finds itself (92-94%; 94% subpixel with perception v2), kinds by behavior, "moves unless blocked" physics, fair-test planning wins (L5c 62-71% vs greedy 55%), spoken words grounded (all 4 bound), box instructions 32-37% | 2D toy world; perception and object choice remain the bottleneck; curiosity policies never beat random at discovering kinds |
| ARC-AGI-1 | 15.2% evaluation (0.2% at the start; 12.0% in v2) with an MDL-ranked object DSL plus 10 op families and 3 variants picked from training failures; a learned prior halves search nodes | most new solves are on the training folds the ops were picked from (dev fold +2); library learning still finds nothing worth compressing; far from frontier systems |
| Claude teacher (Haiku, medium effort) | free English from Haiku grounded from text; after one Opus-revised lesson, "me" instructions 84-94% (from 42-46%), box at parity with scripted words | first lessons failed the pre-registered bar; text tokens, not speech |
| Concepts across scripts and languages | never-shown pairings (७ → "seven") 82% vs 10% chance, via transitive co-occurrence | per-form names given; few Devanagari fonts |
| New physics, found alone (L8 momentum world) | learns "a pushed block slides until something stops it" from its own observations: 86-88% of held-out slides predicted (L4: 0%); planning with it 84-85% vs unchanged L4 model 79-81% vs greedy 77-78% (paired wins) | the "no harm in the old world" check failed by 0.1 point (-2.1 vs a 2-point limit); two momentum-only planner settings were needed on dev |
| COCO open-world detection ([COCO.md](COCO.md)) | 4-task class-incremental: 73.9 on task-1 objects after T4 with 5.16 MB (SLDA 63.3, replay 43-45, joint 79.6); SAM + memory AP50 19.8; U-recall 25.7% | COCO val2017 only, one seed, own task split; objectness caps known AP; A-OSE high |
| VOC 2007 pilot ([docs/memory-study.md](docs/memory-study.md)) | crops 20-way: memory 81.3 at 5.7 MB vs linear 85.3, SLDA 81.4, 1-NN 79.3 (177 MB); SAM detection AP50 20.7, 28.7 with an objectness ranker | first 1,000 test images, one seed |
| M-OWODB task 1 ([PROGRESS.md](PROGRESS.md)) | baselines with objectness ranking: known mAP50 12.1-13.9 (3.9-5.7 without) | baselines only so far; memory not yet run on the benchmark; 2,000 test images, one seed |
| Things overturned by later tests | L5's first "win" (goal-selection bias) | caught by the fair re-test |

## Data

- Fonts come from the system fonts plus 299 open-licensed Fontsource families: sans, serif, display, handwriting and mono. Fetch them with `python3 -I scripts/fetch_fonts.py`, which writes to `fonts/` (58 MB). That gives 244 font groups: 122 train, 61 val, 61 exam. Stages 1-7 used only the 12 system groups, so their numbers are not comparable with stage 8 onward.
- Audio is espeak-ng: 8 accents x 38 speakers, with whole speakers held out.
- Reproducibility fix (found overnight): espeak-ng's breathy voices (f2, f3, f5, Alicia, ...) got a different noise seed from run to run under parallel load. About 9% of clips (728 of 7,904 letters) changed between runs; run one at a time, they did not. Synthesis is now cached once per (voice, text) in `datasets/espeak/` (254 MB, not in git), and every run reads identical audio. Audio results from before this fix carry this small extra run-to-run noise. It is included in their seed spread, but they are not bit-reproducible.
- Benchmark downloads go in `datasets/`, which is not in git. Sources:
  - EMNIST: `https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip` (562 MB) into `datasets/emnist/`.
  - Speech Commands v2: `http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz` (2.4 GB) into `datasets/speech_commands/`.
  - ARC-AGI: `https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.zip` into `datasets/arc/`.
  - COCO val2017: `http://images.cocodataset.org/zips/val2017.zip` and `http://images.cocodataset.org/annotations/annotations_trainval2017.zip` into `datasets/coco/` (see [COCO.md](COCO.md)).
  - PASCAL VOC 2007 (local pilot): `VOCtrainval_06-Nov-2007.tar` and `VOCtest_06-Nov-2007.tar` (pjreddie.com mirror) into `datasets/voc/`, then `python3 scripts/voc_to_coco.py`.
  - Full M-OWODB data lives on Explorer under `$KF_ROOT/data/` ([docs/runbook.md](docs/runbook.md)).

## Run

The build needs `nvcc` on PATH for candle's CUDA kernels. `.cargo/config.toml` sets `CUDA_ROOT` and the compute capability. In fish, run `fish_add_path /opt/cuda/bin`; zsh and bash login shells pick it up from `/etc/profile.d/cuda.sh`.

```
cargo test --release
cargo run --release -- [enc] (N | val | sweep)   # see src/main.rs header
```

## Stage 1 (done): Grade 0

Letters are taught first, then digits. Glyphs are rendered from the system fonts. Exams use font families the model never saw in training.

- Expansion: fixed random sparse projection to 8192 units, top 256 kept (fruit fly mushroom body).
- Memory: keyframes store per-unit firing probability. If an input is close and its label matches, it updates a keyframe (a P-frame). If it is far or its label is wrong, it spawns a new keyframe (an I-frame).
- Rate: the bits needed to code each input against its nearest keyframe.
- Baseline: an MLP (784-256-36) trained by backprop, 15 epochs per grade, no replay.

| Exam (unseen fonts) | Keyframe after letters | Keyframe after digits | MLP after letters | MLP after digits |
|---|---|---|---|---|
| letters | 91.2% | 85.8% | 87.1% | 15.6% |
| digits | n/a | 94.5% | n/a | 93.3% |

Bits per item fell from 1450 to 854 during letters (raw cost: 1638). The MLP lost almost all of its letters. Most of the keyframe model's letter drop is look-alikes rather than forgetting: O->0, G->6, S->5, B->8 and Q->0 account for about 135 of the roughly 158 extra errors.

## Stage 2 (done): audio and picture-to-sound matching

espeak-ng speaks every symbol in 8 accents and 38 speakers. Each clip becomes a 32x24 log-mel image, and the audio model runs its own expansion and keyframes. Exams hold out 10 whole speakers.

| Exam (unseen speakers) | Keyframe after letters | Keyframe after digits | MLP after letters | MLP after digits |
|---|---|---|---|---|
| audio letters | 88.6% | 86.4% | 89.9% | 7.4% |
| audio digits | n/a | 96.0% | n/a | 98.4% |

Picture-to-sound matching works like this. Take an unseen-font picture and pick its sound from one unseen-speaker clip per known symbol. The model gets it right 80.7% of the time with 26 choices, and 79.0% with 36. Chance is 3.8% and 2.8%.

Audio confusions are sound-alikes such as G/D, M/N, A/E and Z/V.

## Stage 3 (done): MDL sleep

Run it with `cargo run --release -- 3` (3 seeds, about 2.5 minutes).

- Every input is kept as its sparse code in a replay buffer, the hippocampus in this design.
- The exact description length is model bits plus data bits. Model bits cost about 19 bits per stored unit. Data bits are the Bernoulli code of every replayed input against its best keyframe, plus a label correction when that keyframe is wrong.
- Sleep merges same-label keyframes greedily, wherever the merge lowers bits. It then re-fits each keyframe to the inputs it codes, twice. It recomputes the exact bits, and rolls everything back if they did not fall.
- Recognition and coding use the keyframe that codes the input in the fewest bits, not the one with the highest cosine. Cosine let sharp one-example keyframes steal inputs from consolidated ones.
- Coding probabilities are smoothed toward the base rate by one pseudo-input, as in adaptive arithmetic coders. Without this, a keyframe built from one example is overconfident, and new knowledge only became usable after sleep (digits 38.9% before sleep).

End state after both grades, mean of 3 seeds:

| Exam (unseen) | Stage 2 (cosine, no real sleep) | Stage 3 (bits, MDL sleep) | MLP |
|---|---|---|---|
| image letters | 86.1% | 84.5% | 12.9% |
| image digits | 93.2% | 90.6% | 93.7% |
| audio letters | 86.4% | 79.5% | 8.9% |
| audio digits | 96.0% | 94.6% | 98.3% |
| picture to sound | 79.0% | 71.6% | n/a |
| keyframes (image / audio) | 797 / 963 | 98 / 56 | n/a |

Memory shrinks by 8-17x, and accuracy drops by 1.4-7 points. That is a rate-distortion trade-off, and `q_bits` is its lambda. Seeds vary by 2 points or less on every metric.

Letters still lose 6-10 points when digits arrive. Nothing is overwritten. Instead, new digit keyframes win the competition for look-alikes (G->6, U->0, D->0).

Caveat: every setting was chosen by watching the exam sets. The next stage needs a validation split carved from the training fonts and speakers, so that tuning stops leaking into the exams.

## Stage 4 (done): honest numbers and real baselines

- Splits are by whole group (font family or speaker): train, val (tuning only), exam (reporting only). `cargo run --release -- sweep` tunes on val, training on train. `cargo run --release -- 3` reports exam results, training on train plus val.
- There were two sweep rounds (27 configs, then 12), each with 2 seeds. The val score barely moves (90.9-93.9%). The chosen setting is interior: `prior_strength` 1, `vigilance` 0.65, `q_bits` 12. More compression (higher `q_bits`, up to 12) gave both fewer keyframes and better accuracy.
- Baselines see the same lessons in the same order: class mean (NCM) on raw input; NCM on the same sparse code; 1-NN over every raw training input; and 1-NN on a random subset the size of the keyframe memory.

End state after both grades, mean of 3 seeds, exams on unseen fonts and speakers:

| Exam | Keyframe | NCM raw | NCM sparse code | 1-NN raw (all inputs) | 1-NN, keyframe budget | MLP |
|---|---|---|---|---|---|---|
| image letters | 83.6 | 80.5 | 79.6 | **93.2** | 54.2 | 12.9 |
| image digits | 91.6 | 92.0 | 89.4 | **97.5** | 51.0 | 93.7 |
| audio letters | 80.1 | 78.7 | 78.0 | **90.7** | 36.0 | 9.0 |
| audio digits | 92.1 | 89.5 | 90.8 | **97.4** | 56.5 | 98.3 |
| stored prototypes or inputs (image / audio) | 91 / 47 | 36 / 36 | 36 / 36 | 4140 / 8064 | 91 / 47 | n/a |

What this says:

- The "never forgets" result comes from being non-parametric, not from this design. NCM and 1-NN don't forget either. Only the backprop MLP does.
- The keyframe model sits on a rate-accuracy curve. It beats class means by about 2 points with 1.3-2.5x more prototypes. It crushes 1-NN at the same memory budget, but loses to 1-NN with unlimited memory by about 8 points.
- The curve is capped by the representation. Raw pixels, log-mel features and a fixed random expansion decide what "similar" means. The fly expansion does not help here: NCM on the sparse code is no better than NCM on raw input.
- A literature check found every piece has prior work: FlyHash and FlyModel, Fuzzy ARTMAP (vigilance, grow on mismatch), Bernoulli naive Bayes (fewest-bits classifier), and Krimp/SLIM-style MDL merging. The combination may be new, especially sleep gated by exact total MDL with rollback. That would need a deeper search before any claim.

## Stage 5 (done): learned encoder (GPU)

- Each modality gets its own small CNN (3 conv layers, then a 128-d unit vector), in candle on CUDA. It is trained with a supervised contrastive loss (SupCon) on augmented views. Images get shift, scale, rotation and stroke thickening or thinning. Audio gets tempo, pitch shift, gain and masking. Training is 1500 steps, about 20 s per encoder.
- The encoder trains on grade-0 letters only, then freezes. Digits are a pure transfer test: the encoder never sees one.
- The keyframe memory and every baseline then run on the embeddings. Nothing was re-tuned. The val split was near its ceiling (97-99%), so a sweep could not separate settings, and the stage-4 config was kept. The exam was run once: `cargo run --release -- enc 3`.

End state, exams on unseen fonts and speakers, mean of 3 seeds:

| Exam | Keyframe, raw (stage 4) | **Keyframe, encoder** | NCM on embedding | 1-NN on embedding | 1-NN raw (stage 4 target) |
|---|---|---|---|---|---|
| image letters | 83.6 | **96.5** | 96.6 | 96.1 | 93.2 |
| image digits (never seen by encoder) | 91.6 | **93.5** | 90.5 | 95.6 | 97.5 |
| audio letters | 80.1 | **95.8** | 96.3 | 96.3 | 90.7 |
| audio digits (never seen by encoder) | 92.1 | **96.9** | 89.8 | 96.7 | 97.4 |
| picture to sound | 71.1 | **93.6** | n/a | n/a | n/a |
| stored prototypes or inputs (image / audio) | 91 / 47 | **36 / 39** | 36 / 36 | 4140 / 8064 | 4140 / 8064 |

- The target was raw 1-NN. The keyframe model now beats it on average (95.7 vs 94.7) using about 1 keyframe per symbol, against 4,000-8,000 stored inputs. It does not win everywhere. Image digits are 4 points short, and audio digits are within 0.5.
- On new symbols, sleep now helps: image digits go from 88.5 to 93.5 and audio digits from 89.6 to 96.9, against NCM's 90.5 and 89.8. Merging into compact keyframes generalizes better than plain class means.
- The top remaining image error is 0 -> O (47 of the errors). That is often genuinely ambiguous across fonts.
- Even the MLP forgets less on good features (34% of letters retained, against 13% on raw), but it still forgets.
- Caveat: the encoder is trained with labels (supervised contrastive), and the labels come from the teacher. A fully self-supervised encoder (SimCLR-style, no labels) is the stricter test.

## Stage 6 (done): self-supervised encoder, no labels

- SimCLR (NT-Xent): the only positive is the other augmented view of the same sample. In code, this is the same contrastive loss with every sample as its own class. Labels never reach the encoder. The memory still gets the teacher's labels.
- Val chose no projection head over a head: 93.7 vs 89.1. That is also the same architecture as SupCon. The exam was run once: `cargo run --release -- enc ssl nohead 3`.

End state, exams on unseen fonts and speakers, mean of 3 seeds:

| Exam | Raw input | **SimCLR (no labels)** | SupCon (teacher labels) | 1-NN raw |
|---|---|---|---|---|
| image letters | 83.6 | 87.0 | 96.5 | 93.2 |
| image digits | 91.6 | 93.8 | 93.5 | 97.5 |
| audio letters | 80.1 | 78.4 | 95.8 | 90.7 |
| audio digits | 92.1 | 85.2 | 96.9 | 97.4 |
| picture to sound | 71.1 | 72.0 | 93.6 | n/a |
| keyframes (image / audio) | 91 / 47 | 68 / 149 | 36 / 39 | n/a |

- Without labels, the encoder learns only what the augmentations teach. It learns robustness to shift, scale, stroke and tempo, but not "Cantarell's A is Fira's A" or "this speaker's B is that speaker's B". Images gain a little over raw. Audio gets worse than raw.
- Teacher labels are what bind different fonts and speakers into one concept. That supports the design: the teacher is essential, not optional.
- The val split misled. It showed about 98% for SimCLR images, but the exam gave 87%. With only 3 font families, val fonts sit too close to train fonts. Val can still rank coarse choices, but its absolute numbers do not transfer.

## Stage 7 (done): co-occurrence learning (no symbol names)

- The world shows a picture and a sound of the same symbol together. The learner never sees which symbol: labels are used only by the world to build each pair. The two encoders train jointly with a symmetric cross-modal InfoNCE loss (CLIP). Each picture must pick out its own sound in a batch of 128, and each sound its picture. Both sides are augmented. The encoders train on letters only, then freeze.
- Font and speaker are independent across the two senses, so the only thing a pair shares is the symbol. The loss pushes the embeddings to encode exactly that.
- The exam was run once: `cargo run --release -- enc cooc 3`.

End state, exams on unseen fonts and speakers, mean of 3 seeds:

| Exam | Raw | SimCLR (nothing) | **Co-occurrence** | SupCon (names) |
|---|---|---|---|---|
| image letters | 83.6 | 87.0 | **87.3** | 96.5 |
| image digits | 91.6 | 93.8 | **86.3** | 93.5 |
| audio letters | 80.1 | 78.4 | **94.1** | 95.8 |
| audio digits | 92.1 | 85.2 | **94.5** | 96.9 |
| picture to sound | 71.1 | 72.0 | **83.7** | 93.6 |
| keyframes (image / audio) | 91 / 47 | 68 / 149 | **41 / 41** | 36 / 39 |

- Hearing nearly matches being told names: audio letters reach 94.1 against 95.8 with names. Seeing barely improves over no supervision at all (87.3 against 87.0), and image digits get worse.
- Picture to sound improves a lot, from 72.0 to 83.7, with no names involved.
- The image failure has a visible cause: hubness. Many unseen-font pictures (T, W, Q, C, V, 4, 6) are recognized as "7". One keyframe sits near the middle of the image embedding space and attracts inputs it should not. Sleep made image digits slightly worse (88.2 to 86.3).
- Seeds vary more than before: image digits range from 83.5 to 91.8.
- Val showed 97-99% again. With 3 font families, the val split cannot predict image exam scores.

## Stage 8 (done): 20x more fonts and a val split that means something

- With 12 font groups, val had 3 families and overestimated image accuracy by about 10 points. With 244 groups, val has 61 families.
- Hubness fix (centering on the grade-0 training mean): rejected on val. It changed nothing beyond 0.4 points and added keyframes. The "everything -> 7" hub from stage 7 was an artifact of training on 6 fonts.
- The exam was run once per configuration, 3 seeds each.

End state on the new exam: 61 unseen font families, including handwriting and display, and 10 unseen speakers:

| Exam | Keyframe, raw | **Keyframe, co-occurrence** | Keyframe, SupCon (names) | 1-NN raw | 1-NN on SupCon embedding |
|---|---|---|---|---|---|
| image letters | 71.2 | **82.8** | 83.6 | 80.5 | 87.9 |
| image digits (encoder never saw) | 74.2 | **81.2** | 84.7 | 84.7 | 88.9 |
| audio letters | 79.6 | **93.7** | 95.5 | 90.8 | 96.1 |
| audio digits (encoder never saw) | 92.2 | **95.3** | 96.8 | 97.6 | 97.0 |
| picture to sound | 60.0 | **78.7** | 82.0 | n/a | n/a |
| keyframes (image / audio) | 893 / 47 | **244 / 41** | 116 / 39 | all inputs | all inputs |

- The exam is much harder: raw image accuracy fell from 83.6 to 71.2, because handwriting and display fonts are far from print.
- Co-occurrence with no names is now within 0.8-3.5 points of SupCon with names. On 12 fonts the gap was 9 points. Most of that gap was data starvation, not the missing names.
- The keyframe memory trails 1-NN on the same embedding by about 4 points on images, while storing about 1 keyframe per 20-50 inputs. On audio the two are within 0.6.
- The MLP still forgets everything it learned before digits: 10-19% on letters.

## Stage 9 (done): few names

- The learner is told the names of only k training samples per symbol, per modality. Memory and baselines learn from those k alone. The encoder learns co-occurrence on everything, plus a SupCon term on the k named samples (weight 1, fixed in advance, so there was no tuning). `nonameloss` drops that term. Command: `cargo run --release -- enc cooc names=K 3`.

End state, exams on unseen fonts and speakers, mean of 3 seeds:

| Names per symbol | Encoder name loss | img letters | img digits | audio letters | audio digits | picture to sound | keyframes (img / aud) |
|---|---|---|---|---|---|---|---|
| 1 | yes | 67.2 | 65.1 | 88.0 | 77.4 | 59.1 | 36 / 36 |
| 1 | no | 72.3 | 62.5 | 91.2 | 75.7 | 63.6 | 36 / 36 |
| 5 | yes | 81.2 | 82.7 | 94.8 | 93.2 | 78.5 | 37 / 36 |
| 5 | no | 81.8 | 79.5 | 93.6 | 89.7 | 77.3 | 46 / 36 |
| 20 | yes | **82.8** | **83.6** | **94.4** | **96.1** | **80.3** | 39 / 37 |
| 20 | no | 81.8 | 81.7 | 94.0 | 94.2 | 78.1 | 63 / 37 |
| all (SupCon, stage 8) | n/a | 83.6 | 84.7 | 95.5 | 96.8 | 82.0 | 116 / 39 |

- 20 named examples per symbol (520 named letters) comes within 0.8-1.7 points of naming everything. 5 names is already within 1-4 points.
- With 1 name per symbol, sounds still reach 88-91% on letters, but pictures drop to 65-72%. One font cannot stand for 61 unseen families.
- The encoder name loss helps from k=5 up, by 1-2 points (up to 3 on digits). At k=1 it hurts letters, likely by overfitting to 26 samples. Differences under about 3 points are within seed spread.
- Sanity check: at k=1, NCM and 1-NN give identical scores, as they must with one example per class.

## Stage 10 (done, negative): why pictures trail 1-NN

- The question: the keyframe memory trailed 1-NN on the same embedding by about 4 points on pictures (stage 8). Is that the compression trade-off, or the representation?
- The fly expansion is not the cause. On the stage 8 exam, NCM on the embedding and NCM on the sparse code are within 0.8 points (SupCon: 85.0 vs 84.3 letters, 84.0 vs 84.8 digits). The expansion neither loses nor adds information.
- The keyframe count is not tunable this way. On val, cutting `q_bits` from 12 to 0.75 for pictures only (`qimg=X`) raised keyframes from 107 to 117, and accuracy stayed flat at 92.4-92.5 letters and 88.7-89.2 digits.
- Discriminative sleep did not help either. `errbits=X` charges X bits per wrong label, and merges now also count the inputs of other keyframes that the merged keyframe would capture. On val, `errbits` of 0, 32, 128 and 512 gave identical keyframe counts (101-102) and accuracy within 0.3 points.
- The reason: after sleep, memory makes almost no errors on the inputs it has seen. The gap appears only on unseen fonts. Averaging a letter's styles (print, display, handwriting) into about 3 keyframes blurs generalization in a way that MDL on training data cannot see. 1-NN keeps every style.
- What could work instead: an acceptance test that measures generalization rather than training fit. For example, prequential (held-out) coding of a replay slice during sleep. This is not built.
- Defaults are unchanged in effect: `error_bits` 0 = log2(#labels). The merge accounting now includes captured inputs, which is more correct MDL, and val accuracy stays within noise of before.
- GPU nondeterminism: identical encoder configs differ by up to about 1 point between runs. Differences below that are noise.

## Stage 11 (done): episodic fallback closes most of the picture gap

- Recognition uses keyframes. When the best symbol beats the best *other* symbol by fewer than m bits, it instead answers with the replayed episode whose sparse code overlaps the input most (1-NN in the replay buffer). This is the complementary-learning-systems split: cortex (keyframes) for clear cases, hippocampus (episodes) for close calls. The margins {0, 16, 64, 256, ∞} were fixed before any result. Val picked m = 256, the best finite margin and within 0.2 of always consulting. SupCon fonts, 3 seeds, exam run once.

| exam, all classes | keyframes only | + episodes, m = 256 | % of queries routed | always episodes | 1-NN on embedding |
|---|---|---|---|---|---|
| pictures | 83.5 | **87.4** | 27% | 87.8 | 87.9 letters / 88.9 digits |
| sounds | 96.2 | **96.8** | 5.5% | 96.6 | 96.4 / 97.2 |

- The 4-point picture gap to 1-NN shrinks to about 1 point. Episodes are consulted on about a quarter of picture queries and 1 in 20 sound queries. That is how often the "cortex" is unsure.
- The cost is real: the fallback needs the replay buffer, which today holds every input (the stage-3 shortcut). The memory saving of keyframes only survives if replay is pruned to the episodes that matter, for example those near decision boundaries. That is the next memory experiment.

## Stage 11b (done, negative): pruning the episode store

- Can the episodic fallback work with a small store? Fixed before running: margin 256, and stores of 5%, 10%, 25% and 100% of replay per label. Each budget compares "boundary" (the episodes with the smallest keyframe margin, i.e. the close calls) against a seeded random subset. Exam, 3 seeds.

| all classes, % | keyframes only | 5% boundary / random | 10% | 25% | 100% |
|---|---|---|---|---|---|
| fonts, pictures | 83.5 | 83.2 / 84.1 | 85.1 / 84.7 | 86.3 / 85.4 | 87.4 |
| fonts, sounds | 96.2 | 95.7 / 95.9 | 96.0 / 96.1 | 96.2 / 96.1 | 96.3 |
| EMNIST | 81.3 | 76.6 / 79.5 | 77.9 / 80.6 | 80.3 / 81.7 | 83.2 |
| real speech, raw | 70.5 | 55.8 / 65.5 | 61.3 / 70.3 | 70.6 / 75.7 | 82.6 |

- Boundary selection is worse than random on EMNIST and speech at every budget, and mixed on fonts. Close calls are mostly outliers and ambiguous examples. They cover the space badly.
- Small stores can be worse than having no episodes. Routing a close call to a tiny store beats trusting the keyframe only when the store covers that region. On EMNIST and speech, 5-10% stores fall below keyframes alone.
- So the episodic gain needs most of the replay: accuracy grows roughly with store size. The keyframe memory's compactness and the episodic fallback's accuracy trade off. No pruning rule tried here gets both.
- Coverage-based store, tested after the above with budgets fixed: greedy k-center (farthest-point) on sparse-code overlap, per label. It is worse still. EMNIST 5/10/25%: coverage 72.8 / 75.4 / 79.2 vs random 79.5 / 80.6 / 81.7. Speech: 52.8 / 57.6 / 68.1 vs 65.5 / 70.2 / 75.7. On fonts all three are within about 1 point.
- Farthest-point selection picks outliers, the same failure as margin selection. A plain random sample, which matches the data distribution, is the best store of the three. Selecting episodes by geometry or margin hurts. A density-aware rule would be needed (e.g. k-medoids, or keeping episodes the keyframes get wrong).

- Error-driven store (condensed-NN style: episodes the keyframes misrecognize first, then random fill), budgets fixed. Also worse than random: EMNIST 5/10/25% gives 72.7 / 74.1 / 77.3 vs 79.5 / 80.6 / 81.7, and speech 52.4 / 56.4 / 67.3 vs 65.5 / 70.3 / 75.7. On fonts it is within about 2 points either way.
- Three targeted rules (boundary, coverage, errors) all lose to a random sample, and for the same reason: targeted episodes are atypical. A fallback store has to look like the data.
## Stage 12 (done): one concept across scripts and languages (`src/concept.rs`, `cargo run --release -- concept [val|3]`)

- Four forms of each digit 0-9: the Latin glyph "7", the Devanagari glyph "७", spoken English "seven", and spoken Hindi "सात" (espeak `hi`).
- Each form has its own keyframe memory on raw input. It gets per-form IDs from 20 named samples per digit, randomly permuted per form, so IDs mean nothing across forms.
- A teacher shows pairs of forms of the same digit. Some pair types are never shown (Devanagari ↔ English, Latin ↔ Hindi); an assertion in the curriculum enforces it.
- Concept hub: co-occurrence counts, mutual-best links (count ≥ 5, PMI ≥ 1 bit), then transitive closure. Settings were fixed before the first run. Exam run once, 3 seeds.

| exam, % | hub | direct pairs only | hub, shuffled pairs |
|---|---|---|---|
| shown pair types | 81.3 | 82.6 | 10.1 |
| **never-shown pair types** | **82.0** | 10.0 | 8.6 |
| ७ → English "seven" / reverse | 93.9 / 92.9 | 8.3 / 9.1 | 5.6 / 10.8 |
| Latin → Hindi / reverse | 73.4 / 67.7 | 9.7 / 13.0 | 9.6 / 8.3 |

- The win rule (never-shown ≥ chance + 30 and above direct-only) is met. In every seed, the 40 form-local categories collapse into exactly the 10 digit concepts, so pairings never seen together match as well as shown ones.
- The limit is within-form recognition (Latin glyphs 77.8%, the other forms about 96-97%).
- Names-budget curve (`CONCEPT_NAMES=k`, all values reported, none selected), never-shown pairings, mean of 3 seeds: k = 1 gives 51.6%, k = 2 gives 60.6%, k = 5 gives 75.0%, k = 20 gives 82.0%. Direct-pairs-only stays at 9-10% throughout. The hub finds 9.7-10 concepts at every k. With 1 named example per digit per form, it is still 5x chance. Accuracy tracks within-form recognition (Latin 49.5% at k = 1, 77.8% at k = 20).
- Caveats: Devanagari has only 2 real font designs on this system, so its split is by weight, and its 97% is optimistic. The hub is easy when per-form recognizers are good. Noisy per-form clustering (no names) would stress it. Nobody has listened to the Hindi clips for naturalness.

## Benchmarks on real data (done): EMNIST handwriting and Speech Commands voices

The protocol is unchanged: letters then digits, settings fixed from earlier stages (nothing re-tuned), 3 seeds, official test splits as exams. EMNIST: 500 training and 400 test images per class, image only (`emnist` mode). Speech: espeak letters, then Speech Commands v2 digits (real voices, official speaker-disjoint test, about 400 per digit), audio only (`speech` mode). The episodic fallback (stage 11) is reported over all classes, at a margin of 256 bits.

EMNIST, end state (letters / digits, %):

| features | keyframe after sleep | + episodes (all) | 1-NN | class mean | MLP (letters kept / digits) |
|---|---|---|---|---|---|
| raw pixels | 55.5 / 65.9 | 72.9 | 74.2 / 74.8 | 48.7 / 59.5 | 4.3 / 96.1 |
| **SupCon encoder (letters only)** | **82.3 / 78.9** | 83.2 | 84.8 / 78.8 | 84.0 / 71.1 | 12.9 / 96.7 |
| SimCLR encoder (no labels) | 74.0 / 80.3 | 80.6 | 81.3 / 78.3 | 68.8 / 79.4 | 11.7 / 97.2 |

- The learned encoder adds about 27 points on letters over raw. Digits transfer: an encoder trained only on handwritten letters gives 78.9% on handwritten digits it never saw, matching 1-NN.
- The keyframe memory stays within about 2.5 points of 1-NN with far less memory. The MLP keeps only 4-13% of letters after learning digits.
- For context, published i.i.d. CNNs reach about 95% on EMNIST letters. This setting is harder: continual, a frozen encoder, 500 per class, and 36 mixed classes where O/0, I/L/1 and 5/S collide (the top confusions).

Speech Commands, real voices (synthetic letters / real digits, %):

| features | keyframe after sleep | + episodes (all) | 1-NN | MLP (letters kept / digits) |
|---|---|---|---|---|
| raw log-mel | 84.4 / 63.2 | 82.6 | 95.5 / 76.7 | 0.0 / 84.4 |
| encoder trained on synthetic letters | 96.3 / 62.6 | 77.4 | 98.0 / 66.7 | 0.7 / 78.9 |

- Synthetic-to-real transfer fails for the encoder. An ear trained on robotic letters does not help on real voices: 1-NN on real digits falls from 76.7 (raw) to 66.7.
- Real voices are hard for prototypes. Keyframes reach 62-63% on digits against 1-NN's 67-77%. This is where the episodic fallback matters most: it adds 12 points over keyframes alone on raw audio (70.5 to 82.6 over all classes).
- The MLP learns real digits well (84%) but forgets every letter (0%).

Across all three benchmarks, the episodic fallback helps most when keyframes are weak. On EMNIST it adds +14 raw and +2 with the encoder; on raw speech it adds +12.

## Agent A (done): curiosity in a grid world (`agent/`)

- A 15x15 grid with rooms and 147 reachable cells. It has a "noisy TV" region of 16 cells whose colors re-randomize every step, and a switch that toggles a lamp in another room. The agent sees a 5x5 egocentric one-hot view and has 4 actions.
- The world model is the keyframe memory, with input [view_t, view_t+1] and label = action. `learn` returns surprise in bits. Sleep runs every 1000 steps, or early once keyframes exceed 300. The held-out world-model metric uses the non-mutating `Model::surprise`.
- Four rewards share one tabular Q-learner (alpha 0.2, gamma 0.9, epsilon 0.1). The rewards are random, count-based, raw surprise, and learning progress (the drop in surprise in a cell). There are 10k steps per run, and 3 seeds take about 40 s in total. Run with `cd agent && cargo run --release -- [centered] [fresh]`.
- In the pre-registered run, random beat every curious agent. With Q initialized at 0 and always-positive rewards, tried actions always look better than untried ones, so the learners stall.
- Centering the reward (subtracting its running mean) was added post hoc. It was confirmed on fresh seeds 4-6, which were never looked at:

| reward | coverage@500 | coverage@10k | time near noisy TV | TV share of new keyframes |
|---|---|---|---|---|
| random | 0.47 | 1.00 | 9.6% | 18% |
| count | 0.30 | 0.99 | 10.7% | 22% |
| raw surprise | 0.21 | 0.78 | **34.0%** | 43% |
| learning progress | 0.24 | 0.74 [0.30-0.97] | **1.1%** | 3% |

- The noisy-TV result replicates: raw surprise gets hooked on unpredictable noise, and compression progress ignores it. This is the classic prediction, and it holds with keyframe memory as the world model.
- Coverage does not improve. Learning progress ties count-based at best, and one fresh seed got stuck (0.30). Random still learns the best world model, because it sees the most varied transitions. In a 147-cell world, random walking is hard to beat. The next step is a bigger world, plus a planner instead of tabular Q.
- These numbers come from commit 98dcab5. Stage 10 changed sleep's merge accounting (merges now scan every replayed input), so the current code gives somewhat different agent-A numbers (for example, learning-progress coverage 0.70 instead of 0.74) and runs about 5x slower (193 s instead of 40 s).

## Agent L0 + L1 (done): a pixel world, and finding itself (`agent/src/pixel.rs`, `agent/src/l1.rs`)

- L0: a top-down room rendered as about 48x48 RGB.
  - The body's color and texture are re-randomized every episode, so the learner cannot find itself by appearance.
  - Pushable blocks, at least 2 distractors that move on their own at body-like speed, and static items.
  - Textured background, plus per-frame brightness and noise jitter.
  - 5 actions, including no-op. Ground truth is used only for scoring.
- L1: find the self by contingency, measured in bits.
  - Innate low-level vision: block-matching motion per 4x4 patch, over 9 shifts plus "no match".
  - Learned, location-invariant counts of p(motion | action) and p(motion), Laplace smoothed.
  - A patch's controllability = log2 p(motion|action) - log2 p(motion). "The self is whatever my own action makes predictable."
  - A per-patch trace carries this evidence along with the patch's motion (decay 0.8, fixed in advance).
- Protocol: 20k random-action steps per training seed, then 2k test steps in new worlds with a new body look. Frames are scored when the action is not a no-op (about 1,590 per seed). Settings were fixed before running. Run with `cd agent && cargo run --release -- l1 [fresh]` (about 1 s).

| method | self found (within 1 patch), seeds 1-3 | fresh seeds 4-6 |
|---|---|---|
| controllability trace | **91.8% [86.4-95.1]** | **93.9% [90.3-98.0]** |
| per-frame controllability | 65.1% | 65.0% |
| largest motion | 32.5% | 33.8% |
| largest pixel change | 28.3% | 29.3% |
| random patch | 6.0% | 6.2% |

- Control map (trace, bits): body 3.05, pushed block 1.01, distractor -0.32, background ≈ 0. The learner separates "me" from "things I push" from "things that move on their own". It is told none of this.
- Per frame, the body and a pushed block tie (0.81 vs 0.88 bits). Only evidence accumulated over time separates them.
- Main caveat: patches align with world cells, and the body moves exactly one patch per step, so motion is easy to estimate. This needs re-testing with sub-patch or continuous motion before it is claimed in general.
- p(motion|action) uses plain smoothed counts, not keyframe memory. Two small discrete variables make a count table the right tool.

## Agent L1b + L2 (done): realistic motion, and kinds of things (`agent/src/l2.rs`)

L1b drops L1's main shortcut. In the `subpixel` world, positions have 1-px resolution, speed is 1-3 px per step, and objects straddle patch boundaries. Two motion matchers were fixed before any run: L1's SSE (sum of squared differences) and a pixel-vote matcher.

| self found (within 1 patch) | seeds 1-3 | fresh 4-6 |
|---|---|---|
| L1 cell world (reference) | 91.8% | 93.9% |
| subpixel, SSE matcher | **29.8%** (collapse) | 29.5% |
| subpixel, vote matcher | **79.0%** | **80.2%** |
| largest motion / largest pixel change | 33% / 33% | 34% / 32% |

- SSE collapses because a patch that is half body and half background matches no single shift. It becomes "unmatched", which resets the trace. The vote matcher keeps most of the result, but the evidence gap shrinks: body 1.08 bits vs pushed block 0.83, against 3.05 vs 1.01 in the cell world.

L2: objects by common fate (adjacent patches that keep moving together get tracked as one object). Each object gets behavioral features: controllability trace, how often it moves, P(move | no contact), P(move | contact). These are clustered without labels, with k chosen by silhouette.

| | cells 1-3 | cells 4-6 | subpixel 1-3 | subpixel 4-6 |
|---|---|---|---|---|
| ARI, kinds from behavior | **0.69** | **0.71** | 0.36 | 0.32 |
| ARI, kinds from color (baseline) | 0.05 | 0.14 | 0.01 | 0.00 |
| share of self cluster that is the body | 1.00 | 1.00 | 0.29 | 0.40 |

- In the cell world, it discovers "me" (purely the body) and "things that move by themselves" without labels. Appearance cannot do this, because the body's look changes every episode.
- Pushable is not discovered as a kind. Blocks move too rarely, and they land in a "mostly still" cluster together with static items and ghost tracks.
- Ghost tracks are a real tracker flaw. When an object's patch goes unmatched (overlap or occlusion), its track stays put on the background, and it can later take over a passing object's motion. In the subpixel world, ghosts dominate (body coverage 17-19%), so L2 fails there.
- Things that never move are never segmented by motion (static item coverage 2-6%). Common fate cannot find them. Finding them needs appearance or contact.
- Next: fix the tracker (carry tracks through unmatched frames, kill ghosts). Then discover pushable through interaction: the agent should push things on purpose, which is where curiosity meets L2.

## Agent L2b + L3 (done): ghost fix works, purposeful pushing does not (yet) (`agent/src/l3.rs`)

L2b fixes the tracker. It carries an unsupported track by its last velocity for up to 2 frames, lets only fresh tracks (missed ≤ 2) be inherited by a moving patch, and kills a track after 5 unsupported frames. All settings were fixed in advance.

| | cells 1-3 | cells 4-6 | subpixel 1-3 | subpixel 4-6 |
|---|---|---|---|---|
| ARI, kinds from behavior (before → after) | 0.69 → **0.74** | 0.71 → **0.85** | 0.36 → **0.54** | 0.32 → **0.50** |
| share of self cluster that is the body | 1.00 → 1.00 | 1.00 → 1.00 | 0.29 → 0.61 | 0.40 → 0.65 |
| body coverage | 0.84 → 0.90 | 0.90 → 0.93 | 0.17 → 0.35 | 0.19 → 0.38 |

L3 tests a curious policy: drive toward the least-known object and touch it (contact-outcome learning progress), using only the learner's own self-estimate and tracks. It is compared with random, over 25 fresh worlds x 200 steps per seed. "Pushable discovered" was defined in advance: ≥70% of block tracks in one cluster that holds ≤30% non-block tracks.

| cells, seeds 1-3 | block contacts/1k | distractor/1k | pushes/1k | self found | ARI | pushable |
|---|---|---|---|---|---|---|
| random | 109 | 141 | 18.0 | 88.9% | 0.82 | 0/3 |
| curious | 113 | 275 | 20.8 | 87.2% | 0.76 | 0/3 |

- This failed as pre-registered, on both seed sets and both worlds. Curiosity chased distractors: their contacts doubled, because every re-born distractor track starts "unknown". Pushes rose only modestly.
- A post-hoc diagnosis found the root cause in the feature. "Contact" meant any of 8 neighbouring patches, so block tracks scored P(move|contact) 0.22-0.29, below background tracks at 0.35. A post-hoc "directed" contact (the thing is in the patch the self walks into) lets even random separate blocks in 2/3 cell seeds. Curious did not confirm on fresh seeds. Treat this as a lead, not a result.
- Acting on purpose costs self-localization: -1.5 points on cells, and -6 to -7.5 points on subpixel.
- The lesson: curiosity must work at the level of kinds, not instances. Once it knows what distractors do, a new distractor is not novel. That is the keyframe idea applied to objects: kinds as keyframes, curiosity on a kind's uncertainty.

## Agent L3b (done, negative): kind-level curiosity (`agent/src/l3b.rs`)

- Pre-registered on seeds 1-3 and confirmed on new seeds 7-9. Directed contact counts only when the thing is in the patch the self walks into.
- An online kind memory clusters tracks by passive behavior: leader clustering that spawns a kind on surprise and gets a sleep-style nudge at episode end, capped at 8 kinds.
- Curiosity picks the object whose kind is most uncertain about "does it move when I walk into it?". Policies compared: random, instance-curious (L3), kind-curious (L3b), over 25 worlds x 200 steps per seed.

| seeds | policy | block/1k | distractor/1k | static/1k | pushes/1k | self found | ARI | pushable found |
|---|---|---|---|---|---|---|---|---|
| 1-3 (pre-reg) | random | 109 | 141 | 149 | 18.0 | 88.9% | 0.66 | 2/3 |
| | instance-curious | 119 | 173 | 339 | 13.4 | 87.6% | 0.59 | 2/3 |
| | kind-curious | 111 | 162 | 315 | 16.5 | 86.2% | 0.57 | 2/3 |
| 7-9 (confirm) | random | 108 | 136 | 126 | 14.9 | 85.6% | 0.64 | 1/3 |
| | instance-curious | 135 | 160 | 323 | 14.0 | 83.9% | 0.71 | 0/3 |
| | kind-curious | 148 | 145 | 308 | 17.1 | 83.0% | 0.57 | 1/3 |

- This failed: kind curiosity found pushable no more often than random, and later on seeds 1-3. Subpixel gave 0/3 for every policy.
- One real effect: kind curiosity cut distractor chasing against instance curiosity, and gave the most block contacts and pushes on 7-9. It did not change discovery.
- Kinds over-split. The memory always hit its cap of 8, with distractors split into 3-5 kinds along moving rate, so near-duplicate kinds kept looking uncertain.
- Both curious policies spend about 2.5x more steps next to static items, yet log few directed contacts with them. This is unexplained; greedy navigation stalls are suspected but not checked.
- Directed contact alone (pre-registered here) lets random find pushable in 2/3 and 1/3 seeds, against 0/3 with 8-neighbour contact. The feature mattered more than the policy.
- Takeaway after L3 and L3b: two curiosity policies, each pre-registered, gave no gain over random for discovering kinds. The bottleneck looks like navigation and kind memory, not the curiosity signal. The next agent step should start with diagnosis (where curious agents stall, and why kinds over-split) before any new policy.

## Agent diagnosis (done): why curious policies stall (`agent/src/diag3.rs`, `cargo run --release -- diag3`)

This is measurement only, on seeds 1-3 in the cell world. Ground truth is used for diagnosis only.

- Blocking is not the problem. Curious policies are blocked about as often as random (12-13% vs 14% of moves).
- Root cause 1: targets vanish on arrival. When the body reaches a static item, that item's blob merges with the tracked body, so the "untracked blobs" filter drops it. Only 3-4% of static items stay candidates after arrival (blocks 8-22%; distractors 89-94%). The policy retargets, steps away, the item reappears, and the cycle repeats: 40-48 target switches per 100 steps, with mean pursuit streaks of 1.2-1.4 steps. This is why directed contacts with items are rare.
- Root cause 2: about 30% of pursuit goes to background and ghost tracks (689 tracks vs 111 blocks).
- Root cause 3: greedy navigation gets blocked by non-target items (58% of stalls), and wall hits mostly come with a wrong self-estimate (89% of wall stalls).
- Kinds over-split for a secondary reason: short tracks are noisy and biased. A distractor's moving rate is 0.55 ± 0.25 over 5-9 frames against 0.81 ± 0.14 over 50+ frames. There are about 15 distractor tracks per episode for 3 true distractors.
- Why directed contact works: P(move | contact) for blocks is 0.78 when directed vs 0.13 for any 8-neighbour contact. Ground truth: blocks move 74% of the time when walked into, and never when merely adjacent. 26% of pushes fail against a wall or another block.

## Agent L3c (done, fails as pre-registered): fixing the stall (`agent/src/l3c.rs`)

- It fixes the diagnosed causes:
  1. it excludes its own body patches from the candidate filter, and keeps a target until walking into it or a 25-step timeout;
  2. a track must be old enough and have at least one directed contact before it can be a target;
  3. it takes a short path search around obstacles, and a random step when the self-estimate is weak;
  4. MIN_OBS rises to 30.
- Tuned on seeds 1-3. The verdict was judged once, on never-seen seeds 10-15, with the win rule fixed beforehand: L3c must find pushable on more new seeds than random AND beat random's directed block contacts on both new sets.

| new seeds | policy | directed block contacts/1k | pushes/1k | self found | ARI | pushable found |
|---|---|---|---|---|---|---|
| 10-12 | random | 20.5 | 14.3 | 90.3% | 0.67 | **3/3** |
| | L3c | **116.9** | 24.9 | 87.5% | 0.77 | **0/3** |
| | L3c without fix 1 | 12.9 | 6.5 | 89.7% | 0.82 | 0/3 |
| 13-15 | random | 19.2 | 13.9 | 87.7% | 0.68 | **3/3** |
| | L3c | **130.5** | 24.2 | 85.7% | 0.76 | **0/3** |

- Verdict: FAIL, 0/6 vs random's 6/6.
- The behavior fix works. Target switches fall from about 44 to 6 per 100 steps, and L3c walks into blocks 5-6x as often as random. The ablation shows target persistence (fix 1) is the key.
- More contact made discovery worse. The touched blocks form one pure cluster with P(move|contact) of only 0.17-0.21. Rarely touched blocks sit with background ghosts, so no cluster holds 70% of the blocks.
- Suspected but not measured: blocks stuck against walls keep failing to move, so their kind stays "uncertain" and the agent keeps coming back to them.
- The lesson: "moves when touched" is too crude a concept. Whether a block moves depends on what is behind it. The next step is L4, a world model that predicts a push's outcome from context (what is behind the object). It should also have a discovery rule that does not demand one cluster per true type.

## Agent L4 (done): it learns "it moves when I push it, unless something is behind it" (`agent/src/l4.rs`)

- On each directed contact, the learner records the push direction, plus whether the patch beyond the object looks free or occupied, from its own occupancy estimate. The wall ring is a fixed prior.
- Smoothed counts give P(move | push, free) and P(move | push, occupied). The kind feature becomes P(move | push, free).
- Quality is measured in bits: held-out push outcomes (odd episodes, with counts from even episodes) coded with and without context.
- Both discovery rules were fixed in code before the verdict run, along with the win rule: under NEW, at least as many verdict seeds as random, AND context saves bits on both new sets. Verdict on never-seen seeds 16-21, run once.

| new seeds | policy | directed block contacts/1k | ARI | pushable OLD / NEW rule | bits per held-out push, no context → context | bits saved |
|---|---|---|---|---|---|---|
| 16-18 | random | 22.3 | 0.75 | 3/3 / 3/3 | 0.868 → 0.838 | 12 |
| | L3c policy | 110.8 | 0.81 | 3/3 / 3/3 | 0.622 → 0.493 | 247 |
| | L4 | 119.7 | 0.88 | 3/3 / 3/3 | 0.577 → 0.427 | 298 |
| 19-21 | random | 24.6 | 0.67 | 3/3 / 3/3 | 0.755 → 0.663 | 40 |
| | L3c policy | 144.5 | 0.81 | 3/3 / 3/3 | 0.562 → 0.401 | 381 |
| | L4 | 129.5 | 0.79 | 3/3 / 3/3 | 0.697 → 0.465 | 488 |

Learned P(move) when free / occupied, on new seeds:

| | block | distractor | static item |
|---|---|---|---|
| 16-18 | 0.88 / 0.02 | 0.91 / 0.87 | 0.00 / 0.05 |
| 19-21 | 0.78 / 0.01 | 0.92 / 0.91 | 0.00 / 0.00 |

- The pre-registered win is met, but by a tie: 6/6 vs random's 6/6.
- The real result is the knowledge itself. From pixels, the learner finds three kinds of physics without being told any of them: blocks move only when the space behind them is free, distractors move regardless, static items never move. Context saves 250-490 bits on held-out pushes for the purposeful policies.
- This one context feature fixes kind discovery by itself. The same L3c policy goes from 0/6 pushable (L3c) to 6/6.
- Contextual curiosity adds nothing measurable over L3c, and the agent still makes over 1,300 blocked pushes per set. Suspected, not verified: once every kind is known, the nearest thing still gets targeted.
- Purposeful pushing pays off in knowledge rather than discovery. Its 5x more contacts give 6-12x more bits of learned physics than random.

## Agent L5: self-set goals and planning (`agent/src/l5.rs`). SUPERSEDED: the fair re-test below overturns the win

- The agent sets its own goals: move an object of a learned pushable kind to a target cell 2-5 cells away. The object must itself have moved once when pushed into free space.
- It plans by imagination, with BFS over (body, object) using only learned models: L1 self-motion, L4 push physics (a push is allowed only when P(move) > 0.5), and its own occupancy estimate. It replans when reality differs from the prediction.
- Compared on identical goals: random, greedy (walk into the object toward the target, no model), and an oracle planner on ground truth (an upper bound, scoring only).
- Win rule fixed in advance: beat both random and greedy on both never-seen sets, seeds 22-24 and 25-27. Each set was run once. 108 goals per set, 60-step budget per goal.

| goal success | seeds 22-24 | seeds 25-27 |
|---|---|---|
| random | 3.7% | 3.7% |
| greedy, no model | 74.1% | 81.5% |
| **L5, plan with learned model** | **83.3%** | **89.8%** |
| oracle, ground truth | 92.6% | 97.2% |

- Pre-registered win: met on both sets. The oracle gap is 7-9 points.
- Only 6.2% of L5's predicted pushes fail, with about 1.5 replans per goal. Planning also protects self-localization: 88-89% vs greedy's 70-73%, because greedy walks into walls and loses itself.
- Significance is modest. A two-proportion z-test against greedy gives z = 1.65 and 1.74 per set, and 2.38 pooled over 216 goals. These are unpaired approximations; the paired test was not run.
- Main caveat, a goal-selection bias: a goal counts as reachable only if L5's own planner can plan it. That tilts the comparison toward L5 (the oracle still finds about 7% of goals unsolvable). A fair re-test samples goals independently of any arm.
- A dev fix before the verdict: Laplace smoothing made never-seen diagonal self-motions look plausible, so motion now uses each action's excess rate over other actions.
- The 8-10% of oracle-solvable goals that L5 misses are undiagnosed.

## Agent L5 fair re-test (done): the L5 win does not hold (`agent/src/l5fair.rs`)

- Goals are now arm-independent. Ground truth is used only to choose goals: a true pushable block, plus a target 2-5 cells away that is reachable by a ground-truth push plan. Every arm gets the same goals from the same learner state. The comparison is paired (McNemar exact). The harness was frozen on dev seeds 1-3, then run once on never-seen seeds 28-33.

| goal success (60 steps) | seeds 28-30 (584 goals) | seeds 31-33 (571 goals) |
|---|---|---|
| random | 0.5% | 1.4% |
| greedy, no model | **55.3%** | **55.5%** |
| L5, learned model | 12.7% | 13.5% |
| oracle | 100% | 100% |

- McNemar pooled: L5-only successes b = 44, greedy-only c = 533, p < 1e-4, in greedy's favor. The pre-registered win fails.
- Why L5 fails: in 93% of its failures, it has no track on the goal object at goal time. The tracker only creates tracks for things it has seen move, and most true blocks have never moved yet. With no object, there is no kind and no plan, so L5 falls back to random actions. Greedy just walks into the object.
- When L5 does have a plan at goal time (133 goals, a post-hoc subset), it beats greedy, 72% vs 56%. So the earlier L5 "win" came from sampling goals among objects it already knew, not from better planning.
- The lesson: the learner cannot plan with things it has never seen move. Still objects need a representation the planner can use. That is the same gap as L2 (common fate never segments static things).

## Agent L5c (done): planning with still objects, fair win (`agent/src/l5c.rs`)

- The fix for L5's failure: still salient blobs become candidate objects with an "unknown" kind. They come from appearance, using learner state only, excluding the view's outer ring (L4's fixed room prior), the body and tracked patches, with size ≤ 6.
- Unknown-kind objects are planned optimistically. The push-outcome prior is the pooled Laplace rate over all learned push counts (Beta strength 2), updated by the object's own push outcomes. A push is planned if mean + 1 sd > 0.5. After a push, the object becomes known (it moved) or more likely static (replan).
- Fair protocol, as in l5fair: arm-independent ground-truth goals, the same learner snapshot per arm, 60 steps, paired McNemar. Iterated on dev seeds 1-3 only: the first version reached 23.8% on dev, until wall-adjacent blocks were no longer merged into the wall blob. Verdict on never-seen seeds 34-39, run once.

| goal success | seeds 34-36 (576) | seeds 37-39 (576) |
|---|---|---|
| random | 0.7% | 0.7% |
| greedy, no model | 55.2% | 54.2% |
| L5 | 11.8% | 12.8% |
| **L5c** | **61.6%** | **70.5%** |
| oracle | 100% | 100% |

- McNemar L5c vs greedy: b = 107, c = 70 (p = 0.0066); b = 128, c = 34 (p < 1e-4); pooled b = 235, c = 104 (p < 1e-4). The pre-registered win is met on both sets.
- Against L5: pooled b = 622, c = 3.
- About 70% of optimistic pushes on unknown objects move them, so curiosity-like trying turns unknown things into known kinds fast.
- Remaining failures: "no plan at start" from the learner's own occupancy or self-estimate (44-51% of failures), no blob on the object (12-19%), self-estimate errors (12-15%), and distractor interference (11-15%). The next limit is perception, not physics or planning.
- What this is: a learner that found itself, objects and push physics from raw pixels, and now plans multi-step pushes toward its own goals, beating a strong model-free baseline under a fair, paired, pre-registered test. It is still a 2D toy world with grid-aligned motion.

## Agent L5c, subpixel world (done): the win holds, but absolute success is low

- Same fair protocol, in the realistic-motion world (1-px positions, 1-3 px/step). Goals: move a true block's home patch onto a target patch 2-5 patches away, kept only if a ground-truth heuristic oracle solves them in 120 steps (arm-independent; oracle = 100% by construction). Budget: 120 steps.
- Subpixel-only changes, made on dev 1-3 before the verdict, apply to L5c and the executor:
  - the executor re-issues a plan step up to 4 times while things still move toward prediction;
  - L5c uses the pooled push prior instead of learned kinds;
  - patches next to the self are not obstacles.
- These lifted dev from 13.7% to 18.9%. Without them, L5c probably would not have won.
- Verdict on never-seen seeds 40-45, run once:

| goal success (120 steps) | seeds 40-42 | seeds 43-45 |
|---|---|---|
| random | 1.4% | 0.2% |
| greedy | 13.0% | 11.6% |
| L5 | 0.5% | 1.4% |
| **L5c** | **23.2%** | **19.5%** |
| oracle | 100% | 100% |

- McNemar L5c vs greedy, pooled: b = 179, c = 73 (p < 1e-4). The pre-registered win is met.
- This beats a weak baseline. Greedy itself drops from 55% (cells) to 12-13%, and both learners are far from the oracle.
- Failures are dominated by perception. Self-estimate errors are about 53% (an overstatement: the flag is coarse here). Objects not segmented are about 28%: a block merges into a blob larger than 6 patches.
- The honest summary of the agent track: the mechanisms (self from contingency, kinds from behavior, contextual physics, optimistic planning with still objects) survive realistic motion, but perception is the bottleneck. The next real step is better vision, not better planning.

## Agent perception v2 (done): find yourself, then remember what you look like (`agent/src/percept.rs`)

- Self: once the L1 trace is confident (margin ≥ 1 bit), the learner learns its own look for that episode, as a 6³ color histogram, from confident frames only. "Me" = best patch by trace + 0.5 × appearance log-likelihood.
- Still objects: color components (2x2-pixel cells of similar color) inside salient regions, replacing the ≤6-patch blob cap.
- Settings were fixed on dev 1-3 (a small sweep of 3 color thresholds x 3 appearance weights). Verdict on never-seen seeds, run once.

| check (subpixel world) | before | perception v2 | win rule | result |
|---|---|---|---|---|
| A: self found within 1 patch, seeds 46-48 | 76.2% | **94.2%** | ≥ +5 points | WIN (+17.9) |
| B: still-block recall / own segment / purity, seeds 46-48 | 68.5 / 40.5 / 87.8% | **85.6 / 82.2 / 98.7%** | (reported) | |
| C: L5c goal success, seeds 49-51 | 18.7% | **25.0%** | beat L5c on both sets, McNemar p < 0.05 | WIN |
| C: L5c goal success, seeds 52-54 | 19.4% | **27.2%** | | (pooled b = 172, c = 91, p < 1e-4) |

- "Find yourself by what you control, then remember what you look like" removes most self-localization errors. Inside the planning arms, self-localization rises from about 73% to 98%.
- Goal success rises 6-8 points, against greedy's 12-13.5%, but it is still far from the oracle (100%). Remaining failures shift to the object and occupancy estimate ("no plan"), distractor interference and failed predictions.
- B's "own segment" (a block holds ≥75% of a segment's object pixels) and its purity measure are the builder's own definitions.

## Agent L6 (done): words for things, where the two halves meet (`agent/src/l6.rs`)

- A scripted teacher (it uses ground truth, which is its job) sometimes says a word while the agent attends to or contacts an object: "box" (block), "bug" (distractor), "rock" (static), "me" (the body moving). The words are spoken by espeak-ng in many voices; 72 voices are held out. With probability ε the teacher says the wrong word.
- The agent recognizes words with the keyframe sound memory (word IDs only). It binds words to its OWN behavior kinds by co-occurrence: meaning = argmax PMI. Then it follows spoken instructions under the fair goal protocol: "box" means push a box to the target, "me" means walk there.
- Win rule fixed in advance: spoken instructions within 5 points of being given the kind directly, AND beat a random-kind baseline (McNemar p < 0.05), on both never-seen sets (seeds 55-60). Each was run once.

| goal success | seeds 55-57 | seeds 58-60 |
|---|---|---|
| spoken word (ε = 0 / 0.1) | 55.4 / 55.4% | 55.3 / 55.0% |
| kind given directly | 55.4% | 54.3% |
| random kind | 6.1% | 7.1% |

- The pre-registered win is met. Word recognition on held-out voices is 99.8-100%.
- Learning curve, the fraction of the 4 words bound to the right kind: 0.25-0.50 after 5 utterances, 0.58-0.83 after 20, 0.92 after 80, and 1.00 by the end. The agent is never told what a word means. 10% teacher noise changed nothing.
- The honest split: "me" goals succeed 97.7%, but "box" goals only 10.7-13.1%, even when the kind is given directly (10.7-11.1%). Understanding the word is solved. Acting on the right object is not. On box goals it picks a ghost track about 35% of the time and a rock about 25%, because unmoved boxes and rocks are both just "still things" to it.
- Shortcuts: espeak synthesis and the mel bank are copied from the parent's private audio code. Grounding counts use the teacher's word ID during teaching; recognition is tested at instruction time only.
- The next limit is telling apart still things it has not pushed yet. That needs trying (L5c's optimism) inside instruction following, or appearance-based kind evidence.

## Agent L6b (done): pick the right box by trying (`agent/src/l6b.rs`)

- First a check: do looks predict kind? No. Every object gets its own random texture and base color in every world. Measured over 1000 worlds: mean color distance is 0.644 within a type and 0.644 between types. Type centroids learned from other worlds classify 24.0% correctly, below the majority guess (36.4%). So no appearance model was built, and in this world kind can only come from behavior.
- Try before committing: for a "box" instruction, the agent test-pushes the best candidate once (free space beyond, per L4). If it moves, it plans with L5c; if not, it marks the candidate and tries the next. Ghosts are filtered with perception v2: a candidate patch must be filled by one segment. The planner also treats the target as free, and only filled patches inside the ring as occupied. Both changes were made on dev.
- Win rule fixed in advance: box success at least +10 points over L6 on both never-seen sets (seeds 61-66), with pooled McNemar p < 0.05. Run once.

| box-goal success | seeds 61-63 (299) | seeds 64-66 (292) |
|---|---|---|
| L6 as is | 18.1% | 14.4% |
| **L6b, spoken word** | **36.8%** | **31.8%** |
| kind given + L6b picking | 36.8% | 31.8% |
| random kind | 4.0% | 2.7% |

- WIN: +18.7 and +17.4 points, pooled McNemar b = 114, c = 7, p < 1e-4. "Me" goals are unchanged at 95-96%.
- It tries about 2.1 candidates per box goal. Ending on a ghost drops from 90-98 per set to 14-15.
- Remaining failures mostly end on a rock after the real block was rejected: the block cannot reach that target (for example, against a wall), or the self-estimate was wrong.
- L6's word-recognition count used to vary slightly between runs (860-863 of 864). The cause was nondeterministic espeak breathy voices, fixed by the synthesis cache (see Data). L6 output is now identical across runs.

## Agent L7 (done, fails as pre-registered) and L7b (done): a real teacher's language (`agent/src/l7.rs`, `agent/teacher/`)

- The teacher is Claude Haiku at medium effort, run as a Claude Code subagent (no API key). It wrote free, child-directed English once, before any run: 60 lines per kind for "me", "box", "bug" and "rock", plus 40 instructions per goal type ("me": go to the mark; "box": push the box onto it). The instructions came from a separate call. Its wording is its own: "critter", "beetle", "stone", praise, questions.
- The learner hears text tokens, not audio, so this tests grounding under natural language, not speech recognition (L6 covers speech). Life, moments of speech (P_SAY 0.1) and goals are L6's. Each token is bound to a category by L6's Laplace PMI. An instruction is parsed by its strongest known token (heard 5 or more times). All arms pick objects with L6b.
- L7 rule fixed in advance: Haiku-language success at least scripted-word success minus 5 points on both sets (seeds 73-78), and McNemar vs random kind p < 0.05. Run once.

| success, seeds 73-75 / 76-78 | all goals | box goals | me goals |
|---|---|---|---|
| Haiku language (v1 lessons) | 31.0% / 31.3% | 37.8% / 34.5% | 24.3% / 28.3% |
| scripted word ("me", "box") | 67.5% / 66.8% | 37.8% / 34.5% | 97.0% / 97.1% |
| random kind | 11.7% / 10.1% | 13.9% / 13.6% | 9.5% / 6.8% |

- FAILS. Box instructions parse to the right kind 100% of the time and match scripted words exactly. "Me" instructions fail: Haiku's imperatives ("walk to the spot", "get yourself onto the mark") use words its narration never paired with the self, and function words like "the" and "on" carry spurious associations. A filter on token concentration, tried on dev, made it worse and was dropped.
- L7b, the syllabus loop: Opus read the failure and revised the brief for the "me" lessons only (talk about the learner going, arriving, standing, itself). A new Haiku call wrote 60 new lines without seeing the instructions. Teachers v1 and v2 are paired: same moments, same goals. Rule fixed before the new lessons were read: "me"-goal success +20 points over v1 on both sets (seeds 79-84), McNemar p < 0.05. Run once; no dev iteration was needed.

| success, seeds 79-81 / 82-84 | all goals | me goals | "me" parsed right |
|---|---|---|---|
| Haiku v1 lessons | 38.6% / 42.8% | 42.1% / 45.7% | 43.8% / 46.7% |
| **Haiku v2 lessons** | **59.5% / 67.8%** | **83.8% / 93.7%** | 86.9% / 95.7% |
| scripted word | 65.6% / 70.0% | 96.0% / 98.0% | |
| random kind | 11.6% / 13.8% | 9.4% / 7.7% | |

- WIN: +41.7 and +48.0 points on "me" goals (McNemar b = 131, c = 7 and b = 144, c = 0, p < 1e-4). Against the original L7 bar, v2 is 6.1 points short of scripted on the first set (just over the 5-point allowance) and 2.2 short on the second.
- v1's "me" success varies a lot across seed sets (24-28% vs 42-46%), so single-set numbers here carry real noise. Box success is capped by L6b's picking (34-41%), not by language.
- Caveat: the head teacher (Opus) knew what kind of instruction would follow, though not its words. That is what a teacher does, but it means the gain is teaching to the test domain, not open-ended language learning.

## Agent L8 (done, half win): momentum world (`agent/src/l8.rs`, `cargo run --release -- l8 [new]`)

- One new law, behind a flag (`World::slide`): a pushed block slides on in the push direction until a wall, a static item or another block stops it, instead of moving one cell. Everything else is the cell world. The default world is unchanged; all earlier modes print identical results.
- The learner is not told. After a push that went through (something, me, moved into the object's patch), it looks along the push line for the first patch that now looks like the object did. That is where the object went. It counts, past the first patch, "went on one more patch" vs "stopped", by whether the next patch is free or occupied in L4's occupancy estimate. That is the same contingency as L4, asked again at every patch. In the cell world it learns P(go on) ≈ 0, which is L4's one-cell rule. Nothing about sliding is coded.
- A, prediction: L4 unchanged vs L4 + "go on", counts from even episodes of the 25-world L4 life, scored on odd episodes, on contacts with true blocks.
- B, planning: the L5c fair protocol (arm-independent ground-truth goals with a sliding oracle, one learner snapshot per arm, 60 steps, paired McNemar). L8 = L5c whose planner also uses the learned P(go on), and which looks for the object at the predicted stop (the tracker cannot follow a jump of more than one patch).
- Two momentum-only settings were fixed on dev 1-3 and apply to L5c and L8 alike. Optimism is mean + 2 sd: with + 1 sd, both arms called 84% of dev goals "not pushable", because blocks end up stuck on walls and the pooled prior drops. The planner uses L6b's occupancy: with L4's, salient floor and distractors stopped predicted slides early. The first observation rule (flow: "something arrived") was too noisy and was replaced on dev by the look-alike rule.
- Win rules fixed in advance. A: on both new sets, L8 beats L4 given that the block moved (momentum), and in the cell world stays within 2 points of L4 on all held-out block contacts. B: L8 beats L5c and greedy on both sets, pooled McNemar p < 0.05 against each. Verdict on never-seen seeds 67-72, run once.

| A: held-out block contacts, displacement correct | seeds 67-69 | seeds 70-72 |
|---|---|---|
| momentum, given it moved: L4 / **L8** | 54.3% / **93.5%** (46) | 23.8% / **90.5%** (42) |
| momentum, given it moved ≥ 2 cells: L4 / L8 | 0% / 85.7% (21) | 0% / 87.5% (32) |
| momentum, all contacts: L4 / L8 | 93.3% / 88.6% (404) | 72.4% / 65.0% (123) |
| cells, all contacts: L4 / L8 | 97.6% / 95.9% (753) | 95.9% / 93.8% (483) |
| learned P(go on), still things, next free / occupied | 0.99 / 0.11 | 0.99 / 0.18 |

| B: goal success, momentum world (60 steps) | seeds 67-69 (546) | seeds 70-72 (544) |
|---|---|---|
| random | 4.4% | 4.4% |
| greedy, no model | 76.6% | 77.8% |
| L5c, L4 model unchanged | 78.9% | 81.4% |
| **L8, L5c + learned sliding** | **84.1%** | **85.3%** |
| oracle | 100% | 100% |

- B: WIN. McNemar pooled, L8 vs L5c: b = 58, c = 9; L8 vs greedy: b = 138, c = 56; both p < 1e-4. L8's predicted pushes that leave the goal block in place drop from 34-44% (L5c) to 21-30%.
- A: FAILS as pre-registered, on the no-harm clause only. Where it matters, the new law is learned: given that the block moved, L8 predicts where it stops 90-94% of the time, against L4's 24-54% (L4 can only say "one cell", which is never right for a slide). But in the cell world L8 is 1.7 and 2.1 points below L4 over all contacts, and the limit was 2.
- The loss is in the first-patch decision ("did it move at all"), not in "go on": given that the block moved, both are 100% in the cell world. L8 learns that decision from its look-alike observation, which sometimes misses a real move, so it predicts "stays" a little more often than L4. The same effect makes L8 worse than L4 over all momentum contacts (88.6 vs 93.3%, 65.0 vs 72.4%), where most contacts are blocked pushes. Keeping L4's own "moved" for the first patch would likely have avoided this. That was not tested before the verdict.
- Dev (seeds 1-3, settings fixed there): L8 84.0%, L5c 80.8%, greedy 77.3%; A given it moved 85.7% vs 21.4%.
- Greedy is strong here (77%): most reachable targets are cells where a slide stops, so one push along the right line often does it. Without the two dev settings, both planners were far below greedy (12-13%).
- Remaining L8 failures: no object or no pushable prior at goal time (about 45%), self-estimate errors (about 23%), other no-plan-at-start (about 15%), and distractor interference (about 13%).

## ARC-AGI groundwork (done): loader and an honest DSL baseline (`arc/`)

- The loader covers ARC-AGI-1: 400 training and 400 evaluation tasks, read from `datasets/arc/ARC-AGI-master/data/`, with validation (rectangular grids, sides 1-30, colors 0-9).
- Evaluation grids are larger. The longer side is over 15 in 32.7% of evaluation grids, against 19.4% of training grids.
- The baseline is program search over a small hand-written DSL: geometry, color remap, upscale, tile, crop to bbox, largest/smallest object, and gravity. It chains up to 3 primitives. A program must reproduce every train pair exactly. Among consistent programs, the one with the fewest bits (MDL) wins. There are 2 attempts per test input. The DSL was designed without looking at evaluation tasks.

| | training | evaluation |
|---|---|---|
| coverage (some program fits all train pairs) | 7.0% | 0.8% |
| accuracy | **6.2%** (25) | **0.2%** (1) |
| MDL vs first-found program | same | same |

- This is a floor, not a result. Few tasks have competing consistent programs, so MDL ranking has nothing to choose between yet.
- The bottleneck is coverage. The DSL needs object-level maps, per-object recoloring, symmetry completion and non-zero backgrounds.
- The hook to the rest of the project: program bits can become a learned prior. A keyframe memory of solved programs would make recurring compositions cheaper, and sleep could compress them into new primitives.
- Run with `cd arc && cargo run --release -- [train|eval]` (about 3 s).

## ARC-AGI v2 (done): object-centric DSL and a learned prior from solved programs

- The DSL now covers objects (select, keep, remove by 8 criteria, rigid gravity), symmetry and periodic fill, rays, connect, fill enclosed, halo, grid splitting with cell picks and AND/OR/XOR/NOR overlays, fractal tiling and majority downscale. Learned finishers cover per-object recolor (by size, rank, border, holes, shape) and a 3x3 local rule. Background is "0 if present, else the most common color".
- Search is best-first by prior bits, with a 1.5 s per-task budget, duplicate-state pruning and depth ≤ 3.
- The prior is bigram counts over primitive families plus variant counts, smoothed (alpha 2). It is the keyframe idea for programs: solved programs make related ones cheaper.
- Evaluation discipline: primitives were designed on training folds 0-2 only. No evaluation task was opened. Evaluation was run once by the builder and once more for verification, with no changes in between.

| split | coverage | accuracy (2 attempts) | precision | first-found accuracy |
|---|---|---|---|---|
| training (400, prior fit on other folds) | 59.0% | **27.0%** | 45.8% | 23.0% |
| evaluation (400) | 40.5% | **12.0-12.2%** | 29.6% | 10.5% |

- Up from 6.2% / 0.2% (v1). Much of the coverage is padding: the 3x3 local rule fits many tasks it then gets wrong. Coverage without local-rule-only tasks is 12.8% on evaluation.
- MDL ranking now helps: +1.5 points over first-found on evaluation, and +4 on training.
- The learned prior does not improve precision. It changes the top guess on only 4 evaluation tasks, because competing consistent programs mostly predict the same output.
- The learned prior does make search cheaper. On evaluation, nodes to the first consistent program fall from 240 to 120 (geometric mean). At a 1,000-node budget, 114 tasks are covered instead of 103. Solved programs make the next search cheaper, which is the memory claim, but it buys coverage rather than accuracy.
- For context: published ARC-AGI-1 evaluation numbers for hand-written DSL search range from low single digits to about 20% or more for very large DSLs. This sits in that range, not near the frontier.
- Runtime: about 2 min for training and about 3.5 min for evaluation, on 6 threads. Time-budget results vary slightly with machine load; node-budget results are exact.

## ARC-AGI v3 (done, negative): sleep for programs (library learning)

- Wake solves tasks. Sleep proposes recurring 2-3-op sub-programs as new primitives and keeps one only if the library cost plus the rewritten programs costs fewer bits (an MDL gate, in the spirit of DreamCoder's abstraction step). There were 3 rounds, cross-fitted on training folds, and the library for evaluation was built from all 400 training tasks. Evaluation was run once, after the success rule was stated: beat v2 accuracy at 1000 nodes, or coverage at equal accuracy.
- The result: the gate accepted no primitive, in any fold or round. Evaluation at 1000 nodes is 42/400 for both v2 and v3. The success check fails.
- The best rejected candidates still cost bits: `Select > Select` (+4 to +6 bits), `remove > Largest` (+13).
- Why: solved programs are short, mostly one chain op plus a learned finisher. No 2-3-op chain recurs in more than 2 programs, so no abstraction pays for its own body. The structure that recurs (for example `Overlay > Recolor`) ends in a per-task learned table, which the bigram prior already captures.
- The lesson: compression into a library can only pay once wake solves longer, more varied programs, through deeper search or a richer DSL. The MDL gate did its job here by refusing abstractions that don't pay.
- Run with `cd arc && cargo run --release -- sleep [eval]` (about 12 min for training and 8 min for evaluation, on 8 threads).

## ARC-AGI v4 (done, negative): deeper search does not make programs longer

- This tests v3's prediction that library learning will pay once wake solves longer programs. Settings: depth 4, a 300k-node budget (about 5 s per task), learned-prior order, cross-fitted on training. The success criteria were stated before the single evaluation run.
- Training: +2 tasks over v2. The fewest-bits correct program lengths (chain ops 0/1/2/3/4) are 22/72/10/8/0. A correct depth-4 program exists on only 6 tasks, and a shorter one wins every time. No 2-3-op chain occurs in 3 or more solved programs.
- Sleep accepts 0 primitives in every fold, so the library arm was skipped (as pre-specified).
- Evaluation, once: depth 4 scores 12.5% at both 300k nodes and 5 s; v2 at depth 3 scores 12.5-12.8%. No gain.
- Interpretation: the bottleneck is the DSL's coverage of tasks, not search depth or budget. Unsolved tasks need missing primitives, not longer compositions. The prediction's premise was not reached, so this weakens it without refuting it. About half the searches stop at max_found = 100; raising that cap was not tested.
- Run with `cd arc && cargo run --release -- deep [eval]` (`ARC_DEEP_NODES`, `ARC_DEEP_MS`).

## ARC-AGI v5 (done): primitives picked from training failures

- The question: v4 said the bottleneck is DSL coverage. Do new primitives, chosen only from unsolved training tasks, raise evaluation accuracy?
- Method: I sorted the 216 unsolved tasks of training folds 0-2 by how output differs from input, then looked at the grids of about 190 of them. Rough family counts (some tasks fit two): lines and paths drawn from points or objects about 20, stamps around pixels or objects about 15, counting or histogram outputs about 14, crop by rule about 14, tiling or scaling by rule about 14, object moves and assembly about 14, pattern or period continuation about 11, region fill by rule about 11, per-object recolor by a property the keys lack about 10, symmetry completion about 6, split-grid broadcast about 5. The dev fold and the evaluation set were not opened.
- Added, in the existing style and priced by the same MDL bits: `UpscaleN` (upscale by the number of colors), `BboxFill(c)`, `Dedup` (drop repeated rows and columns), `CropCorner(corner, h, w)`, `PeriodTile(axis)` (continue a band with its period), `FillLines(c)` (empty rows and columns), `Swap` (swap two colors), `SymOr(k)` (fill background from a flipped or rotated copy), `ColorCount(k)` (colors sorted by count), a learned `Stamp` finisher (a 5x5 stamp per object color and size; each stamp must be seen on 2 or more objects), `Mirror(5)` (rotation quad), select criterion 8 (the only symmetric object) and recolor key 12 (largest / smallest / other). Each has a unit test. These are the large families with cheap ops. Paths, moves, counting and assembly need more than one primitive each and were not attempted.
- Measurement is now deterministic: `ARC_NODES=100000` replaces the 1.5 s budget. "Before" is the v4 code under the same budget.

| | before (v4 DSL) | v5 DSL |
|---|---|---|
| training (400), MDL, 2 attempts | 106 (26.5%) | **134 (33.5%)** |
| training folds 0-2 (300, ops picked here) | 83 | 109 |
| training-dev fold 3 (100, not looked at) | 23 | 25 |
| evaluation (400), run once, MDL | 12.0% (v2, 1.5 s) / 12.5% (v4, 300k nodes) | **15.2% (61)**; learned search and ranking 15.5% (62) |
| evaluation, sleep mode @1000 nodes | 42 (v3 report) | 51 (12.8%) |
| library primitives accepted (train / eval) | 0 / 0 | 0 / 0 |

- Every new op solves at least one training task, so none was dropped. Training solves by op (fewest-bits correct program): `CropCorner` 8 (2013d3e2, 39a8645d, 445eab21, 44f52bb0, 5bd6f4ac, 662c240a, d10ecb37, de1cd16c), `Dedup` 4 (2dee498d, 746b3537, 90c28cc7, eb5a1d5d), `PeriodTile` 4 (44f52bb0, 662c240a, caa06a1f, d8c310e9), `BboxFill` 3 (3aa6fb7a, 60b61512, 6d75e8bb), `FillLines` 3 (2dc579da, 6f8cd79b, c1d99e64), `Swap` 3 (b94a9452, d5d6de2d, f76d97a5), `SymOr` 3 (496994bd, e3497940, f25ffba3), `ColorCount` 3 (b9b7f026, f8b3ba0a, f8ff0b80), `UpscaleN` 2 (ac0a08a4, b91ae062), `Mirror(5)` 2 (46442a0e, 7fe24cdd), key 12 2 (6455b5f5, a61f2674), criterion 8 1 (72ca375d), `Stamp` 1 (a9f96cdd).
- Some of these are lucky fits, not the rule: for example 44f52bb0 and de1cd16c by `CropCorner > ColorMap`. Two tasks solved before are lost (48d8fb45, 794b24be): more ops fill the 100-program cap before the right program is found.
- Generalization is weak. The gain is +26 on the folds the ops were picked from, but only +2 on the dev fold. Evaluation gains 3 points over v2 (61 vs 48-51 tasks). `Swap` is used in 6 evaluation solves. Every other new op is used in at most 2.
- The learned prior still pays. On evaluation, nodes to the first hit fall from a geo-mean of 182 to 97, and coverage at the full budget is 196 instead of 177.
- Library learning still accepts nothing. 2-op chains now recur (`PeriodTile > CropCorner(*)`, `Gravity(3) > CropCorner(*)`, `CropBbox > CropCorner(*)`), but each still costs +12 to +16 bits. v3's lesson holds: no abstraction pays for its body until programs get longer and more varied.
- Precision is still the weak point: 177 of 400 evaluation tasks have a consistent program, but only 61 are right. Over-fitting `Local` tables still pad coverage.
- Runtime on 8 threads, shared machine: training about 65 s (both search orders), evaluation about 3.5 min, sleep about 9.5 min (training) and 6.5 min (evaluation). Sleep's time-budget column still uses 1.5 s; its node columns are exact.
- Run with `cd arc && ARC_NODES=100000 cargo run --release -- [train|eval]` and `cargo run --release -- sleep [eval]`.

## Next stages

Done since this list was first written: a teacher loop (L7/L7b: Haiku lessons, one Opus revision) and a shared concept layer (stage 12).

1. U1-U5, one learned core instead of hand modules: a small predictive world model (recurrent net, trained only on the agent's own life plus teacher words) that predicts frames, push outcomes and the next teacher word. U1: does it match L4 + L8 physics? U2: sleep replays keyframes into it (forgetting vs plain online). U3: planning inside the model vs BFS. U4: naming and two-word phrases as word prediction. U5: curiosity as learning progress.
2. Agent L9: pick the box by planning (box goals 35-41% vs 62-85% when the object is handed over).
3. L8 fix: keep L4's own "did it move" decision; redo the prediction verdict on new seeds.
4. Recognition: held-out acceptance in sleep; continual encoder learning; matched k-means ablation.
5. ARC: generalization (dev fold only +2 in v5) and ranking precision (177 fit, 61 right).
