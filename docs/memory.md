# The keyframe memory

Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-29. CS 7170 Advanced Perception.

The memory is a Rust crate in `memory/` (binary `kfmem`). It was adapted from `src/manifold.rs` at the repository root, which
stays unchanged as the reference. Python reaches it through `baselines/keyframe.py`, so it is run, thresholded and scored
exactly like the baselines (`docs/baselines.md`).

## What it stores

A **keyframe** is a small patch of one class in a shared object space: an anchor, up to r principal directions, a variance
along each direction and one variance off the patch (probabilistic PCA). An example that a keyframe explains is a
**P-frame**, stored as r coefficients relative to that keyframe. Inference uses only the keyframes. The coefficients (the
deltas) go to a separate file and can be dropped, and storage is reported both ways (`bytes`, `bytes_with_deltas`).

The **object space** is K-dimensional (K = 32, 64 or 256). Its axes come from a PCA fitted once on unlabelled SAM
proposals of task-1 training images, with every image in the test or calibration lists left out. After that the axes
never change, because frozen keyframes are stored in their coordinates. The basis (768 x K plus the mean) is counted in the
memory's bytes. `--kf-K 768` skips the projection: rows are only centred, nothing is dropped, only the mean is stored, and the
gate rule then uses the in-space z alone. Each row also carries the squared length the projection dropped. One isotropic term, shared by every
keyframe, charges for it. It never changes which class wins, but it makes regions off the object space expensive, which
helps flag unknowns.

## Learning a task (`kfmem step`)

Rows of the task's classes arrive in random order (seeded). For each row x of class c:

1. Find c's cheapest open keyframe. If x is within that keyframe's routing gate (the mean plus 3 standard deviations of
   its members' code lengths), x joins it as a P-frame. A keyframe refits when its member count doubles.
2. Otherwise x waits in c's pending pool.
3. When the pool reaches 40 rows, or the task ends, the pool is resolved:
   - If c has no open keyframe yet, the pool becomes c's first keyframe for this task. A class needs one keyframe to be
     labelled at all, so this one is always created.
   - Otherwise a candidate keyframe is fitted to the pool and kept only if the description-length test below passes.
     If it fails, the pool's rows join their cheapest open keyframes.

After the last row, **sleep** works on each class in parallel. It folds keyframes with fewer than 20 members into their
nearest neighbour. It splits a patch in two (2-means) whenever total bits drop, and merges nearest pairs whenever total bits
drop. Then it compresses every member to its coefficients and freezes the keyframes. Frozen keyframes are set aside before
sleep starts. No later task or sleep refits, merges or splits them, and they never take new members. More data for an old
class only adds keyframes beside them.

`--kf-growth one` keeps one keyframe per class (the ablation). `--kf-growth gate` restores the old rule, where an example
the gate rejects becomes a new keyframe at once. That option exists for a later comparison.

## Per-class offsets (`--kf-bias`, experimental)

New keyframes can encode an old class's regions more cheaply than that class's own frozen keyframes do. When that happens,
old-class boxes get labelled as the new class even though no frozen keyframe changed. `--kf-bias` adds one offset in bits
per class to counter this:

1. After each task, `kfmem sample` draws pseudo-examples from the saved keyframes (200 per class, shared among a class's
   keyframes by member count). Each keyframe is a probabilistic PCA model, so this needs no stored examples and works the
   same with the deltas dropped.
2. The memory scores those pseudo-examples. `keyframe.fit_offsets` then moves each class's offset by
   log2(wanted share / predicted share) until the pseudo-examples are labelled in their true proportions. It is a fixed-point
   prior adjustment, not gradient training.
3. Scores become minus bits plus the offset. The offsets are refitted after every task, while the keyframes stay frozen. They
   add one stored number per seen class, which `bytes` includes. The run names carry `_bias`.

On the smoke run the pseudo-examples were already labelled correctly 99.98% of the time before any offset was fitted. A
keyframe's own samples always fit that keyframe well, so they cannot show it taking over another class's real boxes, and
the offsets barely moved.

`--kf-bias cal` fits the same offsets on real data instead: the calibration boxes of the classes seen so far, in the
memory's `tune` step, which every method already runs on those boxes after each task. It reads no test images and no
labels of future classes. Rows record accuracy on those boxes before and after the fit, split into old and new classes
(`kf_cal_old_acc_before` and the like). The run names carry `_calbias`. `--kf-bias` with no value still means `pseudo`.

The offsets are added to the scores every threshold rule reads (`--rules`), so `--kf-bias cal` can be combined with
any rule. That combination has not been run yet.

## The description-length test

Costs are in bits. q is the number of bits charged per stored number. It is 16, what an f16 really costs, so description
length matches actual storage.

- A keyframe's own parameters cost `q * (K + r*K + r + 1)`.
- A member x of keyframe k costs `bits_k(x) - log2(n_k / n_c) + q*r`. That is its PPCA code length, the bits to say which
  of the class's keyframes it uses, and its r stored coefficients.
- A candidate keyframe fitted to the pool P is kept only if

  `dL = q * (K + r*K + r + 1) + sum over x in P of [cost under the candidate - cost under the best open keyframe] < 0`

Sleep uses the same costs. A split is kept only when the two halves cost fewer bits in total than the patch did. So every
keyframe after a class's first one in a task is backed by a drop in total bits, and a test checks this from the creation
log.

## Scoring (`kfmem score`)

When a keyframe freezes, it also stores the mean and standard deviation of its members' code lengths. `kfmem score
--z-out FILE` uses them to write, per class, the z-score of the row under the class's closest keyframe. The gate threshold
rule reads it (`docs/baselines.md`). These two numbers never change the scores themselves.

The score of class c for a row is minus the bits of c's cheapest keyframe (code length, plus the share term, plus the
off-space term). It is `-inf` for classes with no keyframe. The label is the class with the fewest bits. There is no
unknown head. A proposal whose best score falls below the unknown threshold is reported as unknown (`docs/baselines.md`).

## Tests (`cargo test --release` in `memory/`)

These cover the CLAUDE.md invariants:
- frozen keyframes are byte-identical after a later task and sleep, even when that task brings more data of an old class
- scores are bit-identical with and without the deltas
- every keyframe after a class's first has a logged `dL < 0`, and a pool that the existing keyframes already explain is
  rejected
- scores are finite for seen classes and bit-identical across repeat runs and thread counts
- a task file holding a class outside the task's classes is refused

`tests/test_baselines.py` covers the Python side: the object space reads only task-1 training images, the projection keeps
the dropped length, the memory classifies separable data, and a task with a later class is refused.

## Running it

```
cd memory && cargo build --release        # or sbatch scripts/slurm/memory_build.sbatch on Explorer
sbatch --account=cs7170.202710 scripts/slurm/baselines.sbatch --methods keyframe --kf-K 64 --kf-r 16 --kf-growth dl \
    --objectness geom --obj-keep 1.0 --obj-alpha 0,0.25,0.5,0.75,1 --tasks 4 --name kf_full
```

Each run keeps the memory's states, one per task (`kf/main/state<t>.kfm` and `deltas<t>.kfd`), and the object space
(`kf/object_space.npz`) in its results folder. File formats: `docs/cache_format.md`.
