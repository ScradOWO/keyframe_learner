# How keyframe memory works

**Atharva Keskar, Romit Basak, Darshan Kedari** · CS 7170 Advanced Perception · December 14, 2026

See the [real image gallery](../detections/README.md) for side-by-side detections from the saved checkpoints.

## 1. When can the detector name an object?

![A potted plant, backpack, apple and laptop become known in tasks 1, 2, 3 and 4 respectively.](class-order.svg)

Imagine the same desk with a plant and a laptop in every task. In task 1 the correct outputs are “potted plant” and “unknown.” In task 4 the detector can name both. The [benchmark class order](../../pipeline/common.py) determines when each label becomes available. A correct prediction still depends on the proposed box and its score.

## 2. Why does direction matter?

![Two surfboard crops are equally far from the anchor. Only the crop along the usual direction of variation falls inside the acceptance region.](keyframe-score.svg)

An ordinary distance to the center gives A and B a tie. A keyframe also remembers which directions vary most. A two-unit move along a common direction costs less than the same move across it.

In this toy example the keyframe covers half the class, which costs one bit to specify. With variances 4 and 0.25, the score in bits is `1 + (u²/4 + v²/0.25)/(2 ln 2)`. Try A at (2, 0) and B at (0, 2). The real detector compares all groups and uses a cutoff calibrated on held-out data.

## 3. When should the learner add a group?

![An umbrella example compares two possible savings with the 69,904-bit cost of an additional keyframe.](growth.svg)

Suppose folded umbrellas fit the existing group poorly. A second group must save enough bits across the pending crops to cover its own parameters. The savings here are hypothetical. The [growth rule](../memory.md#the-description-length-test) charges 16 bits per value in the reference run. The checkpoint stores float32 values, so this charge is a modeling choice.

At the end of a task the learner can split or merge groups before freezing them. Inference uses the frozen groups and can discard the individual crop coefficients.

## 4. What did the model actually keep?

![The reference model used one keyframe for apples, two for pizzas, three for umbrellas and four for cups.](learned-groups.svg)

The reference model saw 43 more apple crops than pizza crops, yet it kept twice as many keyframes for pizza. Training volume alone does not determine the number of groups. The saved counts cannot tell us whether the umbrella groups correspond to open or folded umbrellas.

The [Task 4 checkpoint](../../demo/reference/kf/main/state4.kfm) for seed 0 contains 137 keyframes across 80 classes. The [complete count table](../results/keyframe_counts.csv) lists each group's membership in checkpoint order, separated by vertical bars. Each bar in the figure spans one class, so compare widths within a row.

For a hands-on comparison with nearest neighbor and class means, download the project and open the [interactive demo](../memory_demo.html) in a browser.
