# Open-World Keyframe Detection

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 15, 2026

Allow 10 minutes 45 seconds for the talk, 3 minutes for questions and 1 minute 15 seconds for transitions or extra discussion.

## 1. Open-World Keyframe Detection

**Atharva Keskar  ·  0:00–0:40**

Imagine a detector that knows what a horse is. Today it sees a zebra for the first time. Ideally, it should tell us an object is there and admit it has no name for it yet. Tomorrow, after we label a few examples, it should recognize a zebra and still recognize a horse.

We wanted to know how much of the past we actually need to save to do that. Our starting point was a small learner for image classification.

### Sources

[Keyframe design](../docs/memory.md)

## 2. Our first keyframes tracked which switches fired

**Atharva Keskar  ·  0:40–1:55**

The original learner classified one image at a time. We wanted to update a memory directly when somebody supplied a label. Each switch looked at a small, fixed mix of input values. The 256 strongest responses turned on. A keyframe stored the label and how often each switch fired.

Here are four switches out of the 8,192. Suppose we have two labeled examples of a dog and the learner accepts both into the same group. The first and fourth switches fire both times. The middle two each fire once. The last row shows the resulting frequencies. A new image gets a lower coding cost when its pattern agrees with those frequencies.

During learning, a weak match or a conflicting label could create a new keyframe. As we moved to detection, we wanted a better way to represent how similar objects vary together.

### Sources

The four-switch example illustrates the original design with made-up inputs. Slide 3 shows the trained memory.

## 3. What the keyframe stores

**Atharva Keskar  ·  1:55–3:30**

Here are three actual entries we read from the memory after the second task. The number on the left of each row tells us where it sits in the saved file. The horse group covers 994 crops. Look at the two zebra rows. They share a class label, but the model found two groups with different centers and different patterns of variation. A and B are just names we gave the two groups for this diagram.

Each dot is an anchor. The two numbers you see in each row are the first two of its 256 coordinates. The oval comes from the 16 directions the learner found using principal component analysis and the variance it saved. A longer oval means more variation in that direction. We projected the groups into two dimensions so we can see them. The detector uses all 256 dimensions and also accounts for information lost during projection.

During learning, a familiar crop can be stored as a short offset. Poor matches wait together. Once a class has a group, an extra group has to save more bits than it costs to store. At the end of a task we merge or split groups when that saves space, then freeze them. We can discard individual offsets for inference.

The diamond is an actual test crop. Romit will show how we scored it.

### Sources

Task 2 reference checkpoint, [state2.kfm](../demo/reference/kf/main/state2.kfm), K=256, q=16, seed 0. One-based record positions 13, 40 and 41. See [lib.rs](../memory/src/lib.rs), record_bytes, and [keyframe_counts.csv](../docs/results/keyframe_counts.csv). The chart uses the plane through these three anchors. The axes follow the line between zebra centers and the perpendicular toward horse, rotated for readability. Ellipses show one standard deviation of the projected fitted covariance. They are not decision boundaries. The test point comes from COCO 449406, proposal (107, 102, 309, 276).

## 4. How the detector labels an object

**Romit Basak  ·  3:30–4:45**

Follow the zebra across the top. SAM proposes a box. We crop around that box with a little extra context. DINOv2 turns the crop into 768 numbers. These are the first three, rounded. Both networks stay frozen. In the reference run, we project those features onto 256 dimensions and compare the crop to every group in memory. Fewer bits mean a better fit.

Read the first row. The first 20 classes include horse. It is the closest match, but 723 bits exceeds the cutoff of 639. The answer is unknown.

Now we add 20 more classes using separate training images. We use exactly the same test box and features. Zebra A costs 486 bits. Zebra B wins at 363 bits, below the new cutoff of 580. The predicted class is zebra. Both groups have the same label. We calibrate each cutoff to accept 95 percent of known calibration crops. We then rank detections and suppress duplicate boxes.

### Sources

La Malula, Zebra ii, CC BY 2.0, https://www.flickr.com/photos/marcelag/2803472112/ . Original and cropped view. COCO 449406, SAM box (107, 102, 309, 276), q0_test shard 64. Reference K=256 q=16 seed 0. Costs and cutoffs rounded to whole bits from [state1.kfm](../demo/reference/kf/main/state1.kfm), [state2.kfm](../demo/reference/kf/main/state2.kfm) and [metrics.csv](../demo/reference/metrics.csv). Predictions verified against [predictions.csv](../docs/detections/predictions.csv).

## 5. Detection results after four tasks

**Romit Basak  ·  4:45–6:20**

We evaluated all methods on 9,119 test images. By task four the learner has seen all 80 classes. Read the first numeric column as detection quality. A correct detection needs the right class and a box that overlaps the annotated object by more than half the combined area. We rank detections, trace precision against recall, and average the area under that curve across classes. A score of ten does not mean ten objects out of a hundred.

The middle column measures how much performance dropped on the original twenty classes. Smaller is better. At a similar budget, replay lost over twelve points and the reference lost less than one.

The wider version kept all 768 dimensions and made new groups cheaper to create. It used about 98 percent less memory than storing every example. Streaming LDA came close using much less memory, and joint training had the highest detection score. We ran keyframes and replay with three seeds and the other methods once.

### Sources

[comparison.csv](../docs/results/comparison.csv) and [eval_protocol.md](../docs/eval_protocol.md). K=256 uses q=16. K=768 uses q=4. AP loss compares the same original classes at tasks 1 and 4. Budget excludes shared encoders.

## 6. Why an old prediction can change

**Romit Basak  ·  6:20–7:25**

The top box on the left covers the monitor. On the right, after we add keyboards, a nearly identical box gets the keyboard label. The monitor keyframes stayed frozen. The new class simply won the competition for this crop. A correct monitor detection still appears further down the list. This is one reason freezing the memory does not eliminate forgetting.

There is also a limit to unknown detection. In the first task the wider memory found about seventeen percent of annotated unknown objects as unknown. The zebra was a success, but many objects are missed or get a familiar name. We rely on SAM for box quality, and DINOv2 may have encountered these categories during pretraining.

Darshan will explain what happens when we learn from imperfect labels.

### Sources

[predictions.csv](../docs/detections/predictions.csv), image 66635. Ian D, Wireless keyboard and mouse, CC BY 2.0, https://www.flickr.com/photos/ian_d/256415658/ . Cropped reference predictions. Unknown recall from [comparison.csv](../docs/results/comparison.csv).

## 7. What happens when labels are wrong?

**Darshan Kedari  ·  7:25–9:05**

For this separate study we supplied annotated COCO crops. We could then ask how often each method got the class right without including errors from finding the object. The percentages here are classification accuracy. We used an earlier version of the keyframe memory and a different class order.

We changed labels only in the training data. In the harder condition we picked the closest other class in the current task by comparing feature vectors with class means. Matching positive proposals followed the object's changed label. Calibration and test labels stayed clean.

Read across the keyframe row. With clean training, it still got about 74 out of every 100 original-class crops right after four tasks. At 20 percent noise, that fell to about 68. Joint training did better, but needed all past examples. We also built a screen to flag examples when memory strongly disagrees with the given label. We have tested its behavior in code and have no benchmark claim for it.

### Sources

Darshan Kedari, [noise study](../docs/results/coco/noise_local.md), first table, nearest rows. Clean replication in [clean_bytes.csv](../docs/results/coco/clean_bytes.csv). Noisy cells are archived means across three seeds.

## 8. How many examples need a label?

**Darshan Kedari  ·  9:05–10:45**

In the last experiment we asked what would happen if a person could label a handful of examples in each group. We used the true labels to identify which objects belonged to each new task, then hid the class names. We grouped the crops by similarity. A simulated teacher inspected up to five examples per cluster. The most common label became the name for every member. These clusters are a way to supply training labels. They are separate from the keyframes the learner builds afterward.

With twenty clusters per task the final accuracy was 59.3 percent. Forty clusters gave 60.8 percent. The clean reference was 65.8 percent. More clusters can separate different objects, and they also give the teacher more examples to inspect. This experiment cannot separate those effects.

Our clearest result is that a small set of frozen keyframes preserved earlier classes well at a fixed memory budget. Finding unfamiliar objects is still difficult. A useful next step is to test whether asking for a label when the memory is unsure helps. We have time for questions.

### Sources

[promote_local.md](../docs/results/coco/promote_local.md), all seen objects after Task 4, keyframe row only. Ground truth is one run. Each teacher setting averages three runs. See [README.md](../docs/results/coco/README.md) for limitations.
