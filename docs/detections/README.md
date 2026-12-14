# Detection results on real test images

**Atharva Keskar, Romit Basak, Darshan Kedari** · CS 7170 Advanced Perception · December 14, 2026

Each pair shows the same COCO val2017 photo from the M-OWODB test split, scored by two [reference checkpoints](../../demo/reference/README.md). The model sees the same cached SAM boxes and DINOv2 features both times. As it learns more classes, the winning label or the highest-ranked box can change.

**Teal** marks a correct known label, **amber** marks an unknown prediction and **coral** marks a wrong known label. Each box shows the model's prediction and ranking score. The score combines the distance from the unknown cutoff with objectness. A score of 0.90 does not mean a 90% chance of being correct.

These are selected examples of learning, retention and mistakes. Each panel shows the highest-ranked one or two detections after non-maximum suppression. See the [full benchmark](../results/README.md) for accuracy across the entire test set.

## The detector learns to name the Frisbee

![Task 2 predicts dog and person. Task 3 predicts dog and frisbee.](dog-frisbee.jpg)

The dog stays correctly labeled. The second box covers a Frisbee, which the detector calls a person until Task 3.

## An unknown animal becomes a zebra

![Task 1 predicts unknown. Task 2 predicts zebra.](zebra.jpg)

The same box earns the label “zebra” as soon as the class enters the vocabulary.

## The pizza gets a label in Task 3

![Task 2 predicts unknown. Task 3 predicts pizza.](pizza.jpg)

The detector already locates the pizza in Task 2. It learns the name in Task 3.

## The top box fits the clock more closely

![Task 3 predicts unknown. Task 4 predicts clock.](clock.jpg)

Task 4 ranks a tighter box around the left clock first. Both boxes came from the same set of proposals. The clock on the right is outside this top prediction.

## Two boxes, two sandwiches

![Task 2 predicts unknown and unknown. Task 3 predicts sandwich and sandwich.](sandwiches.jpg)

Both proposals start as unknown. The next checkpoint labels each sandwich separately.

## A bench mistaken for a sofa

![Task 1 predicts sofa. Task 2 predicts bench.](bench.jpg)

The first checkpoint guesses a familiar class instead of rejecting the bench. The second gets the label right.

## The cat keeps its label across four tasks

![Task 1 predicts cat. Task 4 predicts cat.](cat.jpg)

The highest-ranked box stays on the cat with all four checkpoints, even as the vocabulary grows from 20 to 80 classes.

## The monitor box gets relabeled as a keyboard

![Task 3 predicts tvmonitor. Task 4 predicts keyboard.](monitor.jpg)

The top box overlaps the monitor more than the keyboard. Task 4 calls it a keyboard. A better monitor detection still appears at rank 3.

## Check the predictions

[Download the predictions](predictions.csv) for the three highest-ranked boxes per image at **all four tasks**. Rows with `shown=1` appear above. Coordinates use the original image pixels. The closest annotation is the non-crowd box with the highest intersection over union (IoU). For overlaps above 0.5, the expected label is the annotated class if introduced by that task, or unknown otherwise. This per-box check can match several proposals to the same object. The [benchmark evaluator](../eval_protocol.md) handles duplicates separately.

The [reference run](../../demo/reference/README.md) uses seed 0, K = 256, q = 16, raw:s95 and objectness weight 0.5. We checked the labels, coordinates and displayed scores with [the demo's prediction function](../../scripts/keyframe_demo.py) using the original test cache. To try a photo yourself, follow the [photo demo instructions](../../README.md#run-detection-on-a-photo) with its 12-digit COCO filename and `--top 3`. Running SAM and DINOv2 again on different hardware can change proposals or scores.

## Photo credits

The original photographs are licensed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). We arranged each photograph in two panels and added boxes, predictions, scores and captions. Each link opens the photographer's original on Flickr.

| COCO val2017 ID | Photograph | Photographer |
|---|---|---|
| 000000139872 | [Meg loves her frisbee](https://www.flickr.com/photos/jonevans/260183330/) | Jon Evans |
| 000000449406 | [Zebra ii](https://www.flickr.com/photos/marcelag/2803472112/) | La Malula |
| 000000360393 | [IMG_7479](https://www.flickr.com/photos/film_fatale/6533098435/) | film_fatale |
| 000000233139 | [Old clock shop.](https://www.flickr.com/photos/mujitra/6449253229/) | MIKI Yoshihito. (#mikiyoshihito) |
| 000000438226 | [Racioppi's Kitchen, Red Bank, NJ](https://www.flickr.com/photos/flickr4jazz/2437066575/) | flickr4jazz |
| 000000322829 | [Anglesey Abbey, Lode 17-08-10](https://www.flickr.com/photos/yaketyyakyak/4923653485/) | Dave Catchpole |
| 000000284623 | [cat in sink](https://www.flickr.com/photos/consumerist/3697788816/) | Consumerist Dot Com |
| 000000066635 | [Wireless keyboard and mouse](https://www.flickr.com/photos/ian_d/256415658/) | Ian D |
