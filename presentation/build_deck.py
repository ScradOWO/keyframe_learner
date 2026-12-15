"""Build the 10-slide project presentation with DeckCraft.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-15. CS 7170 Advanced Perception.

    python3 presentation/build_deck.py            # writes presentation/Open-World-Keyframe-Detection.pptx

Writes DeckCraft commands (positions in points on a 960 x 540 slide) and runs `deckcraft-cli run`. Every number on the
slides comes from docs/results/comparison.csv, docs/results/keyframe_counts.csv, docs/results/coco/*.md or
eval/published/CITATIONS.md; the speaker notes name the source of each.
"""
import json
import os
import subprocess
import sys
import tempfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Open-World-Keyframe-Detection.pptx")

INK, SLATE, LIGHT, LINE = "#14213D", "#5B6B7A", "#EEF3F6", "#D5DEE5"
TEAL, AMBER, CORAL, NAVY, GRAY = "#1A9E8F", "#D98E1F", "#D9573A", "#3D5A80", "#98A6B3"
TEAL_T, AMBER_T, CORAL_T = "#E3F4F1", "#FBF0DE", "#FBE6E0"
FONT = "Arial"
N_SLIDES = 10

cmds = []


def c(cmd, params=None):
    """Queue one DeckCraft command."""
    cmds.append(cmd if params is None else f"{cmd}={json.dumps(params, ensure_ascii=False)}")


def text(rect, s, size=14, bold=False, color=INK, align="left", anchor="top", italic=False):
    """A text box with one style for all of its text."""
    c("insert.textBox", {"rect": rect, "text": s})
    c("format.font", {"family": FONT})
    c("format.size", {"size": size})
    c("format.color", {"color": color})
    if bold:
        c("format.bold", {"on": True})
    if italic:
        c("format.italic", {"on": True})
    c("format.align", {"align": align})
    c("format.anchor", {"anchor": anchor})
    c("format.margins", {"left": 0, "right": 0, "top": 0, "bottom": 0})
    c("format.autofit", {"mode": "none"})


def box(rect, fill, preset="roundRect", line=None, s=None, size=13, bold=False, color=INK, align="center",
        anchor="middle", radius=None):
    """A filled shape, optionally with centred text."""
    c("shape.insert", {"preset": preset, "rect": rect, **({"text": s} if s else {})})
    c("shape.fill", {"color": fill} if fill else {"none": True})
    c("shape.line", {"color": line, "width": 1} if line else {"none": True})
    if preset == "roundRect":
        c("shape.adjust", {"index": 0, "value": radius if radius is not None else 9000})
    if s:
        c("format.font", {"family": FONT})
        c("format.size", {"size": size})
        c("format.color", {"color": color})
        if bold:
            c("format.bold", {"on": True})
        c("format.align", {"align": align})
        c("format.anchor", {"anchor": anchor})
        c("format.margins", {"left": 8, "right": 8, "top": 4, "bottom": 4})


def tag(x, y, s, fill, color="#FFFFFF", w=None):
    """The deck's motif: a detector-style label tag."""
    w = w or 20 + 7.4 * len(s)
    box([x, y, w, 20], fill, preset="rect", s=s, size=10, bold=True, color=color)
    c("format.margins", {"left": 4, "right": 4, "top": 0, "bottom": 0})


def picture(path, rect):
    c("insert.picture", {"path": path, "rect": rect})


def header(n, kicker, kicker_fill, title):
    """A light content slide: kicker tag, title and slide number."""
    c("slide.new", {"layout": "blank"})
    c("design.background", {"color": "#FFFFFF"})
    tag(40, 26, kicker, kicker_fill)
    text([40, 52, 880, 40], title, size=28, bold=True)
    text([860, 512, 60, 16], f"{n} / {N_SLIDES}", size=9, color=SLATE, align="right")


def footnote(s):
    text([40, 508, 800, 22], s, size=9, color=SLATE)


def table(rect, rows, widths, size=11, fills=None, bold_rows=(0,), header_fill=INK, row_h=None):
    """A table: header row on ink with white text, optional per-row fills, horizontal rules."""
    c("insert.table", {"rows": len(rows), "cols": len(rows[0]), "rect": rect})
    for r, row in enumerate(rows):
        for k, v in enumerate(row):
            c("text.set", {"cell": [r, k], "text": v})
    c("table.style", {"style": "none"})
    c("format.font", {"family": FONT})
    c("format.size", {"size": size})
    c("format.color", {"color": INK})
    for k, wd in enumerate(widths):
        c("table.columnWidth", {"col": k, "width": wd})
    if row_h:
        for r in range(len(rows)):
            c("table.rowHeight", {"row": r, "height": row_h})
    c("table.cellMargins", {"left": 6, "right": 6, "top": 3, "bottom": 3})
    c("table.cellAlign", {"anchor": "middle"})
    c("table.cellFill", {"color": header_fill, "cells": [[0, k] for k in range(len(rows[0]))]})
    for r, f in (fills or {}).items():
        c("table.cellFill", {"color": f, "cells": [[r, k] for k in range(len(rows[0]))]})
    c("table.borders", {"which": "insideH", "color": LINE, "width": 0.75})
    c("table.borders", {"which": "bottom", "color": LINE, "width": 0.75})
    for r in bold_rows:
        for k in range(len(rows[0])):
            c("text.edit", {"cell": [r, k]})
            c("text.selectAll")
            c("format.bold", {"on": True})
            if r == 0:
                c("format.color", {"color": "#FFFFFF"})
            c("text.exit")


def chart(kind, rect, cats, series, title, legend=None, palette=None):
    c("insert.chart", {"type": kind, "rect": rect, "categories": cats, "series": series})
    opts = {"title": title, "legend": legend, "dataLabels": True, "gridlines": False, "textColor": SLATE}
    if palette:
        opts["palette"] = palette
    c("chart.options", opts)


def notes(s):
    c("slide.notes", {"text": s})


def crop_panels(name, tmp):
    """The two photo panels of a docs/detections figure, without its baked-in title and caption."""
    im = Image.open(os.path.join(ROOT, "docs", "detections", name + ".jpg"))
    w, h = im.size
    out = []
    for k, box_ in enumerate(((36, 157, 676, h - 54), (700, 157, 1340, h - 54))):
        p = os.path.join(tmp, f"{name}-{'ab'[k]}.jpg")
        im.crop(box_).save(p, quality=92)
        out.append(p)
    return out


def build(tmp):
    zebra = crop_panels("zebra", tmp)
    frisbee = crop_panels("dog-frisbee", tmp)
    pizza = crop_panels("pizza", tmp)
    monitor = crop_panels("monitor", tmp)

    c("file.new", {"blank": True})
    c("design.colors", {"colors": {"dk1": INK, "lt1": "#FFFFFF", "dk2": "#2B3A55", "lt2": LIGHT, "accent1": TEAL,
                                   "accent2": GRAY, "accent3": NAVY, "accent4": AMBER, "accent5": CORAL,
                                   "accent6": "#6C8EAD", "hlink": TEAL, "folHlink": NAVY}})
    c("design.fonts", {"major": FONT, "minor": FONT})
    c("file.properties", {"title": "Open-World Keyframe Detection",
                          "author": "Atharva Keskar, Romit Basak, Darshan Kedari"})

    # ---------------------------------------------------------------------------------------------------------------
    # 1. Title
    # ---------------------------------------------------------------------------------------------------------------
    c("slide.new", {"layout": "blank"})
    c("design.background", {"color": INK})
    tag(40, 60, "CS 7170 ADVANCED PERCEPTION · FINAL PROJECT", AMBER, color=INK)
    text([40, 110, 520, 110], "Open-World Keyframe Detection", size=40, bold=True, color="#FFFFFF")
    text([40, 236, 500, 110],
         "A detector that names familiar objects, says “unknown” to unfamiliar ones and learns new classes "
         "over time, using frozen vision models and a small memory trained without gradients.",
         size=16, color="#CADCFC")
    text([40, 420, 500, 20], "Atharva Keskar · Romit Basak · Darshan Kedari", size=14, bold=True, color="#FFFFFF")
    text([40, 444, 500, 18], "Northeastern University · December 15, 2026", size=11, color="#CADCFC")
    text([600, 58, 300, 16], "After task 1 (20 known classes)", size=11, color="#CADCFC")
    picture(zebra[0], [600, 78, 300, 200])
    text([600, 298, 300, 16], "After task 2 (40 known classes)", size=11, color="#CADCFC")
    picture(zebra[1], [600, 318, 300, 200])
    notes("ATHARVA · 0:00–0:45\n\n"
          "Imagine a detector that knows what a horse is and sees a zebra for the first time. On the left, after "
          "learning 20 classes, it finds the animal and says honestly that it does not know the name. After we "
          "teach it 20 more classes, the same box from the same test photo is called zebra.\n\n"
          "That is our six-week project: an open-world detector where only a small memory learns, and the big "
          "vision models stay frozen. We will cover the problem, the benchmark, what the memory stores, how it "
          "compares with baselines and published detectors, and what happens when training labels are wrong.\n\n"
          "Source: docs/detections/zebra.jpg, COCO 449406, reference checkpoints seed 0. Photo La Malula, CC BY 2.0.")

    # ---------------------------------------------------------------------------------------------------------------
    # 2. Context
    # ---------------------------------------------------------------------------------------------------------------
    header(2, "CONTEXT", NAVY, "The problem: open-world object detection")
    text([40, 104, 880, 44],
         "A standard detector is trained once on a fixed list of classes. Anything else is forced into one of "
         "them, and adding a class means retraining. Open-world detection (Joseph et al., CVPR 2021) asks for "
         "three things at once:", size=14, color=SLATE)
    cards = [(TEAL, "1", "Name what it knows", "Label the objects of every class it has learned so far."),
             (AMBER, "2", "Say “unknown” otherwise", "Flag an unfamiliar object instead of giving it a wrong, "
                                                       "familiar name."),
             (NAVY, "3", "Learn new classes later", "Add classes when their labels arrive, without retraining and "
                                                     "without losing the old ones.")]
    for k, (col, num, head, body) in enumerate(cards):
        x = 40 + k * 300
        box([x, 162, 280, 150], LIGHT, radius=6000)
        box([x + 16, 178, 32, 32], col, preset="ellipse", s=num, size=15, bold=True, color="#FFFFFF")
        text([x + 60, 183, 210, 24], head, size=16, bold=True)
        text([x + 16, 222, 250, 80], body, size=14, color=INK)
    box([40, 330, 880, 166], TEAL_T, radius=5000)
    text([60, 346, 470, 18], "OUR HYPOTHESIS", size=11, bold=True, color=TEAL)
    text([60, 368, 470, 116],
         "A memory of compact class summaries, called keyframes, over frozen SAM and DINOv2 features can do all "
         "three with no gradient training, while storing a small fraction of what keeping every past example "
         "would take.", size=16, color=INK)
    stats = [("80", "classes"), ("4", "tasks"), ("389k", "training boxes"), ("9,119", "test images")]
    for k, (big, small) in enumerate(stats):
        x, y = 570 + (k % 2) * 170, 346 + (k // 2) * 72
        text([x, y, 160, 36], big, size=28, bold=True, color=TEAL)
        text([x, y + 36, 160, 18], small, size=12, color=SLATE)
    notes("ATHARVA · 0:45–1:45\n\n"
          "Normal detectors live in a closed world: a fixed label list chosen before training. In the real world, a "
          "robot or a camera keeps meeting objects nobody labeled. Open-world object detection, introduced by "
          "Joseph and colleagues at CVPR 2021, asks for three abilities at once: label the known classes, flag "
          "everything else as unknown, and later learn new classes without forgetting the old ones.\n\n"
          "Most published systems retrain a whole detector with gradients and keep a buffer of old images to "
          "limit forgetting. We asked a different question: can a small memory, learned without gradients on "
          "top of frozen foundation models, do the same job, and how much of the past does it need to keep?\n\n"
          "We built the whole pipeline: proposals and features for 389,421 labeled training boxes, the Rust "
          "memory, seven comparison methods, and an evaluation on 9,119 test images with the official evaluator.\n\n"
          "Sources: README.md (data counts), eval/published/CITATIONS.md (ORE).")

    # ---------------------------------------------------------------------------------------------------------------
    # 3. Benchmark and tasks
    # ---------------------------------------------------------------------------------------------------------------
    header(3, "BENCHMARK", NAVY, "What a task is: the M-OWODB benchmark")
    text([40, 102, 880, 40],
         "M-OWODB, the standard benchmark from ORE, splits 80 PASCAL VOC and COCO classes into four tasks. Each "
         "task brings new training images in which only its 20 new classes are labeled.", size=14, color=SLATE)
    tasks = [("TASK 1", "PASCAL VOC classes", "person, car, dog, horse, chair, tv monitor …", 1, "37,594"),
             ("TASK 2", "Outdoor, animals, accessories, appliances", "truck, zebra, giraffe, umbrella, backpack, "
                                                                      "microwave …", 2, "109,847"),
             ("TASK 3", "Sports and food", "frisbee, skis, kite, baseball bat, pizza, apple …", 3, "109,291"),
             ("TASK 4", "Indoor, electronics, kitchen", "laptop, keyboard, cup, fork, bed, book …", 4, "132,689")]
    for k, (t, head, ex, known, n) in enumerate(tasks):
        x = 40 + k * 225
        box([x, 150, 205, 238], LIGHT, radius=5000)
        tag(x + 14, 164, t, TEAL)
        text([x + 14, 194, 178, 40], head, size=14, bold=True)
        text([x + 14, 238, 178, 56], ex, size=12, color=SLATE)
        for s in range(4):
            box([x + 14 + s * 45, 304, 41, 12], TEAL if s < known else AMBER, preset="rect")
        text([x + 14, 322, 186, 18], f"{20 * known} known · {80 - 20 * known} unknown", size=12, bold=True)
        text([x + 14, 344, 186, 36], f"{n} labeled training boxes", size=12, color=SLATE)
        if k < 3:
            box([x + 207, 258, 16, 20], NAVY, preset="rightArrow")
    rules = [("Training", "Only the new task's 20 classes are labeled. Earlier classes are never relabeled; "
                          "later classes appear in the images unlabeled."),
             ("Testing", "The same 9,119 images after every task. An object of a class not yet introduced must "
                         "come out as “unknown”."),
             ("Scoring", "ORE's official evaluator: known-class mAP50, unknown recall, and how much accuracy on "
                         "the first 20 classes is lost.")]
    for k, (head, body) in enumerate(rules):
        x = 40 + k * 300
        text([x, 404, 280, 18], head, size=13, bold=True, color=NAVY)
        text([x, 424, 280, 70], body, size=12, color=INK)
    notes("ATHARVA · 1:45–2:50\n\n"
          "The professor asked what a task means, so here it is concretely. M-OWODB is the standard open-world "
          "benchmark from the ORE paper. It takes 80 classes and introduces them in four tasks of 20. Task 1 is "
          "the 20 PASCAL VOC classes, learned from VOC images. Tasks 2, 3 and 4 add COCO classes: outdoor objects, "
          "animals and appliances, then sports and food, then indoor, electronics and kitchen objects.\n\n"
          "A new task means new training images where only that task's 20 classes have boxes. Old classes are "
          "not labeled again, and future classes appear in the photos without labels. That is what makes it "
          "hard: the learner must keep old classes without seeing their labels again, and must not swallow "
          "future objects into a known class.\n\n"
          "The test set stays the same 9,119 images every time. After task 1, 60 classes are unknown; after task "
          "4, everything is known. The bars show that progression: teal known, amber unknown. We use the "
          "published split files and ORE's own evaluation code, so our numbers are comparable with the papers.\n\n"
          "Sources: pipeline/common.py (class order), docs/results/keyframe_counts.csv (training boxes per task), "
          "docs/eval_protocol.md.")

    # ---------------------------------------------------------------------------------------------------------------
    # 4. Pipeline
    # ---------------------------------------------------------------------------------------------------------------
    header(4, "METHOD", TEAL, "From photo to label: only the memory learns")
    stages = [("Photo", "one test image", LIGHT, INK, None),
              ("SAM ViT-B", "proposes about 95 boxes · frozen", LIGHT, INK, None),
              ("DINOv2 ViT-B/14", "768 numbers per crop · frozen", LIGHT, INK, None),
              ("Keyframe memory", "Rust, no gradients · learns", TEAL, "#FFFFFF", None),
              ("Output", "class name or “unknown”", "#FFFFFF", INK, AMBER)]
    for k, (head, sub, fill, col, line) in enumerate(stages):
        x = 40 + k * 184
        box([x, 104, 160, 62], fill, line=line, radius=6000)
        text([x + 8, 112, 144, 20], head, size=14, bold=True, color=col, align="center")
        text([x + 8, 134, 144, 28], sub, size=11, color=col, align="center")
        if k < 4:
            box([x + 164, 126, 16, 18], NAVY, preset="rightArrow")
    text([40, 186, 270, 16], "After task 1: horse is the closest class", size=12, bold=True)
    picture(zebra[0], [40, 206, 270, 180])
    text([330, 186, 270, 16], "After task 2: zebra keyframes exist", size=12, bold=True)
    picture(zebra[1], [330, 206, 270, 180])
    table([40, 398, 560, 84],
          [["Same test box", "Cheapest keyframe", "Cost", "Cutoff", "Output"],
           ["After task 1", "horse", "723 bits", "639 bits", "unknown"],
           ["After task 2", "zebra (group B)", "363 bits", "580 bits", "zebra"]],
          [110, 150, 100, 100, 100], size=12)
    box([624, 186, 296, 296], LIGHT, radius=4000)
    text([644, 202, 256, 20], "How the decision is made", size=15, bold=True)
    text([644, 230, 256, 240],
         "Every keyframe charges a cost in bits to describe the crop; a better fit costs fewer bits.\n\n"
         "The cheapest keyframe gives the label.\n\n"
         "If even that costs more than a cutoff, the box is “unknown”. The cutoff is set on held-out "
         "calibration images so 95% of known objects pass.", size=13)
    footnote("Same SAM box and DINOv2 features both times (COCO 449406). Photo: La Malula, CC BY 2.0.")
    notes("ATHARVA · 2:50–3:50\n\n"
          "Here is the pipeline. SAM proposes about 95 boxes per image. We crop each box and DINOv2 turns the crop "
          "into 768 numbers. Both networks are frozen: we never train them. Only the keyframe memory learns, and "
          "it learns without gradients.\n\n"
          "Follow the zebra. After task 1 the memory knows 20 classes. Its cheapest keyframe is horse, at 723 "
          "bits, but the cutoff is 639 bits, so the answer is unknown, which is correct. After task 2 the memory "
          "has zebra keyframes. Zebra group B describes the same crop in 363 bits, under the new cutoff of 580, so "
          "the answer is zebra.\n\n"
          "Bits are a description length: how many bits the keyframe needs to encode the crop. Fewer bits means a "
          "better fit. The cutoff comes from calibration images that are never used for training or testing.\n\n"
          "Sources: demo/reference/kf/main/state1.kfm and state2.kfm, demo/reference/metrics.csv, "
          "docs/detections/predictions.csv. Boxes per image from docs/pilot_report.tex.")

    # ---------------------------------------------------------------------------------------------------------------
    # 5. What the memory stores
    # ---------------------------------------------------------------------------------------------------------------
    header(5, "METHOD", TEAL, "What the memory stores: keyframes, not examples")
    box([40, 102, 400, 300], LIGHT, radius=4000)
    text([56, 114, 368, 18], "Two keyframes of one class (2D sketch of 256 dimensions)", size=11, color=SLATE)
    for (cx, cy, w, h, rot, col, name) in ((150, 250, 200, 70, -25, TEAL, "zebra, group A"),
                                           (320, 270, 150, 56, 30, NAVY, "zebra, group B")):
        c("shape.insert", {"preset": "ellipse", "rect": [cx - w / 2, cy - h / 2, w, h]})
        c("shape.fill", {"color": col, "transparency": 0.75})
        c("shape.line", {"color": col, "width": 1.25})
        c("shape.rotate", {"deg": rot})
        box([cx - 4, cy - 4, 8, 8], INK, preset="ellipse")
        text([cx - 60, cy + h / 2 + 18, 120, 16], name, size=11, bold=True, color=col, align="center")
    c("shape.freeform", {"points": [[150, 250], [228, 214]]})
    c("shape.line", {"color": INK, "width": 1.5, "tail": "triangle"})
    text([200, 168, 200, 30], "center + main directions of variation", size=11, color=INK)
    text([56, 362, 368, 34], "Learned counts: horse 1 · zebra 2 · umbrella 3 · cup 4 · person 5 keyframes",
         size=11, color=SLATE)
    text([464, 102, 456, 20], "Stored for each keyframe", size=15, bold=True)
    table([464, 128, 456, 150],
          [["Part", "Size"],
           ["class label", "1 byte"],
           ["center (anchor)", "256 numbers"],
           ["up to 16 directions of variation", "16 × 256 numbers"],
           ["spread along each direction, plus one for the rest", "17 numbers"]],
          [330, 126], size=12)
    text([464, 284, 456, 18], "≈ 8.7 KB per keyframe, plus one shared 768→256 projection (0.39 MB)", size=12,
         bold=True, color=TEAL)
    for k, (big, small, col) in enumerate((("137 keyframes", "for 80 classes after task 4", TEAL),
                                           ("1.58 MB", "vs 598.5 MB to keep every training crop", NAVY))):
        x = 464 + k * 232
        text([x, 318, 224, 36], big, size=26, bold=True, color=col)
        text([x, 356, 224, 36], small, size=12, color=SLATE)
    rules = [("Grow only when it pays", "A new keyframe is added only if it saves more bits than its own "
                                        "numbers cost (minimum description length)."),
             ("Freeze after each task", "Keyframes are split or merged, then frozen. Later tasks never edit them; "
                                        "they only add new ones."),
             ("Drop the crops", "Training crops are not kept. Their optional 16-number codes (12.5 MB) are not "
                                "needed to score.")]
    for k, (head, body) in enumerate(rules):
        x = 40 + k * 300
        text([x, 418, 280, 18], head, size=13, bold=True, color=TEAL)
        text([x, 438, 280, 60], body, size=12)
    notes("ATHARVA · 3:50–5:00\n\n"
          "The professor asked us to be clear about what the memory stores. A keyframe is a summary of one group "
          "of similar crops with the same label. It stores the label, a center of 256 numbers, up to 16 "
          "directions along which that group varies, and how spread out the group is along each direction and "
          "in every other direction. Picture a flattened ellipse in feature space. That is about 8.7 kilobytes. "
          "One projection from 768 to 256 numbers is shared by all keyframes.\n\n"
          "A class can own several keyframes. Zebra got two groups, umbrella three, cup four, person five. A new "
          "keyframe is only created when it saves more bits on the data than it costs to store, so the memory "
          "grows with variety, not with volume. At the end of each task keyframes are split or merged and then "
          "frozen; later tasks never change them.\n\n"
          "After all four tasks the reference memory has 137 keyframes and needs 1.58 megabytes. Keeping every "
          "training crop instead, as nearest neighbour does, needs 598.5 megabytes. The training crops themselves "
          "are thrown away.\n\n"
          "Sources: memory/src/lib.rs (record_bytes), docs/results/keyframe_counts.csv, "
          "docs/results/comparison.csv (bytes, 2 bytes per number), docs/results/README.md (deltas 14.04 MB "
          "with vs 1.58 MB without). The ellipse picture is a sketch, not plotted data.")

    # ---------------------------------------------------------------------------------------------------------------
    # 6. Internal baselines
    # ---------------------------------------------------------------------------------------------------------------
    header(6, "RESULTS · SAME PIPELINE", CORAL, "Against standard continual-learning baselines")
    text([40, 98, 880, 36],
         "Every method labels the same SAM boxes from the same DINOv2 features on the same 9,119 test images, "
         "scored by ORE's evaluator. Only the part that learns changes.", size=13, color=SLATE)
    methods = [("Keyframes, K=256 (ours)", "1.6 MB", 8.55, 0.78, True),
               ("Keyframes, K=768 (ours)", "9.6 MB", 10.48, 1.86, True),
               ("Replay at the same budget", "1.5 MB", 6.98, 12.23, False),
               ("Streaming LDA", "1.3 MB", 10.26, 2.52, False),
               ("1-NN, keeps every crop", "599 MB", 9.76, 2.51, False),
               ("Joint retraining, all data", "599 MB", 11.33, 1.46, False),
               ("Fine-tuning, no memory", "0.1 MB", 1.02, 23.72, False)]
    text([40, 140, 220, 16], "Method", size=11, bold=True, color=SLATE)
    text([250, 140, 60, 16], "Memory", size=11, bold=True, color=SLATE, align="right")
    text([330, 140, 260, 16], "Task 4 mAP50 (higher is better)", size=11, bold=True, color=SLATE)
    text([630, 140, 290, 16], "AP lost on first 20 classes, task 1→4 (lower is better)", size=11, bold=True,
         color=SLATE)
    for k, (name, mb, m, loss, ours) in enumerate(methods):
        y = 164 + k * 38
        if ours:
            box([36, y - 2, 888, 34], TEAL_T, preset="rect")
        text([40, y + 7, 210, 18], name, size=13, bold=ours)
        text([250, y + 7, 60, 18], mb, size=13, color=SLATE, align="right")
        box([330, y + 6, 230 * m / 12, 18], TEAL if ours else GRAY, preset="rect")
        text([336 + 230 * m / 12, y + 7, 50, 18], f"{m:.2f}", size=12, bold=ours)
        box([630, y + 6, 240 * loss / 24, 18], TEAL if ours else (CORAL if loss > 10 else GRAY), preset="rect")
        text([636 + 240 * loss / 24, y + 7, 50, 18], f"{loss:.2f}", size=12, bold=ours)
    box([40, 446, 436, 54], TEAL_T, radius=6000,
        s="Least forgetting of any method: 0.78 AP points lost, against 12.23 for replay with the same 1.5 MB.",
        size=12, align="left")
    box([490, 446, 430, 54], LIGHT, radius=6000,
        s="Within 1.2–2.8 mAP50 points of the methods that keep all 599 MB of training crops.", size=12,
        align="left")
    footnote("Keyframes and replay: mean of 3 seeds (SD ≤ 0.10). Others: 1 run. Memory at 2 bytes per stored number; "
             "shared SAM and DINOv2 not counted.")
    notes("ROMIT · 5:00–6:30\n\n"
          "Is this a standard baseline or internal testing? These are the standard continual-learning baselines, "
          "which we implemented on exactly the same boxes and features, so the only difference is the classifier.\n\n"
          "Left: detection quality after task 4. mAP50 averages precision over all 80 classes, where a detection "
          "counts if the class is right and the box overlaps the true box by at least half. Right: how many AP "
          "points the first 20 classes lost between task 1 and task 4. That is forgetting.\n\n"
          "Fine-tuning a linear head with no memory forgets everything: 23.7 points lost. Replay keeps a buffer "
          "of old examples at our memory size and still loses 12.2. Our reference memory loses 0.78, the least of "
          "any method. Methods that keep all 599 megabytes of crops, nearest neighbour and joint retraining, score "
          "1.2 to 2.8 points higher. Streaming LDA is a strong, small baseline: 10.26 at 1.3 megabytes. The wider "
          "keyframe memory reaches 10.48 but needs 9.6 megabytes.\n\n"
          "Source: docs/results/comparison.csv and docs/results/README.md.")

    # ---------------------------------------------------------------------------------------------------------------
    # 7. Published comparison
    # ---------------------------------------------------------------------------------------------------------------
    header(7, "RESULTS · PUBLISHED", CORAL, "Against published detectors on the same benchmark")
    text([40, 98, 880, 36],
         "Same M-OWODB split files and the same ORE evaluator, so these are comparable as whole systems. They do "
         "not isolate the memory: the published methods train their whole detector.", size=13, color=SLATE)
    table([40, 142, 600, 238],
          [["Detector", "How it is built", "T1 mAP50", "T4 mAP50", "Unknown recall T1 / T2 / T3"],
           ["ORE (CVPR 2021)", "trained Faster R-CNN", "56.0", "25.3", "4.9 / 2.9 / 3.9"],
           ["OW-DETR (CVPR 2022)", "trained Deformable DETR", "59.2", "27.8", "7.5 / 6.2 / 5.7"],
           ["PROB (CVPR 2023)", "trained Deformable DETR", "59.5", "31.5", "19.4 / 17.4 / 19.6"],
           ["CAT (CVPR 2023)", "trained Deformable DETR", "60.0", "29.9", "23.7 / 19.1 / 24.4"],
           ["Ours, K=256", "frozen SAM + DINOv2, keyframes", "20.5", "8.6", "12.0 / 14.8 / 6.2"],
           ["Ours, K=768", "same, wider memory", "22.6", "10.5", "17.0 / 15.3 / 10.6"]],
          [154, 150, 62, 62, 172], size=12, fills={5: TEAL_T, 6: TEAL_T}, bold_rows=(0, 5, 6))
    box([660, 142, 260, 112], CORAL_T, radius=5000)
    text([676, 154, 230, 18], "Known classes: far behind", size=14, bold=True, color=CORAL)
    text([676, 176, 230, 74], "They train the whole detector on the images. We train nothing in SAM or DINOv2 and "
                              "never refine SAM's boxes, so box quality caps our mAP.", size=12)
    box([660, 268, 260, 112], TEAL_T, radius=5000)
    text([676, 280, 230, 18], "Unknown objects: competitive", size=14, bold=True, color=TEAL)
    text([676, 302, 230, 74], "The wider memory finds more unknown objects than ORE and OW-DETR at every task, "
                              "but fewer than PROB and CAT.", size=12)
    box([40, 440, 880, 52], LIGHT, radius=6000,
        s="Same benchmark, different systems: the gap measures whole detectors, not the memory alone. Inside our "
          "own pipeline, slide 6 is the fair comparison.", size=13, align="left")
    text([40, 396, 880, 40],
         "Unknown recall: the share of annotated objects from not-yet-introduced classes that the detector boxes "
         "and labels “unknown”.", size=12, color=SLATE)
    footnote("Published: ORE without EBUI as reported in OW-DETR, PROB and CAT; PROB and CAT Table 1. Ours: mean of 3 "
             "seeds. Sources: eval/published/CITATIONS.md, docs/results/comparison.csv.")
    notes("ROMIT · 6:30–7:45\n\n"
          "How do we compare with other published results on this data set? These four detectors are the "
          "standard references on M-OWODB. We use the same split files and the same ORE evaluation code, so the "
          "numbers line up.\n\n"
          "On known classes we are far behind: 20.5 mAP50 after task 1 against 56 to 60, and 8.6 to 10.5 after "
          "task 4 against 25 to 32. The main reason is the design: they train a full detector end to end, "
          "including box regression. We train nothing in SAM or DINOv2 and never adjust SAM's boxes, so a box "
          "that is slightly off can never be fixed.\n\n"
          "On unknown objects the picture is better. The wider memory flags 17, 15 and 11 percent of unknown "
          "objects across tasks 1 to 3, more than ORE and OW-DETR at every task, though less than PROB and CAT, "
          "which train a dedicated objectness model. So these gaps measure the whole system, not the memory "
          "alone.\n\n"
          "Sources: eval/published/CITATIONS.md and docs/results/comparison.csv.")

    # ---------------------------------------------------------------------------------------------------------------
    # 8. Examples across tasks
    # ---------------------------------------------------------------------------------------------------------------
    header(8, "EXAMPLES", CORAL, "What changes from one task to the next")
    rows = [(frisbee, 160, "Task 2", "Task 3", "LEARNS A NAME", TEAL,
             "Task 2 calls the Frisbee a person. Once Task 3 adds frisbee, the same box gets the right name, and "
             "the dog keeps its label."),
            (pizza, 180, "Task 2", "Task 3", "UNKNOWN → KNOWN", AMBER,
             "The pizza is found in Task 2 but correctly flagged unknown, since pizza is a Task 3 class. Task 3 "
             "names it."),
            (monitor, 160, "Task 3", "Task 4", "A NEW CLASS STEALS A BOX", CORAL,
             "The monitor keyframes stay frozen, but Task 4's keyboard keyframes describe this crop more cheaply, so "
             "the top box becomes keyboard.")]
    for k, (imgs, w, ta, tb, t, col, body) in enumerate(rows):
        y = 104 + k * 132
        picture(imgs[0], [40, y, w, 120])
        picture(imgs[1], [40 + w + 12, y, w, 120])
        x = 420
        text([x, y + 6, 300, 16], f"{ta}  →  {tb}", size=11, bold=True, color=SLATE)
        tag(x, y + 26, t, col)
        text([x, y + 54, 500, 64], body, size=14)
    text([40, 500, 840, 18], "Freezing guarantees that old keyframes never change, not that old predictions "
                             "never change.", size=13, bold=True, color=INK)
    notes("ROMIT · 7:45–8:45\n\n"
          "Three real test images, each before and after a task. Top: the Frisbee is called a person in task 2; "
          "after task 3 adds frisbee, the same box is named correctly and the dog keeps its label. Middle: the "
          "pizza is located in task 2 and flagged unknown, which is the correct open-world answer, and named in "
          "task 3.\n\n"
          "Bottom is a failure we want to be honest about. The monitor keyframes did not change, they are frozen. "
          "But task 4 added keyboard keyframes that happen to describe this crop more cheaply, so the top box "
          "became keyboard. A correct monitor box is still further down the list. So freezing protects what is "
          "stored, but new classes still compete with old ones. That is the forgetting you saw: small, but not "
          "zero.\n\n"
          "Sources: docs/detections/README.md and predictions.csv (COCO 139872, 66635 and the pizza image). Photos "
          "CC BY 2.0: Jon Evans; Ian D; see docs/detections/README.md for the pizza credit.")

    # ---------------------------------------------------------------------------------------------------------------
    # 9. Label noise and fewer labels
    # ---------------------------------------------------------------------------------------------------------------
    header(9, "LABEL QUALITY", NAVY, "What if training labels are wrong or missing?")
    text([40, 98, 880, 36],
         "A second experiment on annotated COCO crops (classification accuracy, not detection; earlier memory "
         "version). Wrong labels go into training only; test labels stay clean. Mean of 3 seeds.", size=13,
         color=SLATE)
    chart("column", [30, 138, 490, 300], ["Clean labels", "10% wrong", "20% wrong"],
          [{"name": "Keyframes", "values": [73.9, 71.9, 67.7]},
           {"name": "1-NN", "values": [67.9, 61.9, 55.6]},
           {"name": "Streaming LDA", "values": [63.3, 60.0, 55.1]},
           {"name": "Joint retraining", "values": [79.6, 78.7, 77.4]}],
          "Accuracy on the first 20 classes after task 4 (%)", legend="b")
    box([540, 138, 380, 116], LIGHT, radius=5000)
    text([556, 150, 350, 18], "Let the memory point at suspicious labels", size=14, bold=True, color=NAVY)
    text([556, 174, 350, 76],
         "It flags crops it can describe more cheaply under another label. Fixing the 10,000 most suspicious "
         "crops corrected 3,945 wrong labels: 67.7% → 71.6% (clean labels: 73.9%).", size=12)
    box([540, 268, 380, 170], LIGHT, radius=5000)
    text([556, 282, 350, 18], "Name clusters instead of every crop", size=14, bold=True, color=NAVY)
    text([556, 306, 350, 34], "Tasks 2–4: a teacher names each cluster from 5 examples. Accuracy over all 80 "
                              "classes:", size=12)
    table([556, 352, 348, 70],
          [["20 clusters", "40 clusters", "80 clusters", "every crop"],
           ["59.3%", "60.8%", "62.0%", "65.8%"]],
          [87, 87, 87, 87], size=11, header_fill=NAVY)
    text([40, 452, 880, 40],
         "The memory stays ahead of 1-NN and LDA at every noise level. Screening only filters or corrects incoming "
         "training crops; it never edits or deletes a frozen keyframe.", size=13, bold=True)
    footnote("Sources: docs/results/coco/noise_local.md (nearest-class noise), review_local.md and promote_local.md "
             "(Darshan Kedari, commit a4764f8).")
    notes("DARSHAN · 8:45–10:05\n\n"
          "Real labels are noisy, so I asked what happens when some training labels are wrong. This is a separate "
          "experiment on annotated COCO crops, so it measures classification accuracy, not detection, and it uses "
          "an earlier version of the memory. Wrong labels go only into training, by swapping a crop to the "
          "closest other class, which is the hardest kind of noise.\n\n"
          "With clean labels the memory keeps 73.9 percent of the first 20 classes after four tasks. With 20 "
          "percent wrong labels it keeps 67.7, ahead of nearest neighbour and streaming LDA. Joint retraining is "
          "best but stores all the data.\n\n"
          "Two ways to need fewer good labels. First, the memory can point at labels it disagrees with: a crop "
          "that another class explains in far fewer bits. If a person fixes the 10,000 most suspicious crops, "
          "3,945 wrong labels are corrected and accuracy climbs back to 71.6. Second, instead of labeling every "
          "crop, a teacher names clusters from five examples each; 80 clusters per task reach 62 percent against "
          "65.8 with every crop labeled.\n\n"
          "Important: this screening happens before a crop is learned. It never removes or edits anything already "
          "frozen in the memory.\n\n"
          "Sources: docs/results/coco/noise_local.md, review_local.md, promote_local.md.")

    # ---------------------------------------------------------------------------------------------------------------
    # 10. Conclusion
    # ---------------------------------------------------------------------------------------------------------------
    c("slide.new", {"layout": "blank"})
    c("design.background", {"color": INK})
    tag(40, 26, "CONCLUSION", AMBER, color=INK)
    text([40, 52, 880, 40], "What six weeks showed", size=28, bold=True, color="#FFFFFF")
    cols = [("WORKED", TEAL, ["Least forgetting of the 8 methods: 0.78 AP lost vs 12.23 for replay at the same "
                              "budget",
                              "1.6 MB instead of 599 MB of stored crops",
                              "More unknown objects found than ORE and OW-DETR"]),
            ("FELL SHORT", CORAL, ["Known mAP50 of 8.6–10.5 vs 25–32 for trained detectors: frozen boxes and crop "
                                   "features cap it",
                                   "New classes can take old objects' boxes",
                                   "Unknown precision is low (unknown AP50 0.4–3.0)"]),
            ("NEXT", AMBER, ["Pool DINOv2 features inside each mask instead of re-encoding crops",
                             "Ask a person only about the crops the memory flags",
                             "Set the unknown cutoff per class so new classes are not rejected"])]
    for k, (head, col, items) in enumerate(cols):
        x = 40 + k * 300
        box([x, 116, 280, 250], "#1F2E4F", radius=5000)
        tag(x + 16, 134, head, col, color=INK if col == AMBER else "#FFFFFF")
        text([x + 16, 170, 248, 186], "\n".join(items), size=15, color="#FFFFFF")
        c("format.bullets", {"on": True, "char": "•", "color": col})
        c("format.paragraph", {"spaceAfter": 10, "indentLeft": 14, "indentFirst": -14})
    text([40, 410, 600, 50], "Questions?", size=36, bold=True, color="#FFFFFF")
    text([640, 428, 280, 20], "Code, results and demo: final submission README", size=11, color="#CADCFC",
         align="right")
    notes("DARSHAN · 10:05–10:45\n\n"
          "To sum up the six weeks. What worked: the memory forgot the least of all eight methods, it needs 1.6 "
          "megabytes instead of 599, and it finds more unknown objects than ORE and OW-DETR.\n\n"
          "What fell short: known-class mAP is well below detectors that train end to end, because frozen SAM "
          "boxes and crop features limit it. New classes can still take boxes from old ones, and unknown "
          "predictions are often imprecise.\n\n"
          "Next steps: pool DINOv2 features inside each mask rather than re-encoding crops, ask a person only "
          "about crops the memory flags, and calibrate the unknown cutoff per class so newly learned classes are "
          "not rejected as unknown. Thank you, we are happy to take questions.\n\n"
          "Sources: docs/results/comparison.csv and README.md.")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        build(tmp)
        path = os.path.join(tmp, "deck.txt")
        with open(path, "w") as f:
            f.write("\n".join(cmds) + "\n")
        subprocess.run(["deckcraft-cli", "run", "--cmd-file", path, "--save", OUT], check=True)
    print(OUT)


if __name__ == "__main__":
    main()
