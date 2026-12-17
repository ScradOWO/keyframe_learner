"""Build the 10-slide project presentation with DeckCraft.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-15. CS 7170 Advanced Perception.

    python3 presentation/build_deck.py            # writes presentation/Open-World-Keyframe-Detection.pptx
    Set KF_TALK_NOTES to a local Markdown output path to save the script separately.

Writes DeckCraft commands (positions in points on a 960 x 540 slide) and runs `deckcraft-cli run`. Every number on the
slides comes from docs/results/comparison.csv, docs/results/keyframe_counts.csv, docs/results/coco/*.md or
eval/published/CITATIONS.md; the separate speaker notes give the sources. Allow about 11 minutes for the talk.
"""

import csv
import json
import math
import random
import os
import subprocess
import sys
import tempfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Open-World-Keyframe-Detection.pptx")

BLACK, PANEL, HEAD, LINE = "#000000", "#F2F2F2", "#E0E0E0", "#BFBFBF"
TEAL, AMBER, CORAL, NAVY, GRAY = "#1A9E8F", "#D98E1F", "#D9573A", "#3D5A80", "#A6A6A6"  # data colours only
FONT = "Arial"
N_SLIDES = 10

cmds = []
speaker_notes = []


def c(cmd, params=None):
    """Queue one DeckCraft command."""
    cmds.append(cmd if params is None else f"{cmd}={json.dumps(params, ensure_ascii=False)}")


def text(rect, s, size=14, bold=False, align="left", anchor="top"):
    """A black text box with one style for all of its text."""
    c("insert.textBox", {"rect": rect, "text": s})
    c("format.font", {"family": FONT})
    c("format.size", {"size": size})
    c("format.color", {"color": BLACK})
    if bold:
        c("format.bold", {"on": True})
    c("format.align", {"align": align})
    c("format.anchor", {"anchor": anchor})
    c("format.margins", {"left": 0, "right": 0, "top": 0, "bottom": 0})
    c("format.autofit", {"mode": "none"})


def box(rect, fill, preset="rect", line=None, s=None, size=13, bold=False, align="left", anchor="middle"):
    """A filled shape, optionally with black text."""
    c("shape.insert", {"preset": preset, "rect": rect, **({"text": s} if s else {})})
    c("shape.fill", {"color": fill} if fill else {"none": True})
    c("shape.line", {"color": line, "width": 1} if line else {"none": True})
    if s:
        c("format.font", {"family": FONT})
        c("format.size", {"size": size})
        c("format.color", {"color": BLACK})
        if bold:
            c("format.bold", {"on": True})
        c("format.align", {"align": align})
        c("format.anchor", {"anchor": anchor})
        c("format.margins", {"left": 10, "right": 10, "top": 6, "bottom": 6})


def picture(path, rect):
    """Insert the image at the supplied slide coordinates."""
    c("insert.picture", {"path": path, "rect": rect})


def slide(n, title):
    """A white slide with its title and number."""
    c("slide.new", {"layout": "blank"})
    c("design.background", {"color": "#FFFFFF"})
    if title:
        text([40, 30, 880, 40], title, size=28, bold=True, align="center")
    text([860, 512, 60, 16], f"{n} / {N_SLIDES}", size=9, align="right")


def table(rect, rows, widths, size=12, bold_rows=(0,), shade_rows=()):
    """A table: grey header row, optional grey rows, black text, thin horizontal rules."""
    c("insert.table", {"rows": len(rows), "cols": len(rows[0]), "rect": rect})
    for r, row in enumerate(rows):
        for k, v in enumerate(row):
            c("text.set", {"cell": [r, k], "text": v})
    c("table.style", {"style": "none"})
    c("format.font", {"family": FONT})
    c("format.size", {"size": size})
    c("format.color", {"color": BLACK})
    for k, wd in enumerate(widths):
        c("table.columnWidth", {"col": k, "width": wd})
    c("table.cellMargins", {"left": 6, "right": 6, "top": 3, "bottom": 3})
    c("table.cellAlign", {"anchor": "middle"})
    all_cells = lambda r: [[r, k] for k in range(len(rows[0]))]
    c("table.cellFill", {"color": HEAD, "cells": all_cells(0)})
    for r in shade_rows:
        c("table.cellFill", {"color": PANEL, "cells": all_cells(r)})
    c("table.borders", {"which": "insideH", "color": LINE, "width": 0.75})
    c("table.borders", {"which": "bottom", "color": LINE, "width": 0.75})
    for r in bold_rows:
        for k in range(len(rows[0])):
            c("text.edit", {"cell": [r, k]})
            c("text.selectAll")
            c("format.bold", {"on": True})
            c("text.exit")


def bullets(rect, items, size=14):
    """A black bulleted list."""
    text(rect, "\n".join(items), size=size)
    c("format.bullets", {"on": True, "char": "•", "color": BLACK})
    c("format.paragraph", {"spaceAfter": 8, "indentLeft": 14, "indentFirst": -14})


def notes(s):
    """Collect speaker notes separately for rehearsals."""
    speaker_notes.append(s)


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
    """Assemble the ten slides using temporary crops of the archived detections."""
    pizza = crop_panels("pizza", tmp)
    monitor = crop_panels("monitor", tmp)  # also cropped tighter on slide 10

    c("file.new", {"blank": True})
    c(
        "design.colors",
        {
            "colors": {
                "dk1": BLACK,
                "lt1": "#FFFFFF",
                "dk2": BLACK,
                "lt2": PANEL,
                "accent1": TEAL,
                "accent2": GRAY,
                "accent3": NAVY,
                "accent4": AMBER,
                "accent5": CORAL,
                "accent6": "#6C8EAD",
                "hlink": NAVY,
                "folHlink": NAVY,
            }
        },
    )
    c("design.fonts", {"major": FONT, "minor": FONT})
    c(
        "file.properties",
        {"title": "Open-World Keyframe Detection", "author": "Atharva Keskar, Romit Basak, Darshan Kedari"},
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 1. Title (Atharva)
    # ---------------------------------------------------------------------------------------------------------------
    slide(1, None)
    text([40, 150, 880, 20], "CS 7170 Advanced Perception · Final project", size=14, align="center")
    text([40, 186, 880, 60], "Open-World Keyframe Detection", size=44, bold=True, align="center")
    text(
        [130, 262, 700, 80],
        "An object detector that labels known classes, marks unfamiliar objects as unknown and learns new "
        "classes over time. The vision models are frozen. A small memory learns new classes without gradient "
        "updates.",
        size=17,
        align="center",
    )
    text(
        [40, 400, 880, 20], "Atharva Keskar, Romit Basak, Darshan Kedari", size=15, bold=True, align="center"
    )
    text([40, 426, 880, 18], "Northeastern University · December 15, 2026", size=13, align="center")
    notes(
        "ATHARVA · 0:00–0:25 (about 25 seconds)\n\n"
        "Our project is open-world keyframe detection. We built an object detector that does three things: it "
        "labels objects of classes it has learned, it labels objects of classes it has not learned as unknown, "
        "and it learns new classes over time.\n\n"
        "It uses two frozen models, SAM and DINOv2. A small memory learns the classes, and it makes no "
        "gradient updates. I will explain the problem and the method, Romit will explain the memory and how it "
        "compares with baselines, and Darshan will cover published results, label noise and our summary."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 2. Context (Atharva)
    # ---------------------------------------------------------------------------------------------------------------
    slide(2, "The problem: open-world object detection")
    text(
        [40, 84, 880, 50],
        "A standard detector is trained on a fixed list of classes. It cannot report an object outside that "
        "list, and adding a class means retraining it. Open-world object detection (Joseph et al., CVPR 2021) "
        "asks a detector to do three things:",
        size=14,
    )
    cards = [
        ("1. Label known classes", "Name every object whose class it has learned so far."),
        (
            "2. Mark unfamiliar objects as unknown",
            'Report "unknown" for an object of a class it has not learned, instead of a wrong class name.',
        ),
        (
            "3. Learn new classes later",
            "Add classes when their labels arrive, without retraining from "
            "scratch and without losing the old classes.",
        ),
    ]
    for k, (head, body) in enumerate(cards):
        x = 40 + k * 300
        box([x, 148, 280, 150], PANEL)
        text([x + 16, 162, 250, 40], head, size=15, bold=True)
        text([x + 16, 210, 250, 80], body, size=14)
    box([40, 316, 880, 176], PANEL)
    text([60, 330, 480, 20], "Our question", size=15, bold=True)
    text(
        [60, 356, 480, 126],
        "Can a memory of class summaries, called keyframes, built on frozen SAM and DINOv2 features and "
        "learned without gradients, do all three while storing much less than the training data?",
        size=15,
    )
    stats = [
        ("80", "classes"),
        ("4", "stages"),
        ("389,421", "labeled training boxes"),
        ("9,119", "test images"),
    ]
    for k, (big, small) in enumerate(stats):
        x, y = 580 + (k % 2) * 170, 332 + (k // 2) * 76
        text([x, y, 160, 36], big, size=28, bold=True)
        text([x, y + 36, 160, 18], small, size=12)
    notes(
        "ATHARVA · 0:25–1:25 (about 1 minute)\n\n"
        "A normal detector is trained once on a fixed list of classes. If it sees an object that is not on the "
        "list, it still has to pick one of its classes. To add a class, it has to be retrained.\n\n"
        "Open-world object detection, introduced by Joseph and colleagues at CVPR 2021, asks for three things. "
        "First, label the classes the detector knows. Second, report unknown for objects of classes it has not "
        "learned yet. Third, learn new classes later without forgetting the old ones.\n\n"
        "Published open-world detectors train the whole detector network with gradients. Our question was whether a small memory, learned without gradients on top of frozen "
        "models, can do the same three things while storing much less than the training data.\n\n"
        "We ran the full benchmark: 80 classes in 4 stages, 389,421 labeled training boxes and 9,119 test "
        "images.\n\n"
        "Sources: README.md (data counts), eval/published/CITATIONS.md (ORE)."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 3. Benchmark and tasks (Atharva)
    # ---------------------------------------------------------------------------------------------------------------
    slide(3, "How we tested it: 80 classes learned in four stages")
    text(
        [40, 84, 880, 40],
        'We used M-OWODB, the standard open-world benchmark from the ORE paper (it calls the stages "tasks"). '
        "The detector learns 80 classes in four stages of 20. Each stage adds new training images in which only "
        "its 20 new classes are labeled.",
        size=14,
    )
    tasks = [
        ("Stage 1", "PASCAL VOC classes", "person, car, dog, horse, chair, tv monitor …", 1, "37,594"),
        (
            "Stage 2",
            "Outdoor, animals, accessories, appliances",
            "truck, elephant, giraffe, umbrella, backpack, microwave …",
            2,
            "109,847",
        ),
        ("Stage 3", "Sports and food", "frisbee, skis, kite, baseball bat, pizza, apple …", 3, "109,291"),
        ("Stage 4", "Indoor, electronics, kitchen", "laptop, keyboard, cup, fork, bed, book …", 4, "132,689"),
    ]
    for k, (t, head, ex, known, n) in enumerate(tasks):
        x = 40 + k * 225
        box([x, 136, 205, 250], PANEL)
        text([x + 14, 148, 178, 20], t, size=15, bold=True)
        text([x + 14, 174, 178, 40], head, size=13, bold=True)
        text([x + 14, 218, 178, 56], ex, size=12)
        for s in range(4):
            box([x + 14 + s * 45, 290, 41, 12], TEAL if s < known else AMBER)
        text([x + 14, 308, 178, 18], f"{20 * known} known, {80 - 20 * known} unknown", size=12, bold=True)
        text([x + 14, 330, 178, 40], f"{n} labeled training boxes", size=12)
        if k < 3:
            box([x + 207, 250, 16, 20], BLACK, preset="rightArrow")
    text([40, 392, 600, 16], "Bars: teal = classes learned so far, orange = classes still unknown", size=11)
    rules = [
        (
            "Training",
            "Only the new stage's 20 classes are labeled. Earlier classes are not labeled again. "
            "Later classes appear in the images without labels.",
        ),
        (
            "Testing",
            "The same 9,119 test images after every stage. An object of a class that has not been "
            "introduced yet should be labeled unknown.",
        ),
        (
            "Scoring",
            "ORE's official evaluator gives mAP50 on known classes and unknown recall. We also "
            "report the AP lost on the first 20 classes.",
        ),
    ]
    for k, (head, body) in enumerate(rules):
        x = 40 + k * 300
        text([x, 418, 280, 18], head, size=14, bold=True)
        text([x, 440, 280, 64], body, size=12)
    notes(
        "ATHARVA · 1:25–2:30 (about 1 minute 5 seconds)\n\n"
        "This slide shows how we tested the detector. We used M-OWODB, the standard open-world benchmark from the "
        "ORE paper. The paper calls each stage a task; we say stage to avoid confusion. It "
        "has 80 classes, learned in four stages of 20, shown on the slide.\n\n"
        "A new stage means new training images in which only that stage's 20 classes have labels. Objects of "
        "earlier classes in those images are not labeled again, and objects of later classes appear without "
        "labels.\n\n"
        "The test set is the same 9,119 images after every stage. After stage 1, 60 classes are still unknown, so "
        "their objects should be labeled unknown. After stage 4, all 80 classes are known. We use the published "
        "split files and ORE's evaluation code, so our numbers can be compared with published results.\n\n"
        "Sources: pipeline/common.py (class order), docs/results/keyframe_counts.csv (training boxes per task), "
        "docs/eval_protocol.md."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 4. Pipeline (Atharva)
    # ---------------------------------------------------------------------------------------------------------------
    slide(4, "How one box is labeled")
    stages = [
        ("Photo", "one test image", PANEL, None),
        ("SAM ViT-B", "about 84 boxes per image (frozen)", PANEL, None),
        ("DINOv2 ViT-B/14", "768 numbers per box (frozen)", PANEL, None),
        ("Keyframe memory", "learns, without gradients", "#FFFFFF", BLACK),
        ("Output", "class name or unknown", PANEL, None),
    ]
    for k, (head, sub, fill, line) in enumerate(stages):
        x = 40 + k * 181
        box([x, 84, 156, 62], fill, line=line)
        text([x + 8, 92, 140, 20], head, size=14, bold=True, align="center")
        text([x + 8, 114, 140, 28], sub, size=11, align="center")
        if k < 4:
            box([x + 159, 106, 18, 18], BLACK, preset="rightArrow")
    text([40, 166, 270, 16], "After stage 2", size=12, bold=True)
    picture(pizza[0], [40, 186, 270, 180])
    text([330, 166, 270, 16], "After stage 3", size=12, bold=True)
    picture(pizza[1], [330, 186, 270, 180])
    table(
        [40, 382, 560, 90],
        [
            ["Same test box", "Lowest-cost keyframe", "Cost", "Cutoff", "Output"],
            ["After stage 2", "oven", "666 bits", "580 bits", "unknown"],
            ["After stage 3", "pizza", "491 bits", "582 bits", "pizza"],
        ],
        [110, 150, 100, 100, 100],
    )
    box([624, 166, 296, 306], PANEL)
    text([644, 182, 256, 20], "How the decision works", size=15, bold=True)
    bullets(
        [644, 212, 256, 250],
        [
            "Each keyframe gives a cost in bits for describing the box. A better fit costs fewer bits.",
            "The keyframe with the lowest cost gives the class name.",
            "If the lowest cost is above a cutoff, the output is unknown.",
            "The cutoff is set on separate calibration images so that 95% of known objects are accepted.",
        ],
        size=13,
    )
    text(
        [40, 480, 880, 24],
        "The 0.79 on each box is a ranking score, not a class confidence. The label comes from the bit costs in the table.",
        size=12,
    )
    notes(
        "ATHARVA · 2:30–3:30 (about 1 minute)\n\n"
        "This is the pipeline. SAM proposes about 84 boxes per image. Each box is cropped, and DINOv2 turns the "
        "crop into 768 numbers. SAM and DINOv2 are frozen. The memory learns class labels. A small objectness ranker, a logistic regression fitted once on stage 1 proposals and then frozen, helps rank the boxes for every method.\n\n"
        "Here is one box around a pizza, scored by the memory after stage 2 and after stage 3. Pizza is a stage 3 "
        "class. After stage 2, the lowest-cost keyframe belongs to oven, at 666 bits. The cutoff is 580 bits, so "
        "the output is unknown, which is the correct answer at that point. After stage 3, a pizza keyframe "
        "describes the same box in 491 bits, below the cutoff of 582, so the output is pizza.\n\n"
        "The two 0.79 values rank detections. They are rounded scores, not probabilities. Fewer bits mean a better fit. The cutoff "
        "is set on calibration images that are not used for training or testing, so that 95% of known objects "
        "are accepted.\n\n"
        "Sources: costs and cutoffs computed from demo/reference/kf/main/state2.kfm and state3.kfm and "
        "demo/reference/metrics.csv (raw:s95, alpha 0.5) for the fixed box of COCO 360393, (70, 60, 627, 400). "
        "The same procedure reproduces the zebra example (723 vs 639 bits, 363 vs 580). Predictions "
        "match docs/detections/predictions.csv. Boxes per image: 763,155 test proposals / 9,119 images (README.md)."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 5. What the memory stores (Romit)
    # ---------------------------------------------------------------------------------------------------------------
    slide(5, "What the memory stores")
    random.seed(3)
    groups = ((150, 196, 72, 22, -20), (320, 210, 46, 16, 30))  # centre x, y, long and short spread, angle

    def pt(g, u, v):
        """Rotate a local point into the coordinates of the slide."""
        cx, cy, _, _, a = g
        a = math.radians(a)
        return cx + u * math.cos(a) - v * math.sin(a), cy + u * math.sin(a) + v * math.cos(a)

    def marker(x, y, label):
        """Place a numbered circle at a query location."""
        box(
            [x - 8, y - 8, 16, 16],
            "#FFFFFF",
            preset="ellipse",
            line=BLACK,
            s=label,
            size=9,
            bold=True,
            align="center",
        )
        c("format.margins", {"left": 0, "right": 0, "top": 0, "bottom": 0})

    box([40, 84, 420, 240], PANEL)
    text([56, 94, 390, 18], "Training crops of one class (each dot is one crop)", size=12, bold=True)
    for g in groups:
        for _ in range(34):
            x, y = pt(g, random.gauss(0, g[2] * 0.5), random.gauss(0, g[3] * 0.5))
            box([x - 2.5, y - 2.5, 5, 5], "#595959", preset="ellipse")
    text([56, 290, 390, 30], "The crops are not stored after the stage.", size=12)
    box([466, 194, 28, 22], BLACK, preset="rightArrow")
    box([500, 84, 420, 240], PANEL)
    text([516, 94, 390, 18], "What is kept: 2 keyframes", size=12, bold=True)
    for k, (cx, cy, a1, a2, ang) in enumerate(groups):
        g = (cx + 460, cy, a1, a2, ang)
        col = TEAL if k == 0 else NAVY
        c("shape.insert", {"preset": "ellipse", "rect": [g[0] - a1 * 1.1, cy - a2 * 1.1, a1 * 2.2, a2 * 2.2]})
        c("shape.fill", {"color": col, "transparency": 0.8})
        c("shape.line", {"color": col, "width": 1.25})
        c("shape.rotate", {"deg": ang})
        box([g[0] - 3.5, cy - 3.5, 7, 7], BLACK, preset="ellipse")
        if k == 0:
            tip1, tip2 = pt(g, a1 * 1.1, 0), pt(g, 0, a2 * 1.1)
            for tip in (tip1, tip2):
                c("shape.freeform", {"points": [[g[0], cy], list(tip)]})
                c("shape.line", {"color": BLACK, "width": 1.5, "tail": "triangle"})
            marker(g[0] - 14, cy - 16, "1")
            marker(tip1[0] + 10, tip1[1] - 8, "2")
            edge = pt(g, -a1 * 1.1, 0)
            marker(edge[0] - 12, edge[1] + 4, "3")
            low = pt(g, a1 * 0.45, -a2 * 0.3)
            box([low[0] - 6, low[1] - 6, 12, 12], AMBER, preset="star5")
    box([868, 128, 12, 12], AMBER, preset="star5")
    text(
        [516, 256, 390, 62],
        "1 center    2 directions of variation    3 spread (size of the oval)\n"
        "Star: a new crop. Inside an oval: few bits. Far from every oval: many bits.\n"
        "A real keyframe has 256 dimensions and up to 16 directions.",
        size=11,
    )
    text([40, 338, 430, 20], "What each K=256 keyframe stores", size=14, bold=True)
    table(
        [40, 362, 430, 130],
        [
            ["Part", "Size"],
            ["1  center", "256 numbers"],
            ["2  directions of variation", "up to 16 × 256 numbers"],
            ["3  spread along each direction, plus one for all others", "up to 17 numbers"],
            ["label, rank and crop count", "13 bytes in budget"],
        ],
        [280, 150],
        size=11,
    )
    text([500, 338, 200, 30], "138 keyframes", size=24, bold=True)
    text([500, 370, 200, 30], "80 classes, mean of 3 runs", size=12)
    text([710, 338, 210, 30], "1.58 MB", size=24, bold=True)
    text([710, 370, 210, 30], "2 bytes per float, stage 4", size=12)
    bullets(
        [500, 400, 420, 104],
        [
            "We fit the projection once on unlabeled SAM proposals from stage 1 training images, then freeze it.",
            "Each class starts with one keyframe. We add another only if the bits saved on examples exceed its storage cost.",
            "After each stage, we freeze the new keyframes.",
        ],
        size=12,
    )
    notes(
        "ROMIT · 3:30–4:40 (about 1 minute 10 seconds)\n\n"
        "This slide shows what the memory keeps. On the left, each dot is one training crop of one class, 768 "
        "numbers from DINOv2. The memory does not keep these crops.\n\n"
        "On the right is what it keeps: here two keyframes, because the crops form two groups. Each keyframe "
        "stores (1) the center of its group, (2) the directions in which the group varies most, and (3) the "
        "spread along each direction plus one number for all other directions. A new crop that fits an oval "
        "costs few bits. A crop far from every oval costs many bits. The drawing has 2 dimensions; a real "
        "keyframe has 256 and up to 16 directions.\n\n"
        "A class gets its first keyframe in a stage automatically. Any further keyframe is kept only if it "
        "saves more bits on the examples than the new keyframe costs to store. After each stage the keyframes are frozen. After four stages the "
        "memory has 138 keyframes on average over three runs and takes 1.58 megabytes, counted at 2 bytes per "
        "number like every other method. We fit the 768-to-256 projection once on unlabeled SAM proposals from stage 1 training images. The actual files average 3.16 MB in float32.\n\n"
        "Sources: memory/src/lib.rs, docs/memory.md, docs/results/comparison.csv (T4_n_keyframes 138.0, "
        "T4_total_bytes 1,581,318, checkpoint 3,164,626 bytes). The drawing is a sketch, not plotted data."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 6. How it differs and what is new (Romit)
    # ---------------------------------------------------------------------------------------------------------------
    slide(6, "How the keyframe memory differs from other methods")
    text(
        [40, 80, 880, 20],
        "All methods below see the same crops and features and use the same unknown cutoff "
        "rule. They differ in what they store per class.",
        size=13,
    )
    table(
        [40, 108, 880, 220],
        [
            [
                "Method",
                "What it stores per class",
                "What happens to old classes when new ones arrive",
                "Memory",
            ],
            [
                "1-nearest neighbor",
                "every crop feature vector and label",
                "all previous features stay in memory",
                "599 MB",
            ],
            ["Nearest class mean", "one mean", "means stay fixed", "0.1 MB"],
            [
                "Streaming LDA (Hayes and Kanan)",
                "one mean, plus one covariance shared by all classes",
                "the shared covariance keeps changing",
                "1.3 MB",
            ],
            [
                "Linear head with replay",
                "weights and a buffer of crop features",
                "retrained with gradients on new data and the buffer",
                "1.5 MB",
            ],
            [
                "Keyframe memory (ours)",
                "one or more frozen group summaries",
                "keyframes are frozen; new data only adds keyframes",
                "1.6 MB",
            ],
        ],
        [170, 300, 320, 90],
        size=12,
        bold_rows=(0, 5),
        shade_rows=(5,),
    )
    text([40, 344, 430, 20], "What is new in our approach", size=14, bold=True)
    bullets(
        [40, 370, 430, 130],
        [
            "One cost in bits picks the label, decides unknown and decides when to add a keyframe",
            "Keyframes are frozen; later stages only add new ones, and tests check old ones stay byte-identical",
            "Evaluated on all four M-OWODB stages with ORE's evaluator",
        ],
        size=12,
    )
    text([500, 344, 420, 20], "What it builds on", size=14, bold=True)
    bullets(
        [500, 370, 420, 130],
        [
            "Class-wise PCA with a residual cutoff for outliers: SIMCA (Wold, 1976)",
            "Mixtures of probabilistic PCA (Tipping and Bishop, 1999); class subspaces as in HDDA (Bouveyron et al., 2007)",
            "Per-class covariances on frozen features: FeCAM (Goswami et al., 2023); growth by MDL (Rissanen, 1978)",
        ],
        size=12,
    )
    notes(
        "ROMIT · 4:40–5:55 (about 1 minute 15 seconds)\n\n"
        "This slide places the keyframe memory next to the methods we compare against. All of them see the same "
        "crops and features and use the same rule for unknown, so the difference is what they store.\n\n"
        "Nearest neighbor keeps every crop feature and label: 599 megabytes. Nearest class mean keeps one point per class, with "
        "no shape. Streaming LDA keeps a mean per class and one covariance shared by all classes, and that shared "
        "covariance keeps changing as new classes arrive. Replay keeps some old crops and retrains a linear "
        "head with gradients. The keyframe memory keeps one or more summaries per class and never "
        "changes them after a stage.\n\n"
        "What is new is the combination: one cost in bits decides the label, the unknown decision and when to "
        "add a keyframe, and old keyframes are frozen while new ones are added, evaluated on the full benchmark. Class "
        "means and streaming LDA also avoid gradients and stored examples, so that part is not new. The parts are "
        "known: class-wise PCA with an outlier cutoff goes back to SIMCA, each keyframe is a probabilistic PCA model, "
        "the class subspaces are related to HDDA, FeCAM uses per-class covariances on frozen features, "
        "and the growth rule is minimum description length.\n\n"
        "Sources: docs/memory.md, docs/baselines.md, docs/results/comparison.csv. References: Tipping and Bishop, "
        "Neural Computation 1999 and JRSS-B 1999; Bouveyron, Girard and Schmid, Comm. Stat. 2007; Rissanen, Automatica 1978; "
        "Wold, Pattern Recognition 1976; Goswami et al., NeurIPS 2023; Hayes and Kanan, CVPRW 2020."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 7. Internal baselines (Romit)
    # ---------------------------------------------------------------------------------------------------------------
    slide(7, "Results against baselines on the same pipeline")
    with open(os.path.join(ROOT, "docs/results/comparison.csv"), newline="") as f:
        results = {row["method"]: row for row in csv.DictReader(f)}
    methods = [
        ("Keyframes K=256 q=16", "Keyframes K=256"),
        ("Keyframes K=768 q=4", "Keyframes K=768 (exploratory)"),
        ("Nearest class mean", "Nearest class mean"),
        ("Streaming LDA", "Streaming LDA"),
        ("Matched replay", "Linear head with replay"),
        ("1-NN", "1-nearest neighbor"),
        ("Joint linear", "Joint linear, all features kept"),
        ("Fine-tuned linear", "Linear head without replay"),
    ]
    text(
        [40, 78, 880, 26],
        "The last three columns track the same 20 original classes. Overall mAP50 covers all 80 classes after stage 4.",
        size=14,
    )
    rows = [["Method", "Budget (MB)", "Overall mAP50", "Initial AP", "Final AP", "AP lost"]]
    for key, name in methods:
        row = results[key]
        score = f"{float(row['T4_mAP50']):.2f}"
        if row["T4_SD"]:
            score += f" ± {float(row['T4_SD']):.2f}"
        rows.append(
            [name, f"{float(row['inference_MB']):.2f}", score]
            + [f"{float(row[k]):.2f}" for k in ("T1_mAP50", "T4_original_20_AP", "T1_AP_loss")]
        )
    table(
        [40, 112, 880, 276],
        rows,
        [263, 116, 155, 115, 115, 116],
        size=13,
        bold_rows=(0, 1, 2),
        shade_rows=(1, 2),
    )
    text(
        [40, 403, 880, 42],
        "K=256 lost the least AP on the first 20 classes and finished 8.26 points above replay on them. It learned later classes less well: stage 4 new-class mAP50 2.55, against 3.67 for class means and 4.47 for LDA.",
        size=14,
        bold=True,
    )
    text(
        [40, 452, 880, 44],
        "The budget counts two bytes per float and excludes shared models. Keyframes and replay show means over three runs with standard deviations for overall mAP50. Other methods ran once with an earlier script.",
        size=12,
    )
    notes(
        "ROMIT · 5:55–7:15 (about 1 minute 20 seconds)\n\n"
        "These are the results on the same pipeline. mAP50 is mean average precision over all 80 classes; a "
        "detection counts when the class is right and the box overlaps the true box by at least half. The right "
        "column is forgetting: how many AP points the first 20 classes lost between stage 1 and stage 4.\n\n"
        "Our reference memory, K=256, lost 0.78 points, the smallest drop of all methods. Replay with a similar "
        "budget lost 12.2, and a linear head without replay lost 23.7. Our memory also started lower, at 20.5 "
        "against 23.7, which makes a small drop easier.\n\n"
        "On the first 20 classes we ended at 19.75 versus 11.49 for replay. Across all 80 classes, nearest class mean reaches "
        "8.87 with under a tenth of the budget, and streaming LDA 10.26. Methods that store every crop reach 9.8 to "
        "11.3. The K=768 version reaches 10.48, but it changes two settings at once and was run after the main "
        "study, so we treat it as exploratory.\n\n"
        "The cost of this stability is plasticity: on the classes added in stage 4, K=256 reaches 2.55 mAP50, below "
        "class means at 3.67 and LDA at 4.47.\n\n"
        "Source: docs/results/comparison.csv (T4_curr_map50) and docs/results/README.md."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 8. Published comparison (Darshan)
    # ---------------------------------------------------------------------------------------------------------------
    slide(8, "Comparison with published detectors")
    text(
        [40, 80, 880, 36],
        "Same M-OWODB split and ORE evaluator for every row. Stage 1: only the 20 PASCAL VOC classes are learned, the other 60 are unknown, mAP50 is over the 20. Stage 4: all 80 classes are learned (slide 3), mAP50 is over all 80.",
        size=13,
    )
    table(
        [40, 124, 600, 250],
        [
            ["Detector", "How it is built", "Stage 1 mAP50", "Stage 4 mAP50", "Unknown recall, stage 1/2/3"],
            ["ORE without EBUI", "trained Faster R-CNN", "56.0", "25.3", "4.9 / 2.9 / 3.9"],
            ["OW-DETR (CVPR 2022)", "trained Deformable DETR", "59.2", "27.8", "7.5 / 6.2 / 5.7"],
            ["PROB (CVPR 2023)", "trained Deformable DETR", "59.5", "31.5", "19.4 / 17.4 / 19.6"],
            ["CAT (CVPR 2023)", "trained Deformable DETR", "60.0", "29.9", "23.7 / 19.1 / 24.4"],
            ["Ours, K=256", "frozen models + memory", "20.5", "8.6", "12.0 / 14.8 / 6.2"],
            ["Ours, K=768", "same, larger memory", "22.6", "10.5", "17.0 / 15.3 / 10.6"],
        ],
        [154, 150, 62, 62, 172],
        bold_rows=(0, 5, 6),
        shade_rows=(5, 6),
    )
    text([656, 124, 268, 42], "Same pipeline, stage 1\nUnknown objects", size=14, bold=True)
    matched = [["Method", "Recall", "AP50"]]
    for key, name in [
        ("Keyframes K=256 q=16", "K=256"),
        ("Keyframes K=768 q=4", "K=768"),
        ("Nearest class mean", "Class mean"),
        ("Streaming LDA", "LDA"),
        ("Joint linear", "Joint linear"),
    ]:
        row = results[key]
        matched.append([name, f"{float(row['T1_u_recall']):.1f}%", f"{float(row['T1_unknown_ap50']):.2f}"])
    table([656, 174, 264, 200], matched, [111, 80, 73], size=12, shade_rows=(1, 2))
    text(
        [40, 390, 880, 44],
        "Published detectors score higher on known classes because they train their own boxes and features end to end. We keep SAM\u2019s boxes and DINOv2\u2019s features frozen and learn only the memory.",
        size=13,
        bold=True,
    )
    text(
        [40, 442, 880, 54],
        "K=768 finds more unknown objects than ORE and OW-DETR, but other classifiers using the same boxes also find many. Recall measures the share of unseen objects found and labeled unknown. Unknown AP50 also penalizes false positives. These comparisons cannot isolate SAM’s contribution. DINOv2 may have seen these classes during pretraining.",
        size=12,
    )
    notes(
        "DARSHAN · 7:15–8:25 (about 1 minute 10 seconds)\n\n"
        "This is how we compare with published results on the same benchmark: four standard open-world "
        "detectors, scored with the published split. We used the ORE evaluator for our runs.\n\n"
        "On known classes we are much lower: 20.5 mAP50 after stage 1 against 56 to 60, and 8.6 after stage 4 "
        "against 25 to 32. These detectors train their whole network, including where the boxes go. We never "
        "adjust SAM's boxes. Even joint training on our features reaches only 11.33 mAP50. Several parts of the systems differ.\n\n"
        "For unknown objects at stage 1, the wider memory finds about 17 percent, compared with 15.3 percent for the joint linear head. "
        "Its unknown AP50 is only 3.03. Many high-ranked unknown predictions are false positives. "
        "This comparison cannot tell us how much of the result comes from SAM. DINOv2 pretraining could also include these classes.\n\n"
        "Sources: eval/published/CITATIONS.md, docs/results/comparison.csv, docs/eval_protocol.md."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 9. Label noise (Darshan)
    # ---------------------------------------------------------------------------------------------------------------
    slide(9, "Training with wrong or missing labels")
    text(
        [40, 80, 880, 36],
        "We tested an earlier memory on annotated COCO crops with a different class order. Here we measure classification accuracy. We changed training labels only and kept test labels clean.",
        size=13,
    )
    c(
        "insert.chart",
        {
            "type": "column",
            "rect": [30, 126, 490, 300],
            "categories": ["Correct labels", "10% wrong", "20% wrong"],
            "series": [
                {"name": "Keyframes", "values": [73.9, 71.9, 67.7]},
                {"name": "1-NN", "values": [67.9, 61.9, 55.6]},
                {"name": "Streaming LDA", "values": [63.3, 60.0, 55.1]},
                {"name": "Linear head, all crops", "values": [79.6, 78.7, 77.4]},
            ],
        },
    )
    c(
        "chart.options",
        {
            "title": "Accuracy on the first 20 classes after learning all 80 (%)",
            "legend": "b",
            "dataLabels": True,
            "gridlines": False,
            "textColor": BLACK,
        },
    )
    box([540, 126, 380, 128], PANEL)
    text([556, 138, 350, 18], "Reviewing the labels the memory flags", size=14, bold=True)
    text(
        [556, 162, 350, 88],
        "With 20% label noise, a simulated reviewer checked 10,000 flagged training rows and fixed 3,945 wrong labels. After retraining, accuracy on the original classes rose from 67.7% to 71.6%.",
        size=12,
    )
    box([540, 266, 380, 160], PANEL)
    text([556, 278, 350, 18], "Labeling clusters instead of every crop", size=14, bold=True)
    text(
        [556, 302, 350, 40],
        "A teacher samples up to five crops per cluster. The table shows accuracy across all 80 classes.",
        size=12,
    )
    table(
        [556, 346, 348, 66],
        [["20 clusters", "40 clusters", "80 clusters", "every crop"], ["59.3%", "60.8%", "62.0%", "65.8%"]],
        [87, 87, 87, 87],
        size=11,
    )
    text(
        [40, 438, 880, 50],
        "Review corrects a copy of the training data before rebuilding the memory. More clusters also allow more labels, so the experiment cannot separate those effects.",
        size=13,
        bold=True,
    )
    notes(
        "DARSHAN · 8:25–9:35 (about 1 minute 10 seconds)\n\n"
        "Real labels contain mistakes, so we tested wrong training labels. This is a separate experiment on "
        "labeled COCO crops, with its own class order and an earlier version of the memory, and it measures "
        "classification accuracy, not detection. Each wrong label is the closest other class, according to the feature means. Test labels are correct.\n\n"
        "On the first 20 classes, the memory goes from 73.9% with correct labels to 67.7% with 20% wrong "
        "labels, higher than nearest neighbor and streaming LDA at every level. A linear head that keeps every "
        "crop is higher still.\n\n"
        "The memory can also point at suspicious labels: crops another class describes with far fewer bits. "
        "We simulated review using the true labels, then rebuilt the memory from the corrected copy. "
        "At 10,000 reviews the first 20 classes recovered 3.9 points. We have no random-review baseline. "
        "With up to five examples per cluster, 80 clusters per stage gave 62.0 percent across all classes. "
        "More clusters also increase the labeling budget.\n\n"
        "Sources: docs/results/coco/noise_local.md, review_local.md, promote_local.md, README.md."
    )

    # ---------------------------------------------------------------------------------------------------------------
    # 10. Summary (Darshan)
    # ---------------------------------------------------------------------------------------------------------------
    slide(10, "Summary")
    text(
        [40, 83, 880, 55],
        "Frozen keyframes stayed unchanged. Predictions could still change as new classes competed for the same boxes.",
        size=19,
        bold=True,
    )
    text([40, 162, 466, 25], "What the memory retained", size=17, bold=True)
    text(
        [40, 198, 466, 99],
        "On the first 20 classes, the reference memory lost 0.78 AP points over four stages. Replay lost 12.23 points with a similar storage budget. Keyframes started lower and finished higher.",
        size=15,
    )
    text([40, 308, 466, 25], "Where it fell short", size=17, bold=True)
    text(
        [40, 344, 466, 91],
        "Across all 80 classes, streaming LDA used less memory and scored higher (10.26 vs. 8.55 mAP50). Later classes were learned less well, and unknown detections had many false positives.",
        size=15,
    )
    text([554, 162, 366, 27], "The same monitor, one stage later", size=17, bold=True)
    text([554, 198, 175, 22], "Stage 3 · Monitor", size=13, bold=True)
    text([744, 198, 175, 22], "Stage 4 · Keyboard (wrong)", size=13, bold=True)
    for k, src in enumerate(monitor):
        tight = os.path.join(tmp, f"monitor-tight-{k}.jpg")
        Image.open(src).crop((80, 0, 480, 450)).save(tight, quality=92)
        picture(tight, [554 + k * 190, 222, 170, 191])
    box([40, 441, 880, 53], PANEL)
    text(
        [54, 448, 852, 40],
        "The memory lost the least AP on the first 20 classes, and learned later classes less well than simpler methods.",
        size=16,
        bold=True,
        anchor="middle",
    )
    notes(
        "DARSHAN · 9:35–10:45 (about 1 minute 10 seconds), then questions\n\n"
        "We started by asking how much of the past a detector needs to keep. Our reference memory stores summaries of similar crops. "
        "At a budget of 1.58 MB it lost 0.78 AP points on the first 20 classes, the smallest drop among the eight methods we compared. "
        "Replay started higher but lost 12.23 points at a similar budget.\n\n"
        "Tests check that frozen keyframes stay byte-identical when later stages are learned. Look at the monitor on the right. "
        "After the detector learned keyboards, a new keyframe scored better on the monitor region. The old representation survived, but the prediction changed.\n\n"
        "Across all 80 classes, streaming LDA used less memory and beat the reference on mAP50. We also need to reject more background boxes. "
        "In short, the memory lost the least AP on the first 20 classes, and it learned later classes less well than simpler methods. Thank you.\n\n"
        "Sources: docs/results/comparison.csv, docs/detections/README.md (COCO 66635), demo/reference/kf/main/."
    )


def main():
    """Export the presentation and optionally save the speaker notes."""
    with tempfile.TemporaryDirectory() as tmp:
        build(tmp)
        path = os.path.join(tmp, "deck.txt")
        with open(path, "w") as f:
            f.write("\n".join(cmds) + "\n")
        subprocess.run(["deckcraft-cli", "run", "--cmd-file", path, "--save", OUT], check=True)
    if os.environ.get("KF_TALK_NOTES"):
        with open(os.environ["KF_TALK_NOTES"], "w") as f:
            f.write("# Open-World Keyframe Detection\n\n")
            for i, body in enumerate(speaker_notes, 1):
                f.write(f"## Slide {i} · {body}\n\n")
    print(OUT)


if __name__ == "__main__":
    main()
