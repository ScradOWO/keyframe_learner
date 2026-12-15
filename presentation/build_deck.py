"""Build the 10-slide project presentation with DeckCraft.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-15. CS 7170 Advanced Perception.

    python3 presentation/build_deck.py            # writes presentation/Open-World-Keyframe-Detection.pptx

Writes DeckCraft commands (positions in points on a 960 x 540 slide) and runs `deckcraft-cli run`. Every number on the
slides comes from docs/results/comparison.csv, docs/results/keyframe_counts.csv, docs/results/coco/*.md or
eval/published/CITATIONS.md; the speaker notes name the source of each. The talk is planned for about 12 minutes,
4 minutes per speaker, leaving 3 minutes of the 15-minute slot for questions.
"""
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
    c("insert.picture", {"path": path, "rect": rect})


def slide(n, title):
    """A white slide with its title and number."""
    c("slide.new", {"layout": "blank"})
    c("design.background", {"color": "#FFFFFF"})
    if title:
        text([40, 30, 880, 40], title, size=28, bold=True)
    text([860, 512, 60, 16], f"{n} / {N_SLIDES}", size=9, align="right")


def footnote(s):
    text([40, 508, 800, 22], s, size=9)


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
    frisbee = crop_panels("dog-frisbee", tmp)
    pizza = crop_panels("pizza", tmp)
    clock = crop_panels("clock", tmp)
    monitor = crop_panels("monitor", tmp)

    c("file.new", {"blank": True})
    c("design.colors", {"colors": {"dk1": BLACK, "lt1": "#FFFFFF", "dk2": BLACK, "lt2": PANEL, "accent1": TEAL,
                                   "accent2": GRAY, "accent3": NAVY, "accent4": AMBER, "accent5": CORAL,
                                   "accent6": "#6C8EAD", "hlink": NAVY, "folHlink": NAVY}})
    c("design.fonts", {"major": FONT, "minor": FONT})
    c("file.properties", {"title": "Open-World Keyframe Detection",
                          "author": "Atharva Keskar, Romit Basak, Darshan Kedari"})

    # ---------------------------------------------------------------------------------------------------------------
    # 1. Title (Atharva)
    # ---------------------------------------------------------------------------------------------------------------
    slide(1, None)
    text([40, 150, 880, 20], "CS 7170 Advanced Perception · Final project", size=14)
    text([40, 186, 880, 60], "Open-World Keyframe Detection", size=44, bold=True)
    text([40, 262, 700, 80],
         "An object detector that labels known classes, marks unfamiliar objects as unknown and learns new "
         "classes over time. The vision models are frozen. Only a small memory learns, without gradient "
         "training.", size=17)
    text([40, 400, 880, 20], "Atharva Keskar, Romit Basak, Darshan Kedari", size=15, bold=True)
    text([40, 426, 880, 18], "Northeastern University · December 15, 2026", size=13)
    notes("ATHARVA · 0:00–0:30 (about 30 seconds)\n\n"
          "Our project is open-world keyframe detection. We built an object detector that does three things: it "
          "labels objects of classes it has learned, it labels objects of classes it has not learned as unknown, "
          "and it learns new classes over time.\n\n"
          "It uses two frozen models, SAM and DINOv2. The only part that learns is a small memory, and it learns "
          "without gradient training. I will explain the problem and the method, Romit will explain the memory "
          "and the results, and Darshan will show examples, the label-noise study and our summary.")

    # ---------------------------------------------------------------------------------------------------------------
    # 2. Context (Atharva)
    # ---------------------------------------------------------------------------------------------------------------
    slide(2, "The problem: open-world object detection")
    text([40, 84, 880, 50],
         "A standard detector is trained on a fixed list of classes. It cannot report an object outside that "
         "list, and adding a class means retraining it. Open-world object detection (Joseph et al., CVPR 2021) "
         "asks a detector to do three things:", size=14)
    cards = [("1. Label known classes", "Name every object whose class it has learned so far."),
             ("2. Mark unfamiliar objects as unknown", "Report \"unknown\" for an object of a class it has not "
                                                         "learned, instead of a wrong class name."),
             ("3. Learn new classes later", "Add classes when their labels arrive, without retraining from "
                                            "scratch and without losing the old classes.")]
    for k, (head, body) in enumerate(cards):
        x = 40 + k * 300
        box([x, 148, 280, 150], PANEL)
        text([x + 16, 162, 250, 40], head, size=15, bold=True)
        text([x + 16, 210, 250, 80], body, size=14)
    box([40, 316, 880, 176], PANEL)
    text([60, 330, 480, 20], "Our question", size=15, bold=True)
    text([60, 356, 480, 126],
         "Can a memory of class summaries, called keyframes, built on frozen SAM and DINOv2 features and "
         "learned without gradients, do all three while storing much less than the training data?", size=15)
    stats = [("80", "classes"), ("4", "stages"), ("389,421", "labeled training boxes"), ("9,119", "test images")]
    for k, (big, small) in enumerate(stats):
        x, y = 580 + (k % 2) * 170, 332 + (k // 2) * 76
        text([x, y, 160, 36], big, size=28, bold=True)
        text([x, y + 36, 160, 18], small, size=12)
    notes("ATHARVA · 0:30–1:40 (about 1 minute 10 seconds)\n\n"
          "A normal detector is trained once on a fixed list of classes. If it sees an object that is not on the "
          "list, it still has to pick one of its classes. To add a class, it has to be retrained.\n\n"
          "Open-world object detection, introduced by Joseph and colleagues at CVPR 2021, asks for three things. "
          "First, label the classes the detector knows. Second, report unknown for objects of classes it has not "
          "learned yet. Third, learn new classes later without forgetting the old ones.\n\n"
          "Published open-world detectors retrain the whole network with gradients and keep some old images to "
          "limit forgetting. Our question was whether a small memory, learned without gradients on top of frozen "
          "models, can do the same three things while storing much less than the training data.\n\n"
          "We ran the full benchmark: 80 classes in 4 stages, 389,421 labeled training boxes and 9,119 test "
          "images.\n\n"
          "Sources: README.md (data counts), eval/published/CITATIONS.md (ORE).")

    # ---------------------------------------------------------------------------------------------------------------
    # 3. Benchmark and tasks (Atharva)
    # ---------------------------------------------------------------------------------------------------------------
    slide(3, "How we tested it: 80 classes learned in four stages")
    text([40, 84, 880, 40],
         "We used M-OWODB, the standard open-world benchmark from the ORE paper (it calls the stages \"tasks\"). "
         "The detector learns 80 classes in four stages of 20. Each stage adds new training images in which only "
         "its 20 new classes are labeled.",
         size=14)
    tasks = [("Stage 1", "PASCAL VOC classes", "person, car, dog, horse, chair, tv monitor …", 1, "37,594"),
             ("Stage 2", "Outdoor, animals, accessories, appliances", "truck, elephant, giraffe, umbrella, backpack, "
                                                                      "microwave …", 2, "109,847"),
             ("Stage 3", "Sports and food", "frisbee, skis, kite, baseball bat, pizza, apple …", 3, "109,291"),
             ("Stage 4", "Indoor, electronics, kitchen", "laptop, keyboard, cup, fork, bed, book …", 4, "132,689")]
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
    rules = [("Training", "Only the new stage's 20 classes are labeled. Earlier classes are not labeled again. "
                          "Later classes appear in the images without labels."),
             ("Testing", "The same 9,119 test images after every stage. An object of a class that has not been "
                         "introduced yet should be labeled unknown."),
             ("Scoring", "ORE's official evaluator: mAP50 on known classes, unknown recall, and the AP lost on "
                         "the first 20 classes.")]
    for k, (head, body) in enumerate(rules):
        x = 40 + k * 300
        text([x, 418, 280, 18], head, size=14, bold=True)
        text([x, 440, 280, 64], body, size=12)
    notes("ATHARVA · 1:40–2:50 (about 1 minute 10 seconds)\n\n"
          "This slide shows how we tested the detector. We used M-OWODB, the standard open-world benchmark from the "
          "ORE paper. The paper calls each stage a task; we say stage to avoid confusion. It "
          "has 80 classes, split into four stages of 20 classes. Stage 1 is the 20 PASCAL VOC classes, trained on VOC images. "
          "Stage 2 adds outdoor objects, animals, accessories and appliances. Stage 3 adds sports equipment and food. "
          "Stage 4 adds indoor, electronics and kitchen objects. Stages 2 to 4 use COCO images.\n\n"
          "A new stage means new training images in which only that stage's 20 classes have labels. Objects of "
          "earlier classes in those images are not labeled again, and objects of later classes appear without "
          "labels.\n\n"
          "The test set is the same 9,119 images after every stage. After stage 1, 60 classes are still unknown, so "
          "their objects should be labeled unknown. After stage 4, all 80 classes are known. We use the published "
          "split files and ORE's evaluation code, so our numbers can be compared with published results.\n\n"
          "Sources: pipeline/common.py (class order), docs/results/keyframe_counts.csv (training boxes per task), "
          "docs/eval_protocol.md.")

    # ---------------------------------------------------------------------------------------------------------------
    # 4. Pipeline (Atharva)
    # ---------------------------------------------------------------------------------------------------------------
    slide(4, "How one box is labeled")
    stages = [("Photo", "one test image", PANEL, None),
              ("SAM ViT-B", "about 95 boxes per image (frozen)", PANEL, None),
              ("DINOv2 ViT-B/14", "768 numbers per box (frozen)", PANEL, None),
              ("Keyframe memory", "learns, without gradients", "#FFFFFF", BLACK),
              ("Output", "class name or unknown", PANEL, None)]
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
    table([40, 382, 560, 90],
          [["Same test box", "Lowest-cost keyframe", "Cost", "Cutoff", "Output"],
           ["After stage 2", "oven", "666 bits", "580 bits", "unknown"],
           ["After stage 3", "pizza", "491 bits", "582 bits", "pizza"]],
          [110, 150, 100, 100, 100])
    box([624, 166, 296, 306], PANEL)
    text([644, 182, 256, 20], "How the decision works", size=15, bold=True)
    bullets([644, 212, 256, 250],
            ["Each keyframe gives a cost in bits for describing the box. A better fit costs fewer bits.",
             "The keyframe with the lowest cost gives the class name.",
             "If the lowest cost is above a cutoff, the output is unknown.",
             "The cutoff is set on separate calibration images so that 95% of known objects are accepted."],
            size=13)
    footnote("Same box and features both times (COCO image 360393). Pizza is a Stage 3 class, so unknown is the "
             "correct output after Stage 2.")
    notes("ATHARVA · 2:50–3:50 (about 1 minute)\n\n"
          "This is the pipeline. SAM proposes about 95 boxes per image. Each box is cropped, and DINOv2 turns the "
          "crop into 768 numbers. SAM and DINOv2 are frozen. The keyframe memory is the only part that learns.\n\n"
          "Here is one box around a pizza, scored by the memory after stage 2 and after stage 3. Pizza is a stage 3 "
          "class. After stage 2, the lowest-cost keyframe belongs to oven, at 666 bits. The cutoff is 580 bits, so "
          "the output is unknown, which is the correct answer at that point. After stage 3, a pizza keyframe "
          "describes the same box in 491 bits, below the cutoff of 582, so the output is pizza.\n\n"
          "The cost in bits measures how well a keyframe fits the box: fewer bits means a better fit. The cutoff "
          "is set on calibration images that are not used for training or testing, so that 95% of known objects "
          "are accepted.\n\n"
          "Sources: costs and cutoffs computed from demo/reference/kf/main/state2.kfm and state3.kfm and "
          "demo/reference/metrics.csv (raw:s95, alpha 0.5) for the task 1 box of COCO 360393, (70, 60, 627, 400). "
          "The same procedure reproduces the published zebra example (723 vs 639 bits, 363 vs 580). Predictions "
          "match docs/detections/predictions.csv. Boxes per image: docs/pilot_report.tex.")

    # ---------------------------------------------------------------------------------------------------------------
    # 5. What the memory stores (Romit)
    # ---------------------------------------------------------------------------------------------------------------
    slide(5, "What the memory stores")
    random.seed(3)
    groups = ((150, 196, 72, 22, -20), (320, 210, 46, 16, 30))  # centre x, y, long and short spread, angle

    def pt(g, u, v):
        cx, cy, _, _, a = g
        a = math.radians(a)
        return cx + u * math.cos(a) - v * math.sin(a), cy + u * math.sin(a) + v * math.cos(a)

    def marker(x, y, label):
        box([x - 8, y - 8, 16, 16], "#FFFFFF", preset="ellipse", line=BLACK, s=label, size=9, bold=True,
            align="center")
        c("format.margins", {"left": 0, "right": 0, "top": 0, "bottom": 0})

    # left: the training crops of one class
    box([40, 84, 420, 240], PANEL)
    text([56, 94, 390, 18], "Training crops of one class (each dot is one crop)", size=12, bold=True)
    for g in groups:
        for _ in range(34):
            x, y = pt(g, random.gauss(0, g[2] * 0.5), random.gauss(0, g[3] * 0.5))
            box([x - 2.5, y - 2.5, 5, 5], "#595959", preset="ellipse")
    text([56, 290, 390, 30], "The crops are not stored after the stage.", size=12)
    box([466, 194, 28, 22], BLACK, preset="rightArrow")
    # right: what is kept, one keyframe per group of crops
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
    text([516, 256, 390, 62],
         "1 center    2 directions of variation    3 spread (size of the oval)\n"
         "Star: a new crop. Inside an oval: few bits. Far from every oval: many bits.\n"
         "A real keyframe has 256 dimensions and up to 16 directions.", size=11)
    # bottom: sizes and rules
    text([40, 338, 430, 20], "Stored for each keyframe", size=14, bold=True)
    table([40, 362, 430, 130],
          [["Part", "Size"],
           ["1  center", "256 numbers"],
           ["2  directions of variation", "up to 16 × 256 numbers"],
           ["3  spread along each direction, plus one for all others", "17 numbers"],
           ["class label", "1 byte"]],
          [280, 150], size=11)
    text([500, 338, 200, 30], "137 keyframes", size=24, bold=True)
    text([500, 370, 200, 30], "for 80 classes after stage 4", size=12)
    text([710, 338, 210, 30], "1.58 MB", size=24, bold=True)
    text([710, 370, 210, 30], "vs 598.5 MB to store every crop", size=12)
    bullets([500, 404, 420, 96],
            ["About 8.7 KB per keyframe, plus one shared projection (0.39 MB)",
             "A keyframe is added only if it saves more bits than it costs to store",
             "Keyframes are frozen after each stage; later stages only add new ones"], size=12)
    notes("ROMIT · 3:50–5:05 (about 1 minute 15 seconds)\n\n"
          "This slide shows what the memory keeps. On the left, each dot is one training crop of a single class. "
          "Each crop is 768 numbers from DINOv2. The memory does not keep these crops.\n\n"
          "On the right is what it keeps instead: here, two keyframes for this class, because the crops form two "
          "groups. Each keyframe stores three things: (1) the center of its group, (2) the directions in which "
          "the group varies most, and (3) how spread out the group is along each direction, plus one number for "
          "all other directions. The drawing uses two dimensions. A real keyframe has 256 dimensions and up to 16 "
          "directions.\n\n"
          "A new crop near the center, along a direction the group often varies in, costs few bits. A crop far "
          "from every keyframe costs many bits, and if the cost is above the cutoff it is labeled unknown.\n\n"
          "One keyframe takes about 8.7 kilobytes. A new keyframe is created only if it saves more bits than it "
          "costs to store, and keyframes are frozen at the end of each stage. After four stages the memory has 137 "
          "keyframes and 1.58 megabytes, compared with 598.5 megabytes to store every training crop.\n\n"
          "Sources: memory/src/lib.rs (record_bytes), docs/results/keyframe_counts.csv, docs/results/comparison.csv "
          "(2 bytes per stored number). The dots and ellipses are a drawing, not plotted data.")

    # ---------------------------------------------------------------------------------------------------------------
    # 6. Internal baselines (Romit)
    # ---------------------------------------------------------------------------------------------------------------
    slide(6, "Comparison with baselines on the same pipeline")
    text([40, 80, 880, 36],
         "All methods use the same SAM boxes, the same DINOv2 features, the same 9,119 test images and ORE's "
         "evaluator. Only the part that learns is different.", size=13)
    methods = [("Keyframes, K=256 (ours)", "1.6 MB", 8.55, 0.78, True),
               ("Keyframes, K=768 (ours)", "9.6 MB", 10.48, 1.86, True),
               ("Replay at the same budget", "1.5 MB", 6.98, 12.23, False),
               ("Streaming LDA", "1.3 MB", 10.26, 2.52, False),
               ("1-NN, stores every crop", "599 MB", 9.76, 2.51, False),
               ("Joint retraining, all data", "599 MB", 11.33, 1.46, False),
               ("Fine-tuning, no memory", "0.1 MB", 1.02, 23.72, False)]
    text([40, 124, 220, 16], "Method", size=11, bold=True)
    text([250, 124, 60, 16], "Memory", size=11, bold=True, align="right")
    text([330, 124, 260, 16], "Stage 4 mAP50 (higher is better)", size=11, bold=True)
    text([630, 124, 290, 16], "AP lost on first 20 classes (lower is better)", size=11, bold=True)
    for k, (name, mb, m, loss, ours) in enumerate(methods):
        y = 148 + k * 38
        if ours:
            box([36, y - 2, 888, 34], PANEL)
        text([40, y + 7, 210, 18], name, size=13, bold=ours)
        text([250, y + 7, 60, 18], mb, size=13, align="right")
        box([330, y + 6, 230 * m / 12, 18], TEAL if ours else GRAY)
        text([336 + 230 * m / 12, y + 7, 50, 18], f"{m:.2f}", size=12, bold=ours)
        box([630, y + 6, 240 * loss / 24, 18], TEAL if ours else GRAY)
        text([636 + 240 * loss / 24, y + 7, 50, 18], f"{loss:.2f}", size=12, bold=ours)
    bullets([40, 424, 880, 70],
            ["Our K=256 memory lost 0.78 AP points on the first 20 classes. Replay with the same 1.5 MB lost 12.23.",
             "Methods that store all training crops (599 MB) score 1.2 to 2.8 mAP50 points higher."], size=13)
    footnote("Keyframes and replay: mean of 3 seeds (standard deviation at most 0.10). Other methods: 1 run. Memory "
             "counted at 2 bytes per stored number; SAM and DINOv2 not counted.")
    notes("ROMIT · 5:05–6:20 (about 1 minute 15 seconds)\n\n"
          "These are standard continual-learning baselines. We implemented them on the same boxes and features, "
          "so the only difference between rows is the part that learns.\n\n"
          "The middle column is detection quality after stage 4. mAP50 is mean average precision over all 80 "
          "classes, where a detection counts as correct if the class is right and the box overlaps the true box "
          "by at least 50%. The right column is forgetting: how many AP points the first 20 classes lost between "
          "stage 1 and stage 4.\n\n"
          "Fine-tuning a linear classifier with no memory lost 23.7 points. Replay, which keeps old examples in "
          "the same 1.5 megabytes as our memory, lost 12.2 points. Our memory lost 0.78, the lowest of all "
          "methods. Nearest neighbor and joint retraining store all 599 megabytes of training crops and score 1.2 "
          "to 2.8 points higher than our K=256 memory. Streaming LDA reached 10.26 with 1.3 megabytes. Our K=768 "
          "memory reached 10.48 with 9.6 megabytes.\n\n"
          "Source: docs/results/comparison.csv and docs/results/README.md.")

    # ---------------------------------------------------------------------------------------------------------------
    # 7. Published comparison (Romit)
    # ---------------------------------------------------------------------------------------------------------------
    slide(7, "Comparison with published detectors")
    text([40, 80, 880, 36],
         "These results use the same M-OWODB split files and the same ORE evaluator as ours. The published "
         "detectors train their whole network. We train only the memory.", size=13)
    table([40, 124, 600, 250],
          [["Detector", "How it is built", "Stage 1 mAP50", "Stage 4 mAP50", "Unknown recall, stage 1/2/3"],
           ["ORE (CVPR 2021)", "trained Faster R-CNN", "56.0", "25.3", "4.9 / 2.9 / 3.9"],
           ["OW-DETR (CVPR 2022)", "trained Deformable DETR", "59.2", "27.8", "7.5 / 6.2 / 5.7"],
           ["PROB (CVPR 2023)", "trained Deformable DETR", "59.5", "31.5", "19.4 / 17.4 / 19.6"],
           ["CAT (CVPR 2023)", "trained Deformable DETR", "60.0", "29.9", "23.7 / 19.1 / 24.4"],
           ["Ours, K=256", "frozen models + memory", "20.5", "8.6", "12.0 / 14.8 / 6.2"],
           ["Ours, K=768", "same, larger memory", "22.6", "10.5", "17.0 / 15.3 / 10.6"]],
          [154, 150, 62, 62, 172], bold_rows=(0, 5, 6), shade_rows=(5, 6))
    box([660, 124, 260, 120], PANEL)
    text([676, 136, 230, 18], "Known classes: much lower", size=14, bold=True)
    text([676, 160, 230, 80], "They train the whole detector on the training images. We do not train SAM or "
                              "DINOv2, and we do not adjust SAM's boxes.", size=12)
    box([660, 254, 260, 120], PANEL)
    text([676, 266, 230, 36], "Unknown objects: higher than ORE and OW-DETR", size=14, bold=True)
    text([676, 306, 230, 64], "Our K=768 memory finds more unknown objects than ORE and OW-DETR in every stage, "
                              "and fewer than PROB and CAT.", size=12)
    text([40, 398, 880, 36],
         "Unknown recall: the share of annotated objects from classes not yet introduced that the detector finds "
         "and labels unknown.", size=12)
    text([40, 440, 880, 50],
         "The difference reflects the whole system: boxes, features and classifier. Slide 6 compares classifiers "
         "on identical inputs.", size=13, bold=True)
    footnote("Published numbers: ORE without EBUI as reported in OW-DETR, PROB and CAT; PROB and CAT Table 1. Ours: "
             "mean of 3 seeds. Sources: eval/published/CITATIONS.md, docs/results/comparison.csv.")
    notes("ROMIT · 6:20–7:40 (about 1 minute 20 seconds)\n\n"
          "This slide compares our detector with four published open-world detectors. They use the same split "
          "files and the same ORE evaluation code, so the numbers can be compared directly.\n\n"
          "On known classes our results are much lower: 20.5 mAP50 after stage 1, against 56 to 60, and 8.6 to "
          "10.5 after stage 4, against 25 to 32. These detectors train the whole network end to end, including the "
          "box positions. We do not train SAM or DINOv2 and do not adjust SAM's boxes, so a box that is slightly "
          "off cannot be corrected.\n\n"
          "On unknown objects, our K=768 memory finds 17, 15 and 11 percent of unknown objects in stages 1, 2 and "
          "3. That is higher than ORE and OW-DETR in every stage and lower than PROB and CAT, which train a "
          "separate objectness model.\n\n"
          "This comparison measures whole systems. The previous slide compares classifiers on the same inputs.\n\n"
          "Sources: eval/published/CITATIONS.md and docs/results/comparison.csv.")

    # ---------------------------------------------------------------------------------------------------------------
    # 8. Examples across tasks (Darshan)
    # ---------------------------------------------------------------------------------------------------------------
    slide(8, "Examples across stages")
    rows = [(frisbee, 160, "Stage 2 to Stage 3", "A new class is learned",
             "In Stage 2 the Frisbee is labeled person. After Stage 3 adds frisbee, the same box is labeled frisbee. "
             "The dog keeps its label."),
            (clock, 180, "Stage 3 to Stage 4", "Unknown, then labeled",
             "In Stage 3 the clock is labeled unknown, which is correct because clock is a Stage 4 class. In Stage 4 "
             "a tighter box around the clock is labeled clock."),
            (monitor, 160, "Stage 3 to Stage 4", "An error caused by a new class",
             "The monitor keyframes did not change. Stage 4 added keyboard keyframes that fit this box with fewer "
             "bits, so the top box is now labeled keyboard.")]
    for k, (imgs, w, step, head, body) in enumerate(rows):
        y = 84 + k * 134
        picture(imgs[0], [40, y, w, 120])
        picture(imgs[1], [40 + w + 12, y, w, 120])
        text([420, y + 4, 300, 16], step, size=11)
        text([420, y + 24, 500, 20], head, size=15, bold=True)
        text([420, y + 50, 500, 66], body, size=14)
    text([40, 492, 840, 18], "Frozen keyframes do not change. Predictions on old objects can still change when a new "
                             "class fits a box better.", size=13, bold=True)
    notes("DARSHAN · 7:40–8:50 (about 1 minute 10 seconds)\n\n"
          "These are three test images, each shown before and after a stage.\n\n"
          "Top: in stage 2 the Frisbee is labeled person. Stage 3 adds the frisbee class, and the same box is then "
          "labeled frisbee. The dog keeps its label.\n\n"
          "Middle: in stage 3 the clock is labeled unknown. That is the correct output, because clock is a stage 4 "
          "class. In stage 4 a tighter box around the clock is ranked first and labeled clock.\n\n"
          "Bottom: an error. The monitor keyframes are frozen and did not change. Stage 4 added keyboard keyframes, "
          "and they fit this box with fewer bits, so the top box is now labeled keyboard. A correct monitor box is "
          "still in the list, lower down. Freezing keeps the stored keyframes the same, but new classes still "
          "compete with old ones. This is where the small AP loss on old classes comes from.\n\n"
          "Sources: docs/detections/README.md and predictions.csv (COCO 139872, 66635 and the clock image). Photo "
          "credits are in docs/detections/README.md.")

    # ---------------------------------------------------------------------------------------------------------------
    # 9. Label noise and fewer labels (Darshan)
    # ---------------------------------------------------------------------------------------------------------------
    slide(9, "Training with wrong or missing labels")
    text([40, 80, 880, 36],
         "A separate experiment on labeled COCO crops. It measures classification accuracy, not detection, and "
         "uses an earlier version of the memory. Wrong labels are added to training only; test labels are "
         "correct. Mean of 3 seeds.", size=13)
    c("insert.chart", {"type": "column", "rect": [30, 126, 490, 310], "categories": ["Correct labels", "10% wrong",
                                                                                      "20% wrong"],
                       "series": [{"name": "Keyframes", "values": [73.9, 71.9, 67.7]},
                                  {"name": "1-NN", "values": [67.9, 61.9, 55.6]},
                                  {"name": "Streaming LDA", "values": [63.3, 60.0, 55.1]},
                                  {"name": "Joint retraining", "values": [79.6, 78.7, 77.4]}]})
    c("chart.options", {"title": "Accuracy on the first 20 classes after stage 4 (%)", "legend": "b",
                        "dataLabels": True, "gridlines": False, "textColor": BLACK})
    box([540, 126, 380, 128], PANEL)
    text([556, 138, 350, 18], "Reviewing the labels the memory flags", size=14, bold=True)
    text([556, 162, 350, 88],
         "The memory flags crops that another class describes with fewer bits. Correcting the 10,000 most flagged "
         "crops fixed 3,945 wrong labels and raised accuracy from 67.7% to 71.6% (73.9% with correct labels).",
         size=12)
    box([540, 266, 380, 170], PANEL)
    text([556, 278, 350, 18], "Labeling clusters instead of every crop", size=14, bold=True)
    text([556, 302, 350, 40], "In stages 2 to 4, a simulated teacher names each cluster from 5 examples. Accuracy "
                              "over all 80 classes:", size=12)
    table([556, 352, 348, 70],
          [["20 clusters", "40 clusters", "80 clusters", "every crop"],
           ["59.3%", "60.8%", "62.0%", "65.8%"]],
          [87, 87, 87, 87], size=11)
    text([40, 448, 880, 40],
         "The memory scores higher than 1-NN and LDA at every noise level. Screening acts on new training crops "
         "before they are learned. It does not edit or delete frozen keyframes.", size=13, bold=True)
    footnote("Sources: docs/results/coco/noise_local.md (nearest-class noise), review_local.md and promote_local.md "
             "(Darshan Kedari, commit a4764f8).")
    notes("DARSHAN · 8:50–10:20 (about 1 minute 30 seconds)\n\n"
          "Real training labels contain mistakes, so I tested what happens when some labels are wrong. This is a "
          "separate experiment on labeled COCO crops. It measures classification accuracy, not detection, and it "
          "uses an earlier version of the memory. I changed labels only in the training data, each to the closest "
          "other class, which is the hardest kind of mistake to detect. Test labels are correct.\n\n"
          "With correct labels the memory classifies 73.9% of the first 20 classes correctly after four stages. "
          "With 20% wrong labels it gets 67.7%, which is higher than nearest neighbor and streaming LDA. Joint "
          "retraining is higher, but it stores all the training data.\n\n"
          "I also tested two ways to reduce labeling work. First, the memory flags crops that another class "
          "describes with far fewer bits. If a person corrects the 10,000 most flagged crops, 3,945 wrong labels "
          "are fixed and accuracy rises to 71.6%. Second, a simulated teacher names clusters of crops from five "
          "examples each instead of labeling every crop. With 80 clusters per stage, accuracy is 62.0%, compared "
          "with 65.8% when every crop is labeled.\n\n"
          "The screening happens before a crop is learned. It does not change or remove anything already frozen "
          "in the memory.\n\n"
          "Sources: docs/results/coco/noise_local.md, review_local.md, promote_local.md.")

    # ---------------------------------------------------------------------------------------------------------------
    # 10. Summary (Darshan)
    # ---------------------------------------------------------------------------------------------------------------
    slide(10, "Summary")
    cols = [("Results", ["Lowest forgetting of the 8 methods: 0.78 AP lost, compared with 12.23 for replay at "
                         "the same budget",
                         "1.6 MB of memory, compared with 599 MB to store all training crops",
                         "Higher unknown recall than ORE and OW-DETR"]),
            ("Limitations", ["Known-class mAP50 of 8.6 to 10.5, compared with 25 to 32 for trained detectors. "
                             "SAM's boxes are never adjusted",
                             "A new class can take an old object's box (slide 8)",
                             "Many background and duplicate boxes are also labeled unknown"]),
            ("What we built", ["Features for 389,421 training boxes and 763,155 test proposals",
                               "The keyframe memory in Rust, with tests for its rules",
                               "7 comparison methods on the same inputs, scored with ORE's evaluator",
                               "Label-noise, review and cluster-naming studies"])]
    for k, (head, items) in enumerate(cols):
        x = 40 + k * 300
        box([x, 84, 280, 290], PANEL)
        text([x + 16, 98, 248, 22], head, size=17, bold=True)
        bullets([x + 16, 132, 248, 236], items, size=14)
    text([40, 404, 600, 50], "Thank you", size=32, bold=True)
    notes("DARSHAN · 10:20–11:20 (about 1 minute), then questions\n\n"
          "To summarize. Our memory had the lowest forgetting of the eight methods we compared, it needs 1.6 "
          "megabytes instead of 599, and it finds more unknown objects than ORE and OW-DETR.\n\n"
          "The limitations: known-class accuracy is well below detectors that train end to end, because SAM's "
          "boxes are never adjusted and DINOv2's features are fixed. A new class can take an old object's box, as "
          "on slide 8. And many background and duplicate boxes are also labeled unknown, which lowers the "
          "precision of unknown predictions.\n\n"
          "What we built: features for all training boxes and test proposals, the keyframe memory in Rust with "
          "tests for its rules, seven comparison methods on the same inputs, and the label-noise studies. Thank "
          "you.\n\n"
          "Sources: docs/results/comparison.csv, docs/results/README.md (unknown precision), README.md.")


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
