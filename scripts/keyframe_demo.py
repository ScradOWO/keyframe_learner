"""One photo through SAM, DINOv2 and the reference KFM2 checkpoints.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("baselines", "pipeline")]
import common as C
import data
import detect
import extract
import keyframe as KF
import objectness as O


def predict(run, img, props, feat):
    """Use the saved reference rule, threshold and shared ranker without refitting."""
    with (run / "metrics.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["method"].startswith("keyframe")
            and r["threshold_rule"] in ("share", "raw:s95")
            and float(r["accept"]) == 0.95
            and float(r["obj_alpha"]) == 0.5
        ]
    if not rows or any("bias" in r["method"] or float(r["obj_keep"]) != 1 for r in rows):
        raise ValueError("expected the unbiased raw:s95 reference with alpha=0.5 and no proposal cut")
    # Restore the shared projection and ranker without looking at training data.
    space = KF.load_space(run / "kf/object_space.npz")
    ranker = O.Objectness(rows[0]["objectness"])
    ranker.model = O.Logistic()
    with np.load(run / "objectness.npz", allow_pickle=False) as weights:
        for k in ("mu", "sd", "w", "b"):
            setattr(ranker.model, k, weights[k])
    P = dict(
        image_id=np.repeat("photo", len(props)),
        feat=feat,
        box=np.array([p[0] for p in props], np.float32),
        sam_iou=np.array([round(p[1], 4) for p in props], np.float32),
        area=np.array([p[2] for p in props]),
    )
    obj = ranker.prob(ranker.score(P, {"photo": img.size}, data.prep)) if props else None
    # Send identical proposal features to every frozen task checkpoint.
    with tempfile.TemporaryDirectory() as tmp:
        mem = KF.KeyframeMemory(space, tmp)
        for r in rows:
            task = int(r["task"])
            if not props:
                yield task, []
                continue
            mem.state = str(run / f"kf/main/state{task}.kfm")
            S = mem.scores(data.prep(feat))
            boxes, conf, lab = detect.make_detections(
                P["image_id"],
                P["box"],
                S,
                float(r["tau"]),
                float(r["scale"]),
                float(r["nms"]),
                obj=obj,
                alpha=0.5,
            )["photo"]
            yield (
                task,
                [
                    dict(
                        label=(C.CLASSES + ["unknown"])[lab[i]], score=float(conf[i]), xyxy=boxes[i].tolist()
                    )
                    for i in np.argsort(-conf, kind="stable")
                ],
            )


def draw(img, detections):
    """Draw the highest-ranked boxes only. JSON retains all post-NMS detections."""
    out = img.copy()
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=max(14, round(min(img.size) / 30)))
    for det in reversed(detections):
        color = "#ffcb55" if det["label"] == "unknown" else "#59efd3"
        x, y, x2, y2 = det["xyxy"]
        d.rectangle((x, y, x2 - 1, y2 - 1), outline=color, width=3)
        text = det["label"]
        w, h = d.textbbox((0, 0), text, font=font)[2:]
        x, y = max(0, min(x, out.width - w - 10)), max(0, y - h - 9)
        d.rectangle((x, y, x + w + 9, y + h + 8), fill=color)
        d.text((x + 4, y + 3), text, fill="#102535", font=font)
    return out


def main():
    """Extract once, then compare the same proposals across learning stages."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("image", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    if a.top < 1:
        ap.error("--top must be positive")
    with Image.open(a.image) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    gen, model = extract.load_models(a.device, False)
    props = extract.sam_proposals(gen, img)
    feat = extract.embed(model, a.device, [extract.crop_u8(img, p[0]) for p in props])
    a.output.mkdir(parents=True, exist_ok=False)
    for task, detections in predict(a.run, img, props, feat):
        (a.output / f"task{task}.json").write_text(json.dumps(detections, indent=1))
        draw(img, detections[: a.top]).save(a.output / f"task{task}.jpg", quality=95)
        print(task, detections[: a.top])


if __name__ == "__main__":
    main()
