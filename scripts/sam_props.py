"""SAM automatic-mask proposals for COCO val2017 (the project plan's class-agnostic proposer), then DINOv2 features of
each mask's box, cropped exactly like coco_feats.py so the keyframe memory reads them unchanged.

Stage 1 (slow, ~2.5 s per image on a laptop GPU, resumable):
  .venv/bin/python scripts/sam_props.py masks test|cal [max_images]
  -> datasets/coco/sam/{split}.jsonl, one line per image: id, boxes (x y w h), SAM predicted IoU, mask area, RLE masks
Stage 2 (fast):
  .venv/bin/python scripts/sam_props.py feats test|cal
  -> datasets/coco/feats/{split}_sam.f32 / .tsv (image_id x y w h -1 sam_iou mask_index)

Any image (no dataset; needs ow_calibration.json from scripts/open_world.py calibrate):
  .venv/bin/python scripts/sam_props.py infer IMG [OUT] [cal=.. mem=.. known=N device=cpu json=..]
  (same as coco_detect.py open; python API: propose(img, gen) -> record, then coco_detect.detect_image)

Splits: test = id % 5 == 0 (the test images), cal = id % 10 == 1 (calibration images, never learned by the memory).
SAM settings: ViT-B, 32 x 32 point grid, predicted IoU >= 0.7, stability >= 0.8 (on 100 train images: recall@0.5 91.0%,
@0.7 75.9%, 168 boxes per image, vs selective search 90.1% / 67.1% with 908 boxes).
"""
import json, os, sys, time
import numpy as np, torch
from PIL import Image
from pycocotools import mask as mask_util

sys.path.insert(0, os.path.dirname(__file__))
import coco_feats as cf
import coco_detect as cd

SAM = "facebook/sam-vit-base"
OUT = os.path.join(cf.ROOT, "sam")


def split_images(split):
    ann = json.load(open(os.path.join(cf.ROOT, "annotations", "instances_val2017.json")))
    keep = (lambda i: i % 5 == 0) if split == "test" else (lambda i: i % 10 == 1)
    return [im for im in sorted(ann["images"], key=lambda im: im["id"]) if keep(im["id"])]


def load_generator(device=0):
    """SAM mask-generation pipeline (device: cuda index, "cpu" or "cuda"); loaded on call, never at import."""
    from transformers import pipeline
    return pipeline("mask-generation", model=SAM, device=device, points_per_batch=64)


def mask_record(img_id, out):
    """Per-image record from a mask-generation output {"masks", "scores"}; masks below the size floor are dropped."""
    rec = {"id": img_id, "boxes": [], "score": [], "area": [], "rle": []}
    for mk, sc in zip(out["masks"], out["scores"]):
        mk = np.asarray(mk, bool)
        ys, xs = np.nonzero(mk)
        if len(xs) == 0:
            continue
        w, h = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        if w * h < cf.MIN_AREA or w <= 8 or h <= 8:  # same size floor as the selective-search proposals
            continue
        rle = mask_util.encode(np.asfortranarray(mk.astype(np.uint8)))
        rec["boxes"].append([int(xs.min()), int(ys.min()), w, h])
        rec["score"].append(round(float(sc), 4))
        rec["area"].append(int(mk.sum()))
        rec["rle"].append(rle["counts"].decode())
    return rec


def propose(img, gen, img_id=0):
    """SAM automatic masks of one PIL image, same settings and record format as the jsonl files (any image, no dataset)."""
    return mask_record(img_id, gen(img, points_per_side=32, pred_iou_thresh=0.7, stability_score_thresh=0.8))


def masks(split, limit):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{split}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["id"])
            except json.JSONDecodeError:  # a line cut short by a killed run: redo that image
                pass
        lines = [l for l in open(path) if l.strip().endswith("}")]
        open(path, "w").writelines(lines)
    imgs = [im for im in split_images(split)[:limit] if im["id"] not in done]
    if not imgs:
        return
    gen = load_generator(cd.DEV)
    t0 = time.time()
    with open(path, "a") as f:
        for n, im in enumerate(imgs, 1):
            img = Image.open(os.path.join(cf.ROOT, "val2017", im["file_name"])).convert("RGB")
            rec = propose(img, gen, im["id"])
            f.write(json.dumps(rec) + "\n"); f.flush()
            if n % 25 == 0 or n == len(imgs):
                print(f"{split}: {n}/{len(imgs)} images | {np.mean([len(rec['boxes'])]):.0f} masks last image | {(time.time() - t0) / n:.2f} s/img", flush=True)


def feats(split):
    model = cd.load_dino()
    files = {im["id"]: im["file_name"] for im in split_images(split)}
    w = cf.Writer(f"{split}_sam")
    t0 = time.time()
    for n, line in enumerate(open(os.path.join(OUT, f"{split}.jsonl")), 1):
        rec = json.loads(line)
        if not rec["boxes"]:
            continue
        img = Image.open(os.path.join(cf.ROOT, "val2017", files[rec["id"]])).convert("RGB")
        F = cd.embed_crops(model, img, rec["boxes"], 256)  # the same crops + model call the demo uses
        w.add(F.cpu().numpy(), [(rec["id"], *map(float, b), -1, f"{s:.4f}", j) for j, (b, s) in enumerate(zip(rec["boxes"], rec["score"]))])
        if n % 100 == 0:
            print(f"{split} feats: {n} images, {w.n} boxes | {time.time() - t0:.0f}s", flush=True)
    w.close()
    print(f"{split} feats done: {w.n} boxes", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "infer":  # infer IMG [OUT] [key=value ...]: open-world detections on any image (see coco_detect.py open)
        kw = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
        pos = [a for a in sys.argv[2:] if "=" not in a]
        cd.open_world_infer(pos[0], pos[1] if len(pos) > 1 else None, kw.get("cal", "ow_calibration.json"), kw.get("mem"),
                            int(kw["known"]) if "known" in kw else None, kw.get("device"), kw.get("json"))
        sys.exit()
    stage, split = sys.argv[1], sys.argv[2]
    assert split in ("test", "cal") and stage in ("masks", "feats"), __doc__
    masks(split, int(sys.argv[3]) if len(sys.argv) > 3 else 10**9) if stage == "masks" else feats(split)
