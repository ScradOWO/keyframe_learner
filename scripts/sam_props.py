"""SAM automatic-mask proposals for COCO val2017 (the project plan's class-agnostic proposer), then DINOv2 features of
each mask's box, cropped exactly like coco_feats.py so the keyframe memory reads them unchanged.

Stage 1 (slow, ~2.5 s per image on a laptop GPU, resumable):
  .venv/bin/python scripts/sam_props.py masks test|cal [max_images]
  -> datasets/coco/sam/{split}.jsonl, one line per image: id, boxes (x y w h), SAM predicted IoU, mask area, RLE masks
Stage 2 (fast):
  .venv/bin/python scripts/sam_props.py feats test|cal
  -> datasets/coco/feats/{split}_sam.f32 / .tsv (image_id x y w h -1 sam_iou mask_index)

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

SAM = "facebook/sam-vit-base"
OUT = os.path.join(cf.ROOT, "sam")


def split_images(split):
    ann = json.load(open(os.path.join(cf.ROOT, "annotations", "instances_val2017.json")))
    keep = (lambda i: i % 5 == 0) if split == "test" else (lambda i: i % 10 == 1)
    return [im for im in sorted(ann["images"], key=lambda im: im["id"]) if keep(im["id"])]


def masks(split, limit):
    from transformers import pipeline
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
    gen = pipeline("mask-generation", model=SAM, device=0, points_per_batch=64)
    t0 = time.time()
    with open(path, "a") as f:
        for n, im in enumerate(imgs, 1):
            img = Image.open(os.path.join(cf.ROOT, "val2017", im["file_name"])).convert("RGB")
            out = gen(img, points_per_side=32, pred_iou_thresh=0.7, stability_score_thresh=0.8)
            rec = {"id": im["id"], "boxes": [], "score": [], "area": [], "rle": []}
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
            f.write(json.dumps(rec) + "\n"); f.flush()
            if n % 25 == 0 or n == len(imgs):
                print(f"{split}: {n}/{len(imgs)} images | {np.mean([len(rec['boxes'])]):.0f} masks last image | {(time.time() - t0) / n:.2f} s/img", flush=True)


def feats(split):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(cf.MODEL, dtype=torch.float16).to("cuda").eval()
    files = {im["id"]: im["file_name"] for im in split_images(split)}
    w = cf.Writer(f"{split}_sam")
    t0 = time.time()
    for n, line in enumerate(open(os.path.join(OUT, f"{split}.jsonl")), 1):
        rec = json.loads(line)
        if not rec["boxes"]:
            continue
        img = Image.open(os.path.join(cf.ROOT, "val2017", files[rec["id"]])).convert("RGB")
        X = np.stack([cf.crop(img, b) for b in rec["boxes"]])
        with torch.no_grad():
            F = torch.cat([model(pixel_values=torch.from_numpy(X[i : i + 256]).to("cuda", torch.float16)).pooler_output.float() for i in range(0, len(X), 256)])
        w.add(F.cpu().numpy(), [(rec["id"], *map(float, b), -1, f"{s:.4f}", j) for j, (b, s) in enumerate(zip(rec["boxes"], rec["score"]))])
        if n % 100 == 0:
            print(f"{split} feats: {n} images, {w.n} boxes | {time.time() - t0:.0f}s", flush=True)
    w.close()
    print(f"{split} feats done: {w.n} boxes", flush=True)


if __name__ == "__main__":
    stage, split = sys.argv[1], sys.argv[2]
    assert split in ("test", "cal") and stage in ("masks", "feats"), __doc__
    masks(split, int(sys.argv[3]) if len(sys.argv) > 3 else 10**9) if stage == "masks" else feats(split)
