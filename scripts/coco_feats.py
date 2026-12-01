"""DINOv2 features for the keyframe-memory detection test on COCO val2017.

Images split by id: id % 5 == 0 -> test (about 1,000), else train (about 4,000). Train images with id % 10 == 1
(about 500) are a calibration / validation split: the Rust memory does not learn them, and coco_detect.py sets its
unknown thresholds on them (tuning must also use them, never test).

Writes to datasets/coco/feats/ (.f32 = N x D little-endian float32 rows; .tsv = image_id x y w h label per row):
  {train,test}_gt     labelled boxes (area >= 32^2, not crowd); label 0..79 by sorted category id
  {train,test}_bg     random boxes that overlap no object (IoU < 0.3 and < 50% of any object inside), label 80
  train_pos           proposals with IoU >= 0.7 to an object (that object's label, up to 8 per image)
  train_hneg          proposals that overlap no object (as bg), up to 12 per image, label 80
  train_part          proposals with best IoU < 0.5 that are not background (parts of an object, or loose boxes
                      around one), up to 12 per image, label 80, as Fast R-CNN trains IoU < 0.5 proposals as background.
                      Opt-in for the memory (`manifold coco part`): it pulls real objects into background
  test_prop           proposals on test images (label -1)
Proposals = whole image + 0.75 / 0.5 sliding windows + up to 1,000 selective-search boxes, the same for train and test.
Selective search is seeded per image, so every run gives the same boxes.

Run: [COCO_SPLITS=train,test] [COCO_KINDS=gt,bg,...] .venv/bin/python scripts/coco_feats.py [max_images_per_split]
(COCO_KINDS rewrites only those files; the others are left as they are.)
M-OWODB: KF_DATA=<scripts/owod.py output>. Its JSON has an "owod" block; train images then keep only that task's
visible classes before any crop (gt, bg, pos, hneg, part) is chosen, so hidden objects can only ever be background.
"""
import ctypes, json, os, random, sys, time
from multiprocessing import Pool
import numpy as np, torch, cv2
from PIL import Image, ImageOps
from transformers import AutoModel

# KF_DATA: another dataset in the same layout (annotations/instances_val2017.json + val2017/), e.g. scripts/voc_to_coco.py
ROOT = os.environ.get("KF_DATA", os.path.join(os.path.dirname(__file__), "..", "datasets", "coco"))
OUT = os.environ.get("COCO_FEATS_OUT", os.path.join(ROOT, "feats"))
MODEL = "facebook/dinov2-base"
MIN_AREA, BG_PER_IMAGE, PROPS_PER_IMAGE, POS_PER_IMAGE, HNEG_PER_IMAGE, PART_PER_IMAGE = 32 * 32, 6, 1000, 8, 12, 12
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
KINDS = ("gt", "bg", "pos", "hneg", "part", "prop")


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def inside(box, obj):
    """Share of the object's box area that lies inside `box`."""
    iw = max(0, min(box[0] + box[2], obj[0] + obj[2]) - max(box[0], obj[0]))
    ih = max(0, min(box[1] + box[3], obj[1] + obj[3]) - max(box[1], obj[1]))
    return iw * ih / (obj[2] * obj[3] + 1e-9)


def in_crowd(box, anns):
    """At least half of the box lies inside a crowd region (COCOeval ignores detections there)."""
    return any(a["iscrowd"] and inside(a["bbox"], box) >= 0.5 for a in anns)


def is_background(box, anns):
    """IoU < 0.3 with every annotation (crowd included), no annotation more than half inside the box, and not
    mostly inside a crowd region (a box on one person of a crowd is not background)."""
    return all(iou(box, a["bbox"]) < 0.3 and inside(box, a["bbox"]) <= 0.5 for a in anns) and not in_crowd(box, anns)


def visible(anns, split, owod):
    """Annotations a training image may use: all of them, unless the data is M-OWODB (scripts/owod.py writes the
    "owod" block; it already drops hidden objects, this keeps a full-annotation JSON from leaking them). Test keeps all."""
    if owod is None or split == "test":
        return anns
    return [a for a in anns if a["category_id"] in owod["visible_train_ids"]]


def crop_u8(img, box, side=224, ctx=0.1):
    """Square crop around the box with 10% context, resized to side x side, uint8 HWC (normalized on the GPU)."""
    x, y, w, h = box
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + 2 * ctx)
    l, t = int(round(cx - s / 2)), int(round(cy - s / 2))
    return np.asarray(img.crop((l, t, l + int(round(s)), t + int(round(s)))).resize((side, side), Image.BICUBIC), dtype=np.uint8)


def crop(img, box, side=224, ctx=0.1):
    """Same crop, ImageNet-normalized float32 CHW (for single-image use)."""
    a = (crop_u8(img, box, side, ctx).astype(np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


def proposals(path, top=PROPS_PER_IMAGE, seed=1):
    """Whole image + 0.75 / 0.5 sliding windows + up to `top` selective-search (fast) boxes, computed on the image
    scaled to max side 500. Selective search orders its output with libc rand(), so it is seeded first."""
    cv2.setNumThreads(1)
    ctypes.CDLL(None).srand(max(1, seed))  # glibc treats srand(0) as srand(1)
    im = cv2.imread(path)
    H, W = im.shape[:2]
    out = [(0.0, 0.0, float(W), float(H))]
    for frac in (0.75, 0.5):
        w, h = W * frac, H * frac
        for fy in (0.0, 0.5, 1.0):
            for fx in (0.0, 0.5, 1.0):
                out.append((fx * (W - w), fy * (H - h), w, h))
    f = 500 / max(H, W)
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(cv2.resize(im, None, fx=f, fy=f))
    ss.switchToSelectiveSearchFast()
    n = 0
    for (x, y, w, h) in ss.process():
        x, y, w, h = x / f, min(y / f, H), min(w / f, W - x / f), min(h / f, H - y / f)
        if w * h >= MIN_AREA and w > 8 and h > 8:
            out.append((x, y, w, h))
            n += 1
            if n == top:
                break
    return out


def image_job(args):
    """All crops of one image (runs in a worker): returns (image_id, [(kind, box, label)], uint8 crops N x 224 x 224 x 3)."""
    im, anns, split, cat_idx, kinds = args
    path = os.path.join(ROOT, "val2017", im["file_name"])
    props = proposals(path, seed=im["id"]) if {"prop", "pos", "hneg", "part"} & set(kinds) else []
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # cv2.imread (proposals) applies EXIF rotation too
    rng = random.Random(im["id"])
    items = []
    for a in anns:
        if not a["iscrowd"] and a["area"] >= MIN_AREA and a["bbox"][2] > 8 and a["bbox"][3] > 8:
            items.append(("gt", tuple(map(float, a["bbox"])), cat_idx[a["category_id"]]))
    W, H, tries, got = im["width"], im["height"], 0, 0
    while got < BG_PER_IMAGE and tries < 300:
        tries += 1
        w, h = rng.uniform(0.1, 0.6) * W, rng.uniform(0.1, 0.6) * H
        b = (rng.uniform(0, W - w), rng.uniform(0, H - h), w, h)
        if is_background(b, anns):
            items.append(("bg", b, 80)); got += 1
    if split == "test":
        items += [("prop", b, -1) for b in props]
    else:
        P, N, Q = [], [], []
        for b in props:
            best = max(((iou(b, a["bbox"]), a) for a in anns), key=lambda t: t[0], default=(0.0, None))
            if best[0] >= 0.7 and not best[1]["iscrowd"] and best[1]["area"] >= MIN_AREA:
                P.append(("pos", b, cat_idx[best[1]["category_id"]]))
            elif is_background(b, anns):
                N.append(("hneg", b, 80))
            elif best[0] < 0.5 and not best[1]["iscrowd"] and not in_crowd(b, anns):
                Q.append(("part", b, 80))
        rng.shuffle(P), rng.shuffle(N), rng.shuffle(Q)  # Q last: P and N stay as in earlier runs
        items += P[:POS_PER_IMAGE] + N[:HNEG_PER_IMAGE] + Q[:PART_PER_IMAGE]
    items = [it for it in items if it[0] in kinds]
    crops = np.stack([crop_u8(img, b) for _, b, _ in items]) if items else np.zeros((0, 224, 224, 3), np.uint8)
    return im["id"], items, crops


class Writer:
    def __init__(self, name):
        self.f = open(os.path.join(OUT, name + ".f32"), "wb")
        self.t = open(os.path.join(OUT, name + ".tsv"), "w")
        self.n = 0

    def add(self, feats, rows):
        self.f.write(np.ascontiguousarray(feats, dtype="<f4").tobytes())
        for r in rows:
            self.t.write("\t".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + "\n")
        self.n += len(rows)

    def close(self):
        self.f.close(), self.t.close()


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9
    os.makedirs(OUT, exist_ok=True)
    ann = json.load(open(os.path.join(ROOT, "annotations", "instances_val2017.json")))
    cats = sorted(c["id"] for c in ann["categories"])
    cat_idx = {c: i for i, c in enumerate(cats)}
    json.dump({"cats": cats, "names": {c["id"]: c["name"] for c in ann["categories"]}, "model": MODEL}, open(os.path.join(OUT, "meta.json"), "w"))
    by_img = {}
    for a in ann["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    images = sorted(ann["images"], key=lambda im: im["id"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(u8):
        x = torch.from_numpy(u8).to(device).permute(0, 3, 1, 2).float().div_(255).sub_(mean).div_(std).to(dtype)
        return model(pixel_values=x).pooler_output.float().cpu().numpy()  # CLS token after layernorm

    for split in os.environ.get("COCO_SPLITS", "train,test").split(","):
        imgs = [im for im in images if (im["id"] % 5 == 0) == (split == "test")][:limit]
        kinds = ("gt", "bg", "prop") if split == "test" else ("gt", "bg", "pos", "hneg", "part")
        want = os.environ.get("COCO_KINDS")
        kinds = tuple(k for k in kinds if want is None or k in want.split(","))
        out = {k: Writer(f"{split}_{k}") for k in kinds}
        t0, done = time.time(), 0
        tasks = [(im, visible(by_img.get(im["id"], []), split, ann.get("owod")), split, cat_idx, kinds) for im in imgs]
        with Pool(max(1, min(16, len(tasks), os.cpu_count() or 1))) as pool:
            for s in range(0, len(tasks), 32):  # bounded slices keep the crop queue in RAM small
                for iid, items, crops in pool.imap(image_job, tasks[s : s + 32]):
                    feats = np.concatenate([embed(crops[i : i + 256]) for i in range(0, len(crops), 256)]) if len(crops) else np.zeros((0, 768), np.float32)
                    for k in kinds:
                        idx = [i for i, it in enumerate(items) if it[0] == k]
                        if idx:
                            out[k].add(feats[idx], [(iid, *items[i][1], items[i][2]) for i in idx])
                    done += 1
                print(f"{split}: {done}/{len(imgs)} images | " + ", ".join(f"{k} {w.n}" for k, w in out.items()) + f" | {time.time() - t0:.0f}s", flush=True)
        for w in out.values():
            w.close()
        print(f"{split} done: " + ", ".join(f"{k} {w.n}" for k, w in out.items()), flush=True)


if __name__ == "__main__":
    main()
