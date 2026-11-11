"""Proposal recall@0.5 of candidate proposal methods on COCO val2017 *train* images (id % 5 != 0), objects >= 32^2.
Used to pick the proposal method without touching the test images.

Run: .venv/bin/python scripts/proposal_recall.py [n_images]
"""
import json, os, sys, time
from multiprocessing import Pool
import cv2

sys.path.insert(0, os.path.dirname(__file__))
import coco_feats as cf

EDGE_MODEL = os.path.join(cf.ROOT, "..", "edgeboxes", "model.yml.gz")


def windows(W, H):
    out = [(0.0, 0.0, float(W), float(H))]
    for frac in (0.75, 0.5):
        w, h = W * frac, H * frac
        for fy in (0.0, 0.5, 1.0):
            for fx in (0.0, 0.5, 1.0):
                out.append((fx * (W - w), fy * (H - h), w, h))
    return out


def run(path):
    cv2.setNumThreads(1)
    im = cv2.imread(path)
    H, W = im.shape[:2]
    f = 500 / max(H, W)
    small = cv2.resize(im, None, fx=f, fy=f)
    keep = lambda bs: [(x / f, y / f, w / f, h / f) for (x, y, w, h) in bs if (w / f) * (h / f) >= cf.MIN_AREA and w / f > 8 and h / f > 8]
    t = time.time()
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(small)
    ss.switchToSelectiveSearchFast()
    s = keep(ss.process())
    t_ss = time.time() - t
    t = time.time()
    ed = cv2.ximgproc.createStructuredEdgeDetection(EDGE_MODEL)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    edges = ed.detectEdges(rgb)
    orient = ed.computeOrientation(edges)
    edges = ed.edgesNms(edges, orient)
    eb = cv2.ximgproc.createEdgeBoxes()
    eb.setMaxBoxes(2000)
    boxes = eb.getBoundingBoxes(edges, orient)
    e = keep(boxes[0] if isinstance(boxes, tuple) else boxes)
    t_eb = time.time() - t
    win = windows(W, H)
    return {"ss300": win + s[:300], "ss1000": win + s[:1000], "eb300": win + e[:300], "eb1000": win + e[:1000],
            "ss150+eb150": win + s[:150] + e[:150], "ss500+eb500": win + s[:500] + e[:500], "t_ss": t_ss, "t_eb": t_eb}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    ann = json.load(open(os.path.join(cf.ROOT, "annotations", "instances_val2017.json")))
    by_img = {}
    for a in ann["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    imgs = [im for im in sorted(ann["images"], key=lambda im: im["id"]) if im["id"] % 5 != 0][:n]
    with Pool(min(16, os.cpu_count())) as p:
        res = p.map(run, [os.path.join(cf.ROOT, "val2017", im["file_name"]) for im in imgs], chunksize=2)
    keys = [k for k in res[0] if not k.startswith("t_")]
    hit = {k: 0 for k in keys}; tot = 0; nbox = {k: 0 for k in keys}
    for im, r in zip(imgs, res):
        for a in by_img.get(im["id"], []):
            if a["iscrowd"] or a["area"] < cf.MIN_AREA:
                continue
            tot += 1
            for k in keys:
                hit[k] += any(cf.iou(a["bbox"], b) >= 0.5 for b in r[k])
        for k in keys:
            nbox[k] += len(r[k])
    print(f"{len(imgs)} train images, {tot} objects >= 32^2 | per image: selective search {sum(r['t_ss'] for r in res) / len(res):.2f}s, edge boxes {sum(r['t_eb'] for r in res) / len(res):.2f}s (1 core)")
    for k in keys:
        print(f"  {k:<14} recall@0.5 {100 * hit[k] / tot:5.1f}%  | {nbox[k] / len(imgs):6.0f} boxes/image")


if __name__ == "__main__":
    main()
