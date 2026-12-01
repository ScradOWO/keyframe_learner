"""M-OWODB detection metrics on the official test list, read straight from the official XMLs (not from the COCO JSON).

The metric definitions below follow ORE's detectron2/evaluation/pascal_voc_evaluation.py.
This adapter keeps full-precision detections and defines empty-class and score-tie behavior for small fixtures.
Full official prediction-file parity still needs a run against that evaluator before reporting benchmark results.
- Ground truth: classes after task K become "unknown". Difficult objects are ignored (not counted, and a detection
  whose best match is difficult is neither TP nor FP), for every class including unknown.
- Matching per class, detections in descending score (ties keep input order): best-IoU ground truth of that class in the
  image; IoU > 0.5 (strict, as voc_eval) and free -> TP; already taken -> FP (duplicate); below -> FP.
  IoU on continuous [x, y, w, h] boxes, which equals voc_eval's +1 pixel rule on 1-based XML corners.
- AP: VOC07 11-point by default (ORE registers its sets as year 2007); --area gives all-point (VOC2010+) AP.
  A class with no non-difficult ground truth in the evaluated images has no AP and is left out of every mean.
- known / previously known / current mAP: mean AP over classes of tasks 1..K / 1..K-1 / K.
- U-recall: recall of "unknown" detections against unknown ground truth over all detections given.
- A-OSE: known-class detections with IoU > 0.5 to an unknown object (ORE's is_unk, any detection, TP or not).
- WI at recall 0.8: per known class with ground truth and detections, the point of its PR list whose recall is closest
  to 0.8 (first on ties); WI = sum of is_unk counted up to there / sum of TP + FP up to there.
No per-image cap is applied: pass the same top-N per image the method reports (ORE uses detectron2's 100).

Detections: a COCO result list [{"image_id", "category_id", "bbox": [x, y, w, h], "score"}]. category_id 1..80 =
owod.CLASSES order, owod.UNKNOWN_ID (81) = unknown. image_id is the integer id of the owod.py data (pass --data) or
the official string id.

Run: python3 scripts/owod_eval.py ROOT TASK DETS.json [--data datasets/owod/t1_train] [--test all_task_test]
     [--images N] [--area]
--images N scores the first N test images only; the output then says PILOT, not a benchmark result.
"""
import argparse, itertools, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from owod import CLASSES, TASKS, UNKNOWN_ID, known, test_gt

THR, RECALL = 0.5, 0.8


def iou(a, b):
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih)


def voc_ap(rec, prec, use_07=True):
    if use_07:
        # t * 0.1 (not t / 10) reproduces np.arange(0, 1.1, 0.1) of voc_eval exactly, e.g. 0.30000000000000004
        return sum(max((p for r, p in zip(rec, prec) if r >= t * 0.1), default=0.0) for t in range(11)) / 11
    mrec, mpre = [0.0] + rec + [1.0], [0.0] + prec + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1] for i in range(len(mrec) - 1) if mrec[i + 1] != mrec[i])


def match(gt, dets, c):
    """(npos, cumulative TP, cumulative FP, cumulative is_unk) of class c's detections [(image, score, box)], score-sorted."""
    npos = sum(o[0] == c and not o[2] for objs in gt.values() for o in objs)
    taken, tp, fp, unk = set(), [], [], []
    for img, _, b in dets:
        objs = gt[img]
        best, j = max(((iou(b, o[1]), k) for k, o in enumerate(objs) if o[0] == c), key=lambda t: t[0], default=(0.0, -1))
        t = f = 0
        if best <= THR:
            f = 1
        elif not objs[j][2]:
            t, f = ((0, 1) if (img, j) in taken else (1, 0))
            taken.add((img, j))
        tp.append(t), fp.append(f)
        unk.append(int(c != "unknown" and any(o[0] == "unknown" and iou(b, o[1]) > THR for o in objs)))
    return npos, list(itertools.accumulate(tp)), list(itertools.accumulate(fp)), list(itertools.accumulate(unk))


def evaluate(gt, dets, task, use_07=True):
    """gt: {image: [(class, [x, y, w, h], difficult)]} with real class names; dets: [(image, class or "unknown", score, box)].
    APs and U-recall in percent, WI as a fraction, A-OSE as a count; None where undefined."""
    K = known(task)
    ks = set(K)
    by = {c: [] for c in K + ["unknown"]}
    for img, c, s, b in dets:
        if img not in gt:
            raise ValueError(f"detection on image {img!r}, which is not in the evaluated test images")
        if c not in by:
            raise ValueError(f"detection of class {c!r}, which is not known at task {task}")
        by[c].append((img, s, b))
    gt = {i: [(c if c in ks else "unknown", b, d) for c, b, d in objs] for i, objs in gt.items()}
    ap, aose, wi_unk, wi_all, urec = {}, 0, 0, 0, None
    for c, D in by.items():
        D.sort(key=lambda d: -d[1])
        npos, tp, fp, unk = match(gt, D, c)
        rec = [t / npos for t in tp] if npos else []
        if c == "unknown":
            urec = (100 * rec[-1] if rec else 0.0) if npos else None
            continue
        ap[c] = 100 * voc_ap(rec, [t / max(t + f, 1e-12) for t, f in zip(tp, fp)], use_07) if npos else None
        aose += unk[-1] if unk else 0
        if rec:
            i = min(range(len(rec)), key=lambda i: abs(rec[i] - RECALL))
            wi_unk, wi_all = wi_unk + unk[i], wi_all + tp[i] + fp[i]
    mean = lambda cs: (lambda v: sum(v) / len(v) if v else None)([ap[c] for c in cs if ap[c] is not None])
    return {"known mAP": mean(K), "prev mAP": mean(known(task - 1)), "cur mAP": mean(TASKS[task]), "U-recall": urec,
            "WI": wi_unk / wi_all if wi_all else 0.0, "A-OSE": aose, "AP": ap}


def load_dets(path, data=None):
    """COCO result list -> [(official id, class, score, box)]; integer image ids are mapped through the owod.py JSON."""
    vid = {}
    if data:
        with open(os.path.join(data, "annotations", "instances_val2017.json")) as f:
            vid = {im["id"]: im["voc_id"] for im in json.load(f)["images"]}
    out = []
    with open(path) as f:
        detections = json.load(f)
    for d in detections:
        i = d["image_id"]
        if not isinstance(i, str):
            if i not in vid:
                raise ValueError(f"integer image id {i} with no mapping (pass --data, the owod.py output folder)")
            i = vid[i]
        cid = d["category_id"]
        if not 1 <= cid <= UNKNOWN_ID:
            raise ValueError(f"category_id {cid} outside 1..{UNKNOWN_ID}")
        out.append((i, "unknown" if cid == UNKNOWN_ID else CLASSES[cid - 1], float(d["score"]), [float(v) for v in d["bbox"]]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root"), p.add_argument("task", type=int, choices=[1, 2, 3, 4]), p.add_argument("dets")
    p.add_argument("--data"), p.add_argument("--test", default="all_task_test"), p.add_argument("--images", type=int), p.add_argument("--area", action="store_true")
    a = p.parse_args()
    gt = test_gt(a.root, a.test)
    n_all = len(gt)
    if a.images:
        gt = dict(itertools.islice(gt.items(), a.images))
    dets = load_dets(a.dets, a.data)
    if a.images:
        dets = [d for d in dets if d[0] in gt]
    r = evaluate(gt, dets, a.task, not a.area)
    f = lambda v: "n/a" if v is None else f"{v:.2f}"
    tag = f"PILOT: first {len(gt)} of {n_all} images, not a benchmark result" if len(gt) < n_all else f"all {n_all} images of {a.test}"
    print(f"M-OWODB task {a.task}, AP50 ({'11-point' if not a.area else 'all-point'}), {tag}")
    print(f"known mAP {f(r['known mAP'])} | prev {f(r['prev mAP'])} | current {f(r['cur mAP'])} | U-recall {f(r['U-recall'])} | "
          f"WI@0.8 {r['WI']:.4f} | A-OSE {r['A-OSE']}")


if __name__ == "__main__":
    main()
