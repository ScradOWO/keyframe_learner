"""Open-world detection with SAM proposals and the task-1 keyframe memory (20 known classes + background).

Unknown rule: a SAM mask is an unknown object if
  novel  - its cheapest known-object keyframe costs more than t_nov bits, t_nov = the p-th percentile of that cost over
           calibration SAM boxes of known objects (so about (100 - p)% of known objects are called unknown), and
  whole  - it is not >= 80% inside a bigger SAM mask (a part of something else is not an object), and
  sized  - it covers at most a_max of the image (sky, floor and walls are the large masks).
Unknowns inside a known detection are dropped; the rest are ranked (by SAM IoU, novelty or area) and the best K per
image kept. (The old rule also asked for high background bits; on SAM boxes those do not separate unknown objects from
non-objects, AUROC 0.42.)

Tuning never sees unknown classes: on calibration images, 5 of the 20 known classes at a time are hidden from the
memory (their keyframes dropped; keyframes are learned per class, so this equals a memory that never learned them) and
act as the unknowns; 4 folds cover all 20. Test (real unknowns = the other 60 classes) is run once with the pick.

Metrics (objects >= 32^2, crowds ignored): known-class AP over the known classes, U-recall = unknown-class objects hit
(IoU >= 0.5) by an unknown box, A-OSE = unknown-class objects hit by a known-class box that saves bits over background.

Run: .venv/bin/python scripts/open_world.py   (needs memory_t1.bin and scripts/sam_props.py output for cal and test)
"""
import contextlib, io, itertools, json, os, sys
import numpy as np, torch, torchvision

sys.path.insert(0, os.path.dirname(__file__))
import coco_detect as cd, coco_feats as cf
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

META = json.load(open(os.path.join(cd.FEATS, "meta.json"))); CATS = META["cats"]; CIDX = {c: i for i, c in enumerate(CATS)}
GT = COCO(os.path.join(cf.ROOT, "annotations", "instances_val2017.json"))
MEM = cd.load_memory(os.path.join(cd.FEATS, "memory_t1.bin"))
T, A, THETA, RHO = 30.0, 1.0, 0.8, 1.0  # known-detection score and part test, picked on calibration (coco_detect.py sam cal)


def restrict(m, known):
    """The memory without the keyframes of object classes not in `known` (background kept)."""
    keep = np.isin(m["label"], list(known) + [cd.BG])
    k = torch.as_tensor(keep, device=cd.DEV)
    return {key: (v[keep] if isinstance(v, np.ndarray) else v[k]) for key, v in m.items()}


class Split:
    """SAM proposals of one split with everything the rules need, computed once."""

    def __init__(self, name):
        X, self.rows, recs = cd.sam_load(name)
        self.Xn = cd.normalize(X)
        self.ids = sorted(recs)
        self.by = {}
        for j, r in enumerate(self.rows):
            self.by.setdefault(int(r[0]), []).append(j)
        self.by = {i: np.array(s) for i, s in self.by.items()}
        self.sam_iou = self.rows[:, 6]
        self.area = np.array([recs[int(r[0])]["area"][int(r[7])] for r in self.rows], float)
        self.frac = np.array([a / (GT.imgs[int(r[0])]["height"] * GT.imgs[int(r[0])]["width"]) for a, r in zip(self.area, self.rows)])
        self.C, self.part = {}, np.zeros(len(self.rows), bool)
        self.best_iou, self.best_lab = np.zeros(len(self.rows)), np.full(len(self.rows), -1)
        self.objs = {}  # image -> (boxes, class index) of non-crowd objects >= 32^2
        for i, s in self.by.items():
            C = cd.containment(recs[i], self.rows[s, 7], GT.imgs[i]["height"], GT.imgs[i]["width"])
            self.C[i] = C
            a = self.area[s]
            self.part[s] = ((C >= THETA) & (a[None, :] > a[:, None])).any(1)
        for i in self.ids:
            anns = [a for a in GT.loadAnns(GT.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] >= cf.MIN_AREA]
            self.objs[i] = (np.array([a["bbox"] for a in anns], float).reshape(-1, 4), np.array([CIDX[a["category_id"]] for a in anns], int))
            s = self.by.get(i)
            if s is not None and len(anns):
                M = cd.iou_mat(self.rows[s, 1:5], self.objs[i][0])
                self.best_iou[s], self.best_lab[s] = M.max(1), self.objs[i][1][M.argmax(1)]

    def bits(self, m):
        L, bb = cd.class_bits(m, self.Xn)
        lab = L.argmin(1)
        bo = L[np.arange(len(L)), lab]
        return lab, bo, bb - bo


def novelty_threshold(cal, bo, known, p):
    """p-th percentile of the cheapest known-object cost over calibration SAM boxes of known objects (IoU >= 0.5)."""
    hit = (cal.best_iou >= 0.5) & np.isin(cal.best_lab, list(known))
    return float(np.percentile(bo[hit], p))


def detect(sp, lab, bo, saved, t_nov, a_max, rank, K):
    """Known detections (as in coco_detect.sam_eval) and unknown boxes per image."""
    unk = (bo > t_nov) & ~sp.part & (sp.frac <= a_max)
    score = cd.sam_score(saved, sp.sam_iou, T, A)
    lab = np.where(unk, -1, lab)
    key = {"sam": sp.sam_iou, "novelty": bo - t_nov, "area": sp.area}[rank]
    known, unknown = {}, {}
    for i in sp.ids:
        s = sp.by.get(i, np.zeros(0, int))
        if not len(s):
            known[i] = unknown[i] = np.zeros(0, int)
            continue
        part = cd.sam_parts(lab[s], saved[s], score[s], sp.area[s], sp.C[i], THETA, RHO)
        k = s[~part & (lab[s] >= 0)]
        if len(k):
            b = torch.tensor(sp.rows[k, 1:5], dtype=torch.float32); b[:, 2:] += b[:, :2]
            k = k[torchvision.ops.batched_nms(b, torch.tensor(score[k], dtype=torch.float32), torch.tensor(lab[k]), 0.5).numpy()[:100]]
        u = s[~part & (lab[s] < 0)]
        if len(u):
            b = torch.tensor(sp.rows[u, 1:5], dtype=torch.float32); b[:, 2:] += b[:, :2]
            u = u[torchvision.ops.nms(b, torch.tensor(key[u], dtype=torch.float32), 0.5).numpy()[:K]]
        known[i], unknown[i] = k, u
    return lab, score, known, unknown


def metrics(sp, lab, score, saved, known, unknown, known_cls, unk_cls, with_ap=True):
    hit_u = n_u = aose = 0
    dets = []
    for i in sp.ids:
        boxes, cls = sp.objs[i]
        k, u = known[i], unknown[i]
        dets += [{"image_id": i, "category_id": CATS[int(lab[j])], "bbox": [float(v) for v in sp.rows[j, 1:5]], "score": float(score[j])} for j in k]
        ub = boxes[np.isin(cls, list(unk_cls))]
        n_u += len(ub)
        if len(ub) and len(u):
            hit_u += (cd.iou_mat(ub, sp.rows[u, 1:5]).max(1) >= 0.5).sum()
        kk = k[saved[k] > 0]
        if len(ub) and len(kk):
            aose += (cd.iou_mat(ub, sp.rows[kk, 1:5]).max(1) >= 0.5).sum()
    ap = (float("nan"), float("nan"))
    if with_ap:
        E = COCOeval(GT, GT.loadRes(dets), "bbox")
        E.params.imgIds, E.params.catIds = sp.ids, [CATS[c] for c in sorted(known_cls)]
        E.params.areaRng = [[32 ** 2, 1e10]] * 4
        with contextlib.redirect_stdout(io.StringIO()):
            E.evaluate(); E.accumulate(); E.summarize()
        ap = (E.stats[0] * 100, E.stats[1] * 100)
    return {"mAP": ap[0], "AP50": ap[1], "U-recall": 100 * hit_u / max(n_u, 1), "A-OSE": int(aose), "unk/img": np.mean([len(unknown[i]) for i in sp.ids]), "n_unk_objects": n_u}


def main():
    cal, test = Split("cal"), Split("test")
    grid = list(itertools.product((80, 90, 95), (0.5, 1.0), ("sam", "novelty", "area"), (10, 100)))
    folds = [list(range(5 * f, 5 * f + 5)) for f in range(4)]
    print(f"dev tuning on {len(cal.ids)} calibration images: 4 folds, 5 of the 20 known classes hidden per fold")
    res = {g: [] for g in grid}
    for hidden in folds:
        known = [c for c in range(20) if c not in hidden]
        lab, bo, saved = cal.bits(restrict(MEM, known))
        for g in grid:
            p, a_max, rank, K = g
            t = novelty_threshold(cal, bo, known, p)
            l2, sc, kn, un = detect(cal, lab, bo, saved, t, a_max, rank, K)
            res[g].append(metrics(cal, l2, sc, saved, kn, un, known, hidden, with_ap=False))
    print("p   a_max rank      K  | dev U-recall  A-OSE  unknowns/img (mean of 4 folds)")
    rows = []
    for g, r in res.items():
        ur, ao, ui = np.mean([x["U-recall"] for x in r]), np.mean([x["A-OSE"] for x in r]), np.mean([x["unk/img"] for x in r])
        rows.append((g, ur, ao, ui))
        print(f"{g[0]:<4}{g[1]:<6}{g[2]:<9}{g[3]:>4} | {ur:9.1f} {ao:7.1f} {ui:8.1f}")
    # pick at the K = 10 budget (a fixed number of unknown boxes per image), highest dev U-recall
    pick = max((r for r in rows if r[0][3] == 10), key=lambda r: r[1])[0]
    print(f"picked on dev: p={pick[0]} a_max={pick[1]} rank={pick[2]} (reported at K = 10 and K = 100)")

    known, unk = list(range(20)), list(range(20, 80))
    lab, bo, saved = test.bits(MEM)
    lab_c, bo_c, _ = cal.bits(MEM)
    t_old_unk, t_old_bg = cd.unknown_threshold(MEM)
    print(f"\ntest: {len(test.ids)} images, 20 known classes, {sum(int(np.isin(c, unk).sum()) for _, c in test.objs.values())} unknown-class objects")
    print("rule                                              known mAP  AP50 | U-recall  A-OSE  unknowns/img")
    # old rule: object bits > p95 of calibration selective-search positives AND background bits > p95 of hard negatives
    bb = bo + saved
    old = (bo > t_old_unk) & (bb > t_old_bg)
    sp_lab = np.where(old, -1, lab)
    score = cd.sam_score(saved, test.sam_iou, T, A)
    kn, un = {}, {}
    for i in test.ids:
        s = test.by.get(i, np.zeros(0, int))
        part = cd.sam_parts(sp_lab[s], saved[s], score[s], test.area[s], test.C[i], THETA, RHO) if len(s) else np.zeros(0, bool)
        k = s[~part & (sp_lab[s] >= 0)] if len(s) else s
        if len(k):
            b = torch.tensor(test.rows[k, 1:5], dtype=torch.float32); b[:, 2:] += b[:, :2]
            k = k[torchvision.ops.batched_nms(b, torch.tensor(score[k], dtype=torch.float32), torch.tensor(sp_lab[k]), 0.5).numpy()[:100]]
        kn[i], un[i] = k, (s[~part & (sp_lab[s] < 0)] if len(s) else s)
    r = metrics(test, sp_lab, score, saved, kn, un, known, unk)
    print(f"{'old: novel AND unlike background (bits)':<50}{r['mAP']:6.1f} {r['AP50']:5.1f} | {r['U-recall']:7.1f} {r['A-OSE']:6d} {r['unk/img']:8.1f}")
    t = novelty_threshold(cal, bo_c, known, pick[0])
    for K in (10, 100):
        l2, sc, kn, un = detect(test, lab, bo, saved, t, pick[1], pick[2], K)
        r = metrics(test, l2, sc, saved, kn, un, known, unk)
        print(f"{f'new: novel + whole mask, K = {K}':<50}{r['mAP']:6.1f} {r['AP50']:5.1f} | {r['U-recall']:7.1f} {r['A-OSE']:6d} {r['unk/img']:8.1f}")
    print(f"(t_nov = {t:.0f} bits from calibration known objects; old thresholds {t_old_unk:.0f} / {t_old_bg:.0f})")


if __name__ == "__main__":
    main()
