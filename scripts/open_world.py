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
import contextlib, functools, io, itertools, json, os, sys
import hashlib
import numpy as np, torch, torchvision

sys.path.insert(0, os.path.dirname(__file__))
import coco_detect as cd, coco_feats as cf, owod

T, A, THETA, RHO = cd.PIPE["T"], cd.PIPE["a"], cd.PIPE["theta"], cd.PIPE["rho"]  # picked on calibration (coco_detect.py sam cal)


@functools.lru_cache(None)
def _load(what):  # annotations / memory are loaded on first use, never at import
    from pycocotools.coco import COCO
    if what == "GT":
        return COCO(os.path.join(cf.ROOT, "annotations", "instances_val2017.json"))
    if what == "META":
        with open(os.path.join(cd.FEATS, "meta.json")) as f:
            return json.load(f)
    if what == "MEM":
        return cd.load_memory(os.path.join(cd.FEATS, "memory_t1.bin"))


def __getattr__(name):  # old module-level names, now lazy
    if name in ("GT", "META", "MEM"):
        return _load(name)
    if name == "CATS":
        return _load("META")["cats"]
    if name == "CIDX":
        return {c: i for i, c in enumerate(_load("META")["cats"])}
    raise AttributeError(name)


restrict = cd.restrict_memory


class Split:
    """SAM proposals of one split with everything the rules need, computed once."""

    def __init__(self, name):
        X, rows, recs = cd.sam_load(name)
        GT = _load("GT")
        self.build(X, rows, recs, {i: (GT.imgs[i]["height"], GT.imgs[i]["width"]) for i in recs})
        cidx = {c: i for i, c in enumerate(_load("META")["cats"])}
        self.best_iou, self.best_lab = np.zeros(len(self.rows)), np.full(len(self.rows), -1)
        self.objs = {}  # image -> (boxes, class index) of non-crowd objects >= 32^2
        for i in self.ids:
            anns = [a for a in GT.loadAnns(GT.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] >= cf.MIN_AREA]
            self.objs[i] = (np.array([a["bbox"] for a in anns], float).reshape(-1, 4), np.array([cidx[a["category_id"]] for a in anns], int))
            s = self.by.get(i)
            if s is not None and len(anns):
                M = cd.iou_mat(self.rows[s, 1:5], self.objs[i][0])
                self.best_iou[s], self.best_lab[s] = M.max(1), self.objs[i][1][M.argmax(1)]

    def build(self, X, rows, recs, hw):
        """Everything that needs no ground truth: X raw features, rows (image x y w h -1 sam_iou mask_index), recs, hw = image -> (h, w)."""
        self.rows = rows
        self.Xn = cd.normalize(X)
        self.ids = sorted(recs)
        self.by = {}
        for j, r in enumerate(rows):
            self.by.setdefault(int(r[0]), []).append(j)
        self.by = {i: np.array(s) for i, s in self.by.items()}
        self.sam_iou = rows[:, 6]
        self.area = np.array([recs[int(r[0])]["area"][int(r[7])] for r in rows], float)
        self.frac = np.array([a / (hw[int(r[0])][0] * hw[int(r[0])][1]) for a, r in zip(self.area, rows)])
        self.C = {i: cd.containment(recs[i], rows[s, 7], *hw[i]) for i, s in self.by.items()}

    def bits(self, m):
        return cd.score_proposals(m, self.Xn)


def novelty_threshold(cal, bo, known, p):
    """p-th percentile of the cheapest known-object cost over calibration SAM boxes of known objects (IoU >= 0.5)."""
    hit = (cal.best_iou >= 0.5) & np.isin(cal.best_lab, list(known))
    if not hit.any():
        raise ValueError("no calibration SAM boxes match a visible known object at IoU >= 0.5")
    return float(np.percentile(bo[hit], p))


def hide_folds(cal, n_known, learned=None):
    """4 folds of the known classes that have calibration objects (>= 32^2, not crowd). Tasks after the first only
    show their current classes in calibration images, so hiding an unobserved class would give no unknown objects."""
    available = set(range(n_known)) if learned is None else set(learned).intersection(range(n_known))
    seen = sorted({int(c) for _, cls in cal.objs.values() for c in cls if c in available})
    if len(seen) < 2:
        raise ValueError("hidden-class calibration needs at least two learned classes represented on calibration images")
    return [[int(c) for c in f] for f in np.array_split(seen, min(4, len(seen)))]


def detect(sp, lab, bo, saved, t_nov=None, a_max=None, rank=None, K=None, cal=None):
    """Known detections and unknown boxes per image (global row indices), via coco_detect.open_world_image, the same
    postprocess the demo uses. Settings: `cal` (a calibration artifact) or t_nov / a_max / rank / K over the defaults."""
    cal = {**(cal or {}), **{k: v for k, v in dict(t_nov=t_nov, a_max=a_max, rank=rank, K=K).items() if v is not None}}
    lab, score = lab.copy(), np.zeros(len(lab))
    known, unknown = {}, {}
    for i in sp.ids:
        s = sp.by.get(i, np.zeros(0, int))
        l, sc, k, u = cd.open_world_image(sp.rows[s, 1:5], sp.sam_iou[s], sp.area[s], sp.frac[s], sp.C[i] if len(s) else np.zeros((0, 0)),
                                          lab[s], bo[s], saved[s], cal)
        if len(s):
            lab[s], score[s] = l, sc
        known[i], unknown[i] = s[k], s[u]
    return lab, score, known, unknown


def metrics(sp, lab, score, saved, known, unknown, known_cls, unk_cls, with_ap=True):
    from pycocotools.cocoeval import COCOeval
    GT, CATS = _load("GT"), _load("META")["cats"]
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
        if dets:
            detected = GT.loadRes(dets)
        else:
            from pycocotools.coco import COCO
            detected = COCO()
            detected.dataset = {"images": GT.dataset["images"], "categories": GT.dataset["categories"], "annotations": []}
            detected.createIndex()
        E = COCOeval(GT, detected, "bbox")
        E.params.imgIds, E.params.catIds = sp.ids, [CATS[c] for c in sorted(known_cls)]
        E.params.areaRng = [[32 ** 2, 1e10]] * 4
        with contextlib.redirect_stdout(io.StringIO()):
            E.evaluate(); E.accumulate(); E.summarize()
        ap = (E.stats[0] * 100, E.stats[1] * 100)
    return {"mAP": ap[0], "AP50": ap[1], "U-recall": 100 * hit_u / max(n_u, 1), "A-OSE": int(aose), "unk/img": np.mean([len(unknown[i]) for i in sp.ids]), "n_unk_objects": n_u}


def memory_for(mem="memory_t1.bin", n_known=20, expected_hash=None):
    """The memory file (name in the features dir, or a path) restricted to classes 0..n_known-1."""
    return restrict(cd.load_memory(mem if os.path.exists(mem) else os.path.join(cd.FEATS, mem), expected_hash=expected_hash), range(n_known))


def tune(cal, M, n_known=20, score_known=None):
    """Dev tuning on calibration images only: the known classes seen in calibration images in 4 folds, one fold hidden
    from the memory at a time and standing in for the unknowns. Returns the pick (p, a_max, rank, K=10) with the
    highest dev U-recall."""
    grid = list(itertools.product((80, 90, 95), (0.5, 1.0), ("sam", "novelty", "area"), (10, 100)))
    folds = hide_folds(cal, n_known, M["label"])
    print(f"dev tuning on {len(cal.ids)} calibration images: {len(folds)} folds, {sum(map(len, folds))} of the {n_known} known classes hidden in turn")
    res = {g: [] for g in grid}
    for hidden in folds:
        known = sorted(set(M["label"]).intersection(range(n_known)).difference(hidden))
        lab, bo, saved = cal.bits(restrict(M, known)) if score_known is None else score_known(known)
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
    return pick


def calibrate(out=None, mem="memory_t1.bin", n_known=20):
    """Write the calibration artifact for (mem, n_known): dev tuning + t_nov on calibration images, never test."""
    cal, M = Split("cal"), memory_for(mem, n_known)
    pick = tune(cal, M, n_known)
    _, bo, _ = cal.bits(M)
    foreground = set(M["label"]).intersection(range(n_known))
    art = cd.make_calibration(mem, n_known, novelty_threshold(cal, bo, foreground, pick[0]), pick[0], pick[1], pick[2], 10)
    with open(mem if os.path.exists(mem) else os.path.join(cd.FEATS, mem), "rb") as f:
        art["memory_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    out = out or os.path.join(cd.FEATS, "ow_calibration.json")
    with open(out, "w") as f:
        json.dump(art, f, indent=1)
    print(f"calibration artifact -> {out}: {art}")
    return art


def export(cal, out, images=None, *, model=None, scorer=None):
    """Official M-OWODB test detections for scripts/owod_eval.py: the shared pipeline (detect, same as main) on the cached
    test SAM data with the calibration artifact `cal`, one COCO result list written to `out` (image_id = owod.py integer
    id, so evaluate with --data; category_id 1..80 = owod.CLASSES order, 81 = unknown scored by the artifact's rank key).
    Every official test image must have cached SAM data (images with no masks included); `images=N` is an explicit pilot
    on the first N official test images and must cover exactly those. Test ground truth is never read: only the image
    sizes / id mapping of the owod.py JSON and the official list. Nothing is written unless everything validates."""
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; export writes a new file")
    art = cd.load_calibration(cal)
    miss = [k for k in ("memory", "known", "t_nov", "p", "a_max", "rank", "K") if k not in art]
    if miss or art["rank"] not in ("sam", "novelty", "area") or not np.isfinite(art["t_nov"]):
        raise ValueError(f"{cal}: unusable calibration artifact (missing {miss}, rank {art.get('rank')!r}, t_nov {art.get('t_nov')!r})")
    with open(os.path.join(cf.ROOT, "annotations", "instances_val2017.json")) as f:
        ann = json.load(f)
    ow = ann.get("owod")
    if not ow:
        raise ValueError(f"{cf.ROOT} is not M-OWODB data from owod.py (no 'owod' block): ordinary COCO / VOC data cannot be exported")
    task = ow.get("task")
    try:
        ok = task in owod.TASKS and owod.train_task(str(ow["train_list"])) == (task, ow["visible_train"]) and ow["known"] == owod.known(task) \
            and ow["visible_train_ids"] == [owod.CLASSES.index(c) + 1 for c in ow["visible_train"]]
    except (KeyError, ValueError):
        ok = False
    if not ok or [(c["id"], c["name"]) for c in ann["categories"]] != [(i + 1, c) for i, c in enumerate(owod.CLASSES)]:
        raise ValueError(f"{cf.ROOT}: task / class mapping in the data does not match owod.CLASSES (task {task!r})")
    if _load("META")["cats"] != list(range(1, len(owod.CLASSES) + 1)):
        raise ValueError(f"{cd.FEATS}/meta.json: feature labels are not owod.CLASSES order (features from another dataset?)")
    if art["known"] != 20 * task:
        raise ValueError(f"{cal} was made for {art['known']} known classes, task {task} of the data has {20 * task}")
    imgs = {im["id"]: im for im in ann["images"] if im["id"] % 5 == 0}  # owod.py: test list -> ids 5, 10, 15, ...
    ids = sorted(imgs)
    if [imgs[i]["voc_id"] for i in ids] != owod.read_list(ow["root"], ow["test_list"]):
        raise ValueError(f"test images of {cf.ROOT} are not the official {ow['test_list']} list in order")
    n = len(ids) if images is None else images
    if not isinstance(n, int) or not 1 <= n <= len(ids):
        raise ValueError(f"images must be an integer in 1..{len(ids)}, got {images!r}")
    want = ids[:n]
    X, rows, recs = cd.sam_load("test")
    if set(recs) != set(want):
        raise ValueError(f"cached test SAM data has {len(recs)} images, expected {'the first %d of ' % n if n < len(ids) else 'all '}{len(ids)} official "
                         f"(missing {len(set(want) - set(recs))}, unexpected {len(set(recs) - set(want))}); run sam_props.py")
    by = {}
    for j, i in enumerate(rows[:, 0].astype(int)):
        by.setdefault(i, []).append(j)
    if set(by) - set(want):
        raise ValueError(f"feature rows of images outside the expected test images, e.g. {sorted(set(by) - set(want))[:3]}")
    for i in want:  # features must be exactly the masks of the SAM record, in its boxes
        r, js = recs[i], np.array(by.get(i, []), int)
        k = len(r["boxes"])
        o = js[np.argsort(rows[js, 7])]
        if not (len(r["area"]) == len(r["rle"]) == len(r["score"]) == k == len(js)) or (rows[o, 7] != np.arange(k)).any() \
                or not np.allclose(rows[o, 1:5], np.array(r["boxes"], float).reshape(k, 4)):
            raise ValueError(f"image {imgs[i]['voc_id']} (id {i}): SAM record and feature rows disagree (partial or mismatched features)")
    M = memory_for(art["memory"], art["known"], art.get("memory_sha256")) if model is None else model
    labels = set(np.asarray(M["label"]).tolist())
    if M["mu"].shape[1] != X.shape[1] or cd.BG not in labels or not labels.intersection(range(art["known"])):
        raise ValueError(f"{art['memory']}: need compatible feature dimensions, background and at least one known keyframe")
    dets, n_unknown = [], 0
    cats = _load("META")["cats"]
    # An official test split can have millions of 768-D rows. Transfer only each batch and its containment matrices.
    for start in range(0, n, 32):
        batch = want[start:start + 32]
        indices = np.array([j for i in batch for j in by.get(i, [])], dtype=np.int64)
        features = X[indices]
        if not np.isfinite(features).all():
            raise ValueError("non-finite test features")
        sp = Split.__new__(Split)
        sp.build(features, rows[indices], {i: recs[i] for i in batch}, {i: (imgs[i]["height"], imgs[i]["width"]) for i in batch})
        lab, bo, saved = sp.bits(M) if scorer is None else scorer(M, sp.Xn)
        lab, score, known, unknown = detect(sp, lab, bo, saved, cal=art)
        key = {"sam": sp.sam_iou, "novelty": bo - art["t_nov"], "area": sp.area}[art["rank"]]
        for i in batch:
            # Reserve the selected unknown boxes inside the official 100-detection budget.
            keep_known = known[i][:max(0, 100 - len(unknown[i]))]
            dets.extend({"image_id": i, "category_id": cats[int(lab[j])], "bbox": sp.rows[j, 1:5].tolist(), "score": float(score[j])} for j in keep_known)
            dets.extend({"image_id": i, "category_id": owod.UNKNOWN_ID, "bbox": sp.rows[j, 1:5].tolist(), "score": float(key[j])} for j in unknown[i])
            n_unknown += len(unknown[i])
    with open(out, "x") as f:
        json.dump(dets, f)
    tag = "all" if n == len(ids) else f"PILOT, first {n} of"
    print(f"{out}: {len(dets)} detections ({n_unknown} unknown) on {tag} {len(ids)} official test images\n"
          f"score: python3 scripts/owod_eval.py {ow['root']} {task} {out} --data {cf.ROOT}" + ("" if n == len(ids) else f" --images {n}"))
    return dets


def main(mem="memory_t1.bin", n_known=20, art=None):
    """Tune on calibration, run test once. `art`: a saved artifact to use instead of tuning."""
    cal, test = Split("cal"), Split("test")
    if art:
        art = cd.load_calibration(art)
        if (art["memory"], art["known"]) != (mem, n_known):
            raise ValueError("artifact was made for another memory / known classes")
    MEM = memory_for(mem, n_known, art.get("memory_sha256") if art else None)
    if art:
        pick = (art["p"], art["a_max"], art["rank"])
    else:
        pick = tune(cal, MEM, n_known)
    known, unk = list(range(n_known)), list(range(n_known, 80))
    lab, bo, saved = test.bits(MEM)
    _, bo_c, _ = cal.bits(MEM)
    t_old_unk, t_old_bg = cd.unknown_threshold(MEM)
    print(f"\ntest: {len(test.ids)} images, {n_known} known classes, {sum(int(np.isin(c, unk).sum()) for _, c in test.objs.values())} unknown-class objects")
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
    art = art or cd.make_calibration(mem, n_known, novelty_threshold(cal, bo_c, known, pick[0]), pick[0], pick[1], pick[2], 10)
    t = art["t_nov"]
    for K in (10, 100):
        l2, sc, kn, un = detect(test, lab, bo, saved, cal={**art, "K": K})
        r = metrics(test, l2, sc, saved, kn, un, known, unk)
        print(f"{f'new: novel + whole mask, K = {K}':<50}{r['mAP']:6.1f} {r['AP50']:5.1f} | {r['U-recall']:7.1f} {r['A-OSE']:6d} {r['unk/img']:8.1f}")
    print(f"(t_nov = {t:.0f} bits from calibration known objects; old thresholds {t_old_unk:.0f} / {t_old_bg:.0f})")


if __name__ == "__main__":
    # [calibrate] [out=PATH] [mem=memory_t1.bin] [known=20] [cal=ARTIFACT (main only)]
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    args = dict(mem=kw.get("mem", "memory_t1.bin"), n_known=int(kw.get("known", 20)))
    if sys.argv[1:2] == ["export"]:  # export cal=ARTIFACT out=FILE [images=N pilot]
        if set(kw) - {"cal", "out", "images"} or not {"cal", "out"} <= set(kw):
            sys.exit("usage: open_world.py export cal=ARTIFACT out=FILE [images=N]  (memory and classes come from the artifact)")
        export(kw["cal"], kw["out"], int(kw["images"]) if "images" in kw else None)
    elif sys.argv[1:2] == ["calibrate"]:
        calibrate(kw.get("out"), **args)
    else:
        main(**args, art=kw.get("cal"))
