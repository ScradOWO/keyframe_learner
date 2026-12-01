"""VOC pilot (HANDOFF section 6, fix 1): does a learned objectness ranker on SAM mask geometry beat the hand-set score?

Frozen memory (memory.bin), saved SAM masks and DINOv2 features; reads, never writes (except an explicit --save PATH).
CPU only, at most 4 threads (set in main, not at import).

  KF_DATA=datasets/voc .venv/bin/python scripts/objectness.py                   # calibration report (no test files opened)
  KF_DATA=datasets/voc .venv/bin/python scripts/objectness.py --save R.json     # ... and export the full-calibration ranker
  KF_DATA=datasets/voc .venv/bin/python scripts/objectness.py --evaluate R.json # fixed heldout test, no fitting, no tuning

Arms (labels, unknown rule, part rule, per-class NMS 0.5, top 100 per image are the same code and values for both):
  baseline   score = sigmoid(saved bits / 100) x SAM IoU          (T=100, a=1, theta=0.8, rho=0: picked before this test)
  candidate  score = sigmoid(saved bits / 100) x P(whole object)  (P from a logistic ranker on geometry, SAM IoU a feature)
Ranker: L2 logistic regression (l2 = 1, fixed, not tuned). Target: mask box has IoU >= 0.5 with a known, non-crowd
(non-difficult), >= 32^2 object. Masks that only match crowd or too-small objects are left out of the fit (COCOeval
ignores them too). Features exist at inference (FEATURES, in order). SAM stability is not saved, so it is not used.
Out-of-fold: 5 image-disjoint folds (sorted image id, rank % 5); each image is scored by the ranker fit on the other four.
Leakage: the unknown thresholds (coco_detect.unknown_threshold: calibration proposal crops, not SAM masks) are computed once,
before any fold, are identical for both arms and do not depend on the ranker. --evaluate uses the thresholds saved with the
ranker and refuses a memory whose SHA256 differs from the one it was trained with.

Shared demo use: model = load(path); score = score_image(model, boxes, area, sam_iou, image_area, containment, saved, object_bits).
"""
import contextlib, hashlib, io, json, os, sys
import numpy as np

T, A, THETA, RHO, NFOLD = 100.0, 1.0, 0.8, 0.0, 5
VERSION = 1
MEMORY = "memory.bin"
FEATURES = ["log_area_share", "log_fill", "log_aspect", "log_area_vs_max", "inside_bigger", "inside_credible",
            "log1p_kids", "sam_iou", "bits_saved/100", "object_bits/100"]


def _cd():
    """coco_detect / coco_feats, imported on first use (they read env at import: main sets it first)."""
    sys.path.insert(0, os.path.dirname(__file__))
    import coco_detect, coco_feats
    return coco_detect, coco_feats


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def folds(ids, k=NFOLD):
    """image id -> fold, by rank in the sorted ids (deterministic, image-disjoint, sizes differ by at most 1)."""
    return {int(i): n % k for n, i in enumerate(sorted(ids))}


def geometry(box, area, sam_iou, img_area, C, saved, bo):
    """Inference-time features of the masks of one image (n x 10, columns = FEATURES). C[a, b] = share of mask a inside mask b."""
    bigger = area[None, :] > area[:, None]  # [a, b]: b is bigger than a
    cred = bigger & (saved[None, :] > 0)
    inside = lambda M: np.where(M, C, 0).max(1)
    kids = ((C.T >= THETA) & bigger.T).sum(1)  # masks (>= theta) inside this one
    return np.stack([np.log(area / img_area), np.log(area / (box[:, 2] * box[:, 3])), np.log(box[:, 2] / box[:, 3]), np.log(area / area.max()),
                     inside(bigger), inside(cred), np.log1p(kids), sam_iou, np.clip(saved / 100, -10, 10), bo / 100], 1)


def _sig(s):
    return 1 / (1 + np.exp(-np.clip(s, -50, 50)))


def fit(X, y, l2=1.0, iters=50):
    """L2 logistic regression by Newton steps on standardized features (intercept unpenalized). Returns the model dict."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z, w = np.c_[np.ones(len(X)), (X - mu) / sd], np.zeros(X.shape[1] + 1)
    R = l2 * np.eye(len(w)); R[0, 0] = 0
    for _ in range(iters):
        p = _sig(Z @ w)
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + R + 1e-9 * np.eye(len(w)), Z.T @ (p - y) + R @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return dict(version=VERSION, features=list(FEATURES), l2=l2, mu=mu, sd=sd, w=w, settings=dict(T=T, A=A, theta=THETA, rho=RHO))


def predict(model, X):
    """P(whole object) for feature rows X (columns = model['features'])."""
    return _sig(np.c_[np.ones(len(X)), (X - model["mu"]) / model["sd"]] @ model["w"])


def fit_predict(Xtr, ytr, Xte, l2=1.0, iters=50):
    return predict(fit(Xtr, ytr, l2, iters), Xte)


def _candidate(model, F, saved):
    """Candidate score: sigmoid(bits saved / T) x P(whole object); the one formula for eval and demo."""
    return predict(model, F) * _sig(saved / model["settings"]["T"])


def score_image(model, boxes, area, sam_iou, image_area, containment, saved, object_bits):
    """Candidate scores (n,) of one image's SAM masks. boxes xywh (n x 4), area/sam_iou/saved/object_bits (n,),
    image_area = h*w, containment[a, b] = share of mask a inside mask b (coco_detect.containment). saved = bits saved over
    background, object_bits = cheapest known-object bits (coco_detect.score_proposals)."""
    if len(boxes) == 0:
        return np.zeros(0)
    boxes, area, sam_iou, saved, object_bits = (np.asarray(v, float) for v in (boxes, area, sam_iou, saved, object_bits))
    return _candidate(model, geometry(boxes, area, sam_iou, image_area, np.asarray(containment, float), saved, object_bits), saved)


def save(path, model, extra):
    """Write the ranker as JSON (no pickle) with a checksum over the payload; never overwrites. extra: memory, thresholds, inputs, ..."""
    p = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in {**model, **extra}.items()}
    p["checksum"] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    with open(path, "x") as f:
        json.dump(p, f, indent=1, sort_keys=True)


def load(path):
    """Read and verify a saved ranker (version, checksum, feature order); arrays restored."""
    with open(path) as f:
        p = json.load(f)
    chk = p.pop("checksum", None)
    if chk != hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest():
        raise ValueError(f"{path}: ranker checksum mismatch")
    if p.get("version") != VERSION or p.get("features") != FEATURES:
        raise ValueError(f"{path}: incompatible ranker version or feature order")
    return {**p, **{k: np.array(p[k]) for k in ("mu", "sd", "w")}}


def detect(rows, by, ids, lab, score, part):
    """Known detections per image, as coco_detect.sam_eval: drop parts and unknowns, per-class NMS 0.5, top 100."""
    import torch, torchvision
    dets = []
    for i in ids:
        s = by.get(i, np.zeros(0, int))
        k = s[~part[s] & (lab[s] >= 0)]
        if len(k):
            b = torch.tensor(rows[k, 1:5], dtype=torch.float32); b[:, 2:] += b[:, :2]
            k = k[torchvision.ops.batched_nms(b, torch.tensor(score[k], dtype=torch.float32), torch.tensor(lab[k]), 0.5).numpy()[:100]]
        dets += [(i, int(lab[j]), rows[j, 1:5], float(score[j])) for j in k]
    return dets


def coco_ap(gt, cats, ids, dets):
    """(AP, AP50) in percent over the given images, objects >= 32^2, crowds ignored (as sam_eval)."""
    from pycocotools.cocoeval import COCOeval
    ids = set(ids)
    res = [{"image_id": i, "category_id": cats[l], "bbox": [float(v) for v in b], "score": c} for i, l, b, c in dets if i in ids]
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt, gt.loadRes(res), "bbox")
        E.params.imgIds, E.params.catIds, E.params.areaRng = sorted(ids), cats, [[32 ** 2, 1e10]] * 4
        E.evaluate(); E.accumulate(); E.summarize()
    return E.stats[0] * 100, E.stats[1] * 100


def prepare(split, m, thr, gt):
    """Everything both arms and the ranker need for one split: labels (unknown rule with thr = (t_unk, t_bg)), baseline
    score, parts, geometry features, whole-object targets and fit-ignore mask."""
    cd, cf = _cd()
    X, rows, recs = cd.sam_load(split)
    L, bb = cd.class_bits(m, cd.normalize(X)); del X
    lab = L.argmin(1); bo = L[np.arange(len(L)), lab]; saved = bb - bo
    lab = np.where((bo > thr[0]) & (bb > thr[1]), -1, lab)
    sam_iou = rows[:, 6]
    area = np.array([recs[int(r[0])]["area"][int(r[7])] for r in rows], float)
    by = {}
    for j, r in enumerate(rows):
        by.setdefault(int(r[0]), []).append(j)
    by = {i: np.array(s) for i, s in by.items()}
    F, y, skip, part = np.zeros((len(rows), len(FEATURES))), np.zeros(len(rows), bool), np.zeros(len(rows), bool), np.zeros(len(rows), bool)
    base = cd.sam_score(saved, sam_iou, T, A)
    for i, s in by.items():
        im = gt.imgs[i]
        C = cd.containment(recs[i], rows[s, 7], im["height"], im["width"])
        F[s] = geometry(rows[s, 1:5], area[s], sam_iou[s], im["height"] * im["width"], C, saved[s], bo[s])
        part[s] = cd.sam_parts(lab[s], saved[s], base[s], area[s], C, THETA, RHO)  # rho = 0: independent of the score, same for both arms
        anns = gt.loadAnns(gt.getAnnIds(imgIds=i))
        best = lambda sel: cd.iou_mat(rows[s, 1:5], np.array([a["bbox"] for a in anns if sel(a)], float).reshape(-1, 4)).max(1, initial=0)
        elig = lambda a: not a["iscrowd"] and a["area"] >= cf.MIN_AREA
        y[s] = best(elig) >= 0.5
        skip[s] = ~y[s] & (best(lambda a: not elig(a)) >= 0.5)
    return dict(rows=rows, ids=sorted(recs), by=by, lab=lab, saved=saved, sam_iou=sam_iou, base=base, part=part, F=F, y=y, skip=skip)


def report(S, gt, cats, arms, groups=()):
    """Print AP / AP50 (pooled, then per image group) and dets/img for each (name, score) arm; returns {name: [pooled, *groups]}."""
    print(f"{'':<22}{'AP':>6}{'AP50':>7}" + (" | AP50 by fold" if groups else ""))
    out = {}
    for name, score in arms:
        dets = detect(S["rows"], S["by"], S["ids"], S["lab"], score, S["part"])
        out[name] = [coco_ap(gt, cats, S["ids"], dets)] + [coco_ap(gt, cats, g, dets) for g in groups]
        print(f"{name:<22}{out[name][0][0]:6.1f}{out[name][0][1]:7.1f}" + (" | " + " ".join(f"{v[1]:5.1f}" for v in out[name][1:]) if groups else "")
              + f" | {len(dets) / len(S['ids']):.1f} dets/img")
    return out


def _gt(cf):
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(os.path.join(cf.ROOT, "annotations", "instances_val2017.json"))


def calibrate(save_path=None):
    cd, cf = _cd()
    cats = json.load(open(os.path.join(cd.FEATS, "meta.json")))["cats"]
    gt = _gt(cf)
    mem = os.path.join(cd.FEATS, MEMORY)
    m = cd.load_memory(mem)
    thr = cd.unknown_threshold(m)  # once, before any fold, shared by both arms
    S = prepare("cal", m, thr, gt)
    ids, rows, F, y, skip = S["ids"], S["rows"], S["F"], S["y"], S["skip"]
    fm = folds(ids)  # once
    fold = np.array([fm[int(i)] for i in rows[:, 0]])
    p = np.zeros(len(rows))
    for f in range(NFOLD):
        tr = (fold != f) & ~skip
        p[fold == f] = fit_predict(F[tr], y[tr].astype(float), F[fold == f])
    cand = p * _sig(S["saved"] / T)
    print(f"VOC calibration: {len(ids)} images, {len(rows)} SAM masks, {int(y.sum())} whole-object targets, {int(skip.sum())} ignored in fit | "
          f"unknown thresholds {thr[0]:.0f} / {thr[1]:.0f} | {NFOLD} image-disjoint folds, out-of-fold scores")
    out = report(S, gt, cats, (("baseline T=100 a=1", S["base"]), ("candidate ranker", cand)), [[i for i in ids if fm[i] == f] for f in range(NFOLD)])
    d = [c[1] - b[1] for b, c in zip(*out.values())]
    print(f"AP50 candidate - baseline: pooled {d[0]:+.1f}, folds better {sum(v > 0 for v in d[1:])}/{NFOLD}")
    if save_path:
        model = fit(F[~skip], y[~skip].astype(float))  # full calibration
        src = {n: os.path.join(cf.ROOT, "sam", "cal.jsonl") if n == "cal.jsonl" else os.path.join(cd.FEATS, n) for n in ("cal_sam.f32", "cal_sam.tsv", "cal.jsonl")}
        save(save_path, model, dict(memory=dict(name=MEMORY, sha256=sha256(mem)), thresholds=dict(t_unk=thr[0], t_bg=thr[1]),
                                    inputs={n: sha256(q) for n, q in src.items()}, split="cal", images=len(ids), masks=len(rows),
                                    targets=int(y.sum()), ignored=int(skip.sum())))
        print(f"saved ranker to {save_path}")


def evaluate(path):
    """Fixed heldout test report with a saved ranker and its saved thresholds: cache only, nothing fitted or tuned here."""
    model = load(path)
    cd, cf = _cd()
    mem = os.path.join(cd.FEATS, model["memory"]["name"])
    if sha256(mem) != model["memory"]["sha256"]:
        raise ValueError(f"{mem}: SHA256 differs from the memory this ranker was trained with")
    cats = json.load(open(os.path.join(cd.FEATS, "meta.json")))["cats"]
    gt = _gt(cf)
    S = prepare("test", cd.load_memory(mem), (model["thresholds"]["t_unk"], model["thresholds"]["t_bg"]), gt)
    print(f"VOC test: {len(S['ids'])} images, {len(S['rows'])} SAM masks | ranker {path} (trained on {model['images']} calibration images) | "
          f"unknown thresholds {model['thresholds']['t_unk']:.0f} / {model['thresholds']['t_bg']:.0f}")
    out = report(S, gt, cats, (("baseline T=100 a=1", S["base"]), ("candidate ranker", _candidate(model, S["F"], S["saved"]))))
    print(f"AP50 candidate - baseline: {out['candidate ranker'][0][1] - out['baseline T=100 a=1'][0][1]:+.1f}")


def infer(path, image_path):
    """Run the measured known-class VOC arm on a new image and return ranked boxes."""
    from PIL import Image, ImageOps
    import sam_props
    cd, _ = _cd()
    model = load(path)
    mem_path = os.path.join(cd.FEATS, model["memory"]["name"])
    if sha256(mem_path) != model["memory"]["sha256"]:
        raise ValueError("ranker and keyframe memory do not match")
    with Image.open(image_path) as f:
        image = ImageOps.exif_transpose(f).convert("RGB")
    rec = sam_props.propose(image, sam_props.load_generator(cd.DEV))
    boxes = np.asarray(rec["boxes"], dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return []
    features = cd.embed_crops(cd.load_dino(), image, boxes)
    lab, bits, saved = cd.score_proposals(cd.load_memory(mem_path), cd.normalize(features))
    thresholds = model["thresholds"]
    lab = np.where((bits > thresholds["t_unk"]) & (bits + saved > thresholds["t_bg"]), -1, lab)
    area, iou = np.asarray(rec["area"]), np.asarray(rec["score"])
    idx = np.arange(len(boxes))
    containment = cd.containment(rec, idx, image.height, image.width)
    score = score_image(model, boxes, area, iou, image.width * image.height, containment, saved, bits)
    part = cd.sam_parts(lab, saved, score, area, containment, THETA, RHO)
    rows = np.column_stack((np.zeros(len(boxes)), boxes))
    meta = json.load(open(os.path.join(cd.FEATS, "meta.json")))
    return [dict(label=meta["names"][str(meta["cats"][label])], bbox=box.tolist(), score=s)
            for _, label, box, s in detect(rows, {0: idx}, [0], lab, score, part)]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="VOC objectness ranker: calibration report, --save, or --evaluate on the heldout test.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--save", metavar="PATH", help="after the calibration report, write the full-calibration ranker here (must not exist)")
    g.add_argument("--evaluate", metavar="PATH", help="test report with this saved ranker (no fitting, no tuning)")
    g.add_argument("--infer", nargs=2, metavar=("RANKER", "IMAGE"), help="print known-class VOC detections as JSON")
    a = ap.parse_args(argv)
    if a.infer:
        print(json.dumps(infer(*a.infer), indent=1))
        return
    assert os.environ.get("KF_DATA"), "set KF_DATA=datasets/voc\n" + __doc__
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only; before coco_detect / torch are used
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    evaluate(a.evaluate) if a.evaluate else calibrate(a.save)


if __name__ == "__main__":
    main()
