"""Detection with the keyframe memory (exported by `cargo run --release -- manifold coco`).

  .venv/bin/python scripts/coco_detect.py eval [refine] [props=test_prop1000]   COCO mAP on the test images
  .venv/bin/python scripts/coco_detect.py infer IMG [OUT]   boxes on one image, drawn to OUT (default IMG.det.jpg)
  .venv/bin/python scripts/coco_detect.py sam cal|test [T=30 a=1 theta=0.8 rho=0] [mem=memory_t1.bin known=20]
      SAM proposals + memory (scripts/sam_props.py first); `sam cal` grids the score settings on calibration images
  .venv/bin/python scripts/open_world.py calibrate [out=ow_calibration.json]   write the calibration artifact (cal images only)
  .venv/bin/python scripts/coco_detect.py open IMG [OUT] [cal=ow_calibration.json mem= known= device=cpu json=]
      best evaluated open-world pipeline (SAM + memory + unknown rule) on any image; same postprocess as open_world.py
  .venv/bin/python scripts/coco_detect.py show test|cal OUT_DIR ID [ID ...]   SAM + memory detections drawn, from saved masks

A proposal's label is its cheapest object keyframe; its score is the bits it saves over the cheapest background
keyframe (log-likelihood ratio object vs background). Too costly under every object keyframe -> "unknown".
"""
import json, os, sys
import hashlib
import numpy as np, torch
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, os.path.dirname(__file__))
import coco_feats as cf
from memory_format import read_patches

FEATS = cf.OUT
BG = 80
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_memory(path=os.path.join(FEATS, "memory.bin"), device=None, expected_hash=None):
    dev = device or DEV
    with open(path, "rb") as f:
        data = f.read()
    if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"{path}: memory differs from the calibrated dictionary")
    D, kfs = read_patches(data)
    K = len(kfs)
    R = max(k[5].shape[0] for k in kfs)
    U = np.zeros((K, R, D), np.float32); L = np.ones((K, R), np.float32)
    for i, k in enumerate(kfs):
        U[i, : len(k[5])] = k[6]; L[i, : len(k[5])] = k[5]
    t = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
    m = dict(label=np.array([k[0] for k in kfs]), s2=t([k[1] for k in kfs]), logdet=t([k[2] for k in kfs]), prior=t([k[3] for k in kfs]),
             mu=t(np.stack([k[4] for k in kfs])), U=t(U), lam=t(L))
    m["mu2"] = (m["mu"] ** 2).sum(1)
    m["umu"] = torch.einsum("krd,kd->kr", m["U"], m["mu"])
    m["obj"] = torch.tensor(m["label"] != BG, device=dev)
    return m


def restrict_memory(m, known):
    """The memory without the keyframes of object classes not in `known` (background kept)."""
    keep = np.isin(m["label"], list(known) + [BG])
    k = torch.as_tensor(keep, device=m["mu"].device)
    return {key: (v[keep] if isinstance(v, np.ndarray) else v[k]) for key, v in m.items()}


def normalize(x, device=None):
    """Feature preprocessing shared by training, eval and demo: rescale each row to RMS 1. Stays on a tensor's own device."""
    x = torch.as_tensor(x, device=device or (x.device if torch.is_tensor(x) else DEV), dtype=torch.float32)
    return x / (x.norm(dim=1, keepdim=True).clamp_min(1e-6) / x.shape[1] ** 0.5)  # same as coco_read in Rust


@torch.no_grad()
def bits(m, X, chunk=2048):
    """Code length of every row of X under every keyframe, in bits (N x K). Same formula as Kf::bits."""
    out = []
    for i in range(0, len(X), chunk):
        x = X[i : i + chunk]
        res = (x ** 2).sum(1, keepdim=True) - 2 * x @ m["mu"].T + m["mu2"]
        c = torch.einsum("nd,krd->nkr", x, m["U"]) - m["umu"]
        res = (res - (c ** 2).sum(2)).clamp_min(0)
        nll = 0.5 * ((c ** 2 / m["lam"]).sum(2) + res / m["s2"] + m["logdet"]) / np.log(2)
        out.append(nll + m["prior"])
    return torch.cat(out)


INF = float("inf")  # python scalar: works with tensors on any device
NC = BG  # object classes 0..79


def decide(m, B):
    """(label, score, obj_bits) per row: cheapest object keyframe, and bits saved vs the cheapest background one."""
    bo, jo = torch.where(m["obj"], B, INF).min(1)
    bb = torch.where(~m["obj"], B, INF).min(1).values
    return m["label"][jo.cpu().numpy()], (bb - bo).cpu().numpy(), bo.cpu().numpy()


def class_bits(m, X, chunk=2048):
    """(N x 80 bits under each object class's cheapest keyframe, N bits under the cheapest background keyframe),
    reduced chunk by chunk so N x K never sits in memory at once."""
    if not len(X):
        return np.empty((0, NC), np.float32), np.empty(0, np.float32)
    dev = m["mu"].device
    lab = torch.as_tensor(np.asarray(m["label"]), device=dev)
    L, Bg = [], []
    for i in range(0, len(X), chunk):
        B = bits(m, X[i : i + chunk])
        per = torch.full((len(B), NC), float("inf"), device=dev)
        per.scatter_reduce_(1, lab[m["obj"]].expand(len(B), -1), B[:, m["obj"]], "amin")
        L.append(per.cpu()); Bg.append(B[:, ~m["obj"]].min(1).values.cpu())
    return torch.cat(L).numpy(), torch.cat(Bg).numpy()


def label_bits(m, B, labels):
    """Bits of each row under the cheapest keyframe of its given label."""
    lab = torch.as_tensor(np.asarray(m["label"]), device=B.device)
    return torch.where(lab[None, :] == torch.as_tensor(np.asarray(labels), device=B.device)[:, None], B, INF).min(1).values


def bg_bits(m, B):
    return torch.where(~m["obj"], B, INF).min(1).values


@torch.no_grad()
def embed_crops(model, img, boxes, batch=128):
    """Raw DINOv2 CLS features of each box's crop (N x D, float32), on the model's own device and dtype (cuda/fp16 by default)."""
    p = next(model.parameters(), None)
    dev, dt = (p.device, p.dtype) if p is not None else (DEV, torch.float16)
    if not len(boxes):
        return torch.zeros(0, 768, device=dev)
    return torch.cat([model(pixel_values=torch.from_numpy(np.stack([cf.crop(img, b) for b in boxes[i : i + batch]])).to(dev, dt)).pooler_output.float()
                      for i in range(0, len(boxes), batch)])


def load_dino(device=None):
    """DINOv2 for crops: fp16 on cuda, fp32 on cpu (slow import and download live here, never at module import)."""
    from transformers import AutoModel
    dev = device or DEV
    return AutoModel.from_pretrained(cf.MODEL, dtype=torch.float16 if str(dev).startswith("cuda") else torch.float32).to(dev).eval()


def refine(m, model, img, boxes, labels, steps=(0.10, 0.05)):
    """Greedy box refinement by bits: move each edge in or out by `step` of the box size, keep the move that most
    increases the bits the box saves for its label over background; one pass per step size."""
    boxes = np.array(boxes, dtype=float).reshape(-1, 4)
    labels = np.asarray(labels)
    W, H = img.size
    gain = lambda bx, lb: (lambda B: (bg_bits(m, B) - label_bits(m, B, lb)).cpu().numpy())(bits(m, normalize(embed_crops(model, img, [tuple(b) for b in bx]))))
    cur = gain(boxes, labels)
    for st in steps:
        cand, owner = [], []
        for i, (x, y, w, h) in enumerate(boxes):
            x0, y0, x1, y1 = x, y, x + w, y + h
            for e in range(4):
                for sg in (-1, 1):
                    b = [x0, y0, x1, y1]
                    b[e] += sg * st * (w if e % 2 == 0 else h)
                    b = [min(max(b[0], 0), W), min(max(b[1], 0), H), min(max(b[2], 0), W), min(max(b[3], 0), H)]
                    if b[2] - b[0] > 8 and b[3] - b[1] > 8:
                        cand.append((b[0], b[1], b[2] - b[0], b[3] - b[1])); owner.append(i)
        if not cand:
            break
        g = gain(np.array(cand), labels[owner])
        owner = np.array(owner)
        for i in range(len(boxes)):
            j = np.flatnonzero(owner == i)
            if len(j) and g[j].max() > cur[i]:
                k = j[g[j].argmax()]
                boxes[i], cur[i] = cand[k], g[k]
    return boxes, cur


def nms(boxes, scores, labels, iou_t=0.5, top=100):
    import torchvision
    keep = []
    for c in np.unique(labels):
        i = np.flatnonzero(labels == c)
        b = torch.tensor(boxes[i], dtype=torch.float32); b[:, 2:] += b[:, :2]
        k = torchvision.ops.nms(b, torch.tensor(scores[i], dtype=torch.float32), iou_t).numpy()
        keep.extend(i[k])
    keep = np.array(keep, int)
    return keep[np.argsort(-scores[keep])][:top]


def read(name):
    fpath = os.path.join(FEATS, name + ".f32")
    X = np.memmap(fpath, "<f4", "c") if name.endswith("_sam") and os.path.getsize(fpath) else np.fromfile(fpath, "<f4")
    path = os.path.join(FEATS, name + ".tsv")
    cols = 8 if name.endswith("_sam") else 6
    rows = np.loadtxt(path, delimiter="\t", ndmin=2) if os.path.getsize(path) else np.empty((0, cols))
    if X.size != len(rows) * 768:
        raise ValueError(f"{name}: .f32 and .tsv disagree")
    return X.reshape(len(rows), 768), rows


def is_cal(rows):
    """Calibration split: train images with id % 10 == 1, never learned by the memory (see coco_feats.py)."""
    return rows[:, 0].astype(int) % 10 == 1


def unknown_threshold(m):
    """(t_obj, t_bg): 95th percentiles, on calibration images the memory never saw, of the cheapest object bits of
    proposal-style object crops and of the cheapest background bits of proposal-style background crops. A box is
    unknown only if it exceeds both: unlike every known object and unlike background."""
    X, r = read("train_pos")
    L, _ = class_bits(m, normalize(X[is_cal(r)]))
    Xb, rb = read("train_hneg")
    _, bb = class_bits(m, normalize(Xb[is_cal(rb)]))
    return float(np.percentile(L.min(1), 95)), float(np.percentile(bb, 95))


def assign(m, X, labels, chunk=2048):
    """Cheapest keyframe of each row's label, and the row's coefficients along that keyframe's directions."""
    lab = torch.as_tensor(np.asarray(m["label"]), device=DEV)
    labels = torch.as_tensor(np.asarray(labels), device=DEV)
    J, C = [], []
    for i in range(0, len(X), chunk):
        x, l = X[i : i + chunk], labels[i : i + chunk]
        j = torch.where(lab[None, :] == l[:, None], bits(m, x), INF).argmin(1)
        C.append(torch.einsum("nrd,nd->nr", m["U"][j], x) - m["umu"][j]); J.append(j)
    return torch.cat(J), torch.cat(C)


def box_delta(p, g):
    """R-CNN box parameterization of target g relative to proposal p (both xywh): (dx, dy, log dw, log dh)."""
    p, g = np.asarray(p, float), np.asarray(g, float)
    return np.stack([(g[:, 0] + g[:, 2] / 2 - p[:, 0] - p[:, 2] / 2) / p[:, 2], (g[:, 1] + g[:, 3] / 2 - p[:, 1] - p[:, 3] / 2) / p[:, 3],
                     np.log(g[:, 2] / p[:, 2]), np.log(g[:, 3] / p[:, 3])], 1)


def apply_delta(p, t):
    p, t = np.asarray(p, float), np.clip(np.asarray(t, float), -2, 2)
    cx, cy = p[:, 0] + p[:, 2] / 2 + t[:, 0] * p[:, 2], p[:, 1] + p[:, 3] / 2 + t[:, 1] * p[:, 3]
    w, h = p[:, 2] * np.exp(t[:, 2]), p[:, 3] * np.exp(t[:, 3])
    return np.stack([cx - w / 2, cy - h / 2, w, h], 1)


def pos_targets(rows, gt):
    """Box delta from each proposal-style positive (train_pos row) to the object it was matched to (best IoU, same class)."""
    meta = json.load(open(os.path.join(FEATS, "meta.json")))
    T = []
    for r in rows:
        anns = [a for a in gt.loadAnns(gt.getAnnIds(imgIds=int(r[0]))) if meta["cats"].index(a["category_id"]) == int(r[5])]
        g = max(anns, key=lambda a: cf.iou(r[1:5], a["bbox"]))["bbox"]
        T.append(box_delta([r[1:5]], [g])[0])
    return np.array(T)


def fit_box_regressors(m, gt, lam):
    """Keyframe box regression: each keyframe maps its coefficients c to a box delta, t = a + W c, by ridge least squares
    on the training positives it wins (closed form, no gradients). Fit on non-calibration images only."""
    X, r = read("train_pos")
    keep = ~is_cal(r)
    X, r = normalize(X[keep]), r[keep]
    T = torch.as_tensor(pos_targets(r, gt), device=DEV, dtype=torch.float32)
    J, C = assign(m, X, r[:, 5].astype(int))
    K, R = m["U"].shape[:2]
    A = torch.zeros(K, 4, device=DEV); Wt = torch.zeros(K, R, 4, device=DEV)
    for k in torch.unique(J).tolist():
        i = J == k
        c, t = C[i], T[i]
        A[k] = t.mean(0)
        if len(c) >= 5:
            cc = c - c.mean(0)
            Wt[k] = torch.linalg.solve(cc.T @ cc + lam * len(c) * torch.eye(R, device=DEV), cc.T @ (t - A[k]))
            A[k] = A[k] - c.mean(0) @ Wt[k]
    return A, Wt


def predict_boxes(m, reg, X, labels, boxes):
    A, Wt = reg
    J, C = assign(m, X, labels)
    t = A[J] + torch.einsum("nr,nrf->nf", C, Wt[J])
    return apply_delta(boxes, t.cpu().numpy())


def pick_lambda(m, gt):
    """Ridge strength chosen on calibration images: mean IoU of regressed boxes with their objects."""
    X, r = read("train_pos")
    c = is_cal(r)
    Xc, rc = normalize(X[c]), r[c]
    Tc = pos_targets(rc, gt)
    goal = apply_delta(rc[:, 1:5], Tc)
    miou = lambda b: np.mean([cf.iou(a, g) for a, g in zip(b, goal)])
    best = (miou(rc[:, 1:5]), None)
    print(f"box regression on calibration positives: mean IoU without {best[0]:.3f}", end="")
    for lam in (0.01, 0.1, 1.0, 10.0):
        reg = fit_box_regressors(m, gt, lam)
        v = miou(predict_boxes(m, reg, Xc, rc[:, 5].astype(int), rc[:, 1:5]))
        print(f" | lam {lam}: {v:.3f}", end="")
        if v > best[0]:
            best = (v, lam)
    print(flush=True)
    return best[1]


def candidates(L, bb, k):
    """Top-k labels per row (Fast R-CNN style: every class can be a detection), score = bits(bg) - bits(label)."""
    top = np.argsort(L, 1)[:, :k]
    row = np.repeat(np.arange(len(L)), k)
    lab = top.ravel()
    return row, lab, bb[row] - L[row, lab]


def evaluate(do_refine=False, props="test_prop", refine_top=20, k=3):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    meta = json.load(open(os.path.join(FEATS, "meta.json")))
    m = load_memory()
    X, rows = read(props)
    Xn = normalize(X)
    del X
    L, bb = class_bits(m, Xn)
    bo = L.min(1)
    t_unk, t_bg = unknown_threshold(m)
    unk = (bo > t_unk) & (bb > t_bg)

    # 1-NN head on the same features and train set (calibration images excluded, like the memory):
    # per-class distance to the nearest train object of that class, background distance to the nearest bg crop
    Tg, tg = read("train_gt"); P, p = read("train_pos")
    Tb, tb = read("train_bg"); N, n = read("train_hneg")  # the memory's default training set (no part crops)
    Tg, tg = np.concatenate([Tg, P]), np.concatenate([tg, p]); Tb, tb = np.concatenate([Tb, N]), np.concatenate([tb, n])
    Tg, tg, Tb = normalize(Tg[~is_cal(tg)]), torch.as_tensor(tg[~is_cal(tg), 5].astype(int), device=DEV), normalize(Tb[~is_cal(tb)])
    D, Db = [], []
    for i in range(0, len(Xn), 2048):
        x = Xn[i : i + 2048]
        d = torch.cdist(x, Tg)
        per = torch.full((len(x), NC), float("inf"), device=DEV)
        per.scatter_reduce_(1, tg.expand(len(x), -1), d, "amin")
        D.append(per.cpu()); Db.append(torch.cdist(x, Tb).min(1).values.cpu())
    D, Db = torch.cat(D).numpy(), torch.cat(Db).numpy()

    gt = COCO(os.path.join(cf.ROOT, "annotations", "instances_val2017.json"))
    img_ids = sorted(set(rows[:, 0].astype(int)))
    by_img = {}
    for j, r in enumerate(rows):
        by_img.setdefault(int(r[0]), []).append(j)
    hit = tot = 0
    for i in img_ids:
        bx = rows[by_img[i], 1:5]
        for a in gt.loadAnns(gt.getAnnIds(imgIds=i, iscrowd=False)):
            if a["area"] >= cf.MIN_AREA:
                tot += 1; hit += any(cf.iou(a["bbox"], b) >= 0.5 for b in bx)
    print(f"test images {len(img_ids)} | proposals {len(rows)} | proposal recall@0.5 (objects >= 32^2): {100 * hit / tot:.1f}%")
    print(f"unknown (thresholds from calibration images): object bits > {t_unk:.0f} and background bits > {t_bg:.0f} -> {100 * unk.mean():.1f}% of proposals (left out of mAP)")

    model = None
    if do_refine:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(cf.MODEL, dtype=torch.float16).to(DEV).eval()
    files = {im["id"]: im["file_name"] for im in gt.loadImgs(img_ids)}

    lam = pick_lambda(m, gt)
    reg = fit_box_regressors(m, gt, lam) if lam is not None else None

    def ap(row, lab, score, keep_row, refined=False, regress=False):
        ok = keep_row[row]
        row, lab, score = row[ok], lab[ok], score[ok]
        order = np.argsort(row, kind="stable")
        row, lab, score = row[order], lab[order], score[order]
        img_of = rows[row, 0].astype(int)
        cut = np.flatnonzero(np.diff(img_of)) + 1
        dets, hit, n_true, n_pred = [], 0, 0, 0
        for seg in np.split(np.arange(len(row)), cut):
            if len(seg) == 0:
                continue
            i = img_of[seg[0]]
            kk = seg[nms(rows[row[seg], 1:5], score[seg], lab[seg])]
            bx, sc, lb = rows[row[kk], 1:5].copy(), score[kk].copy(), lab[kk]
            if regress and reg is not None:
                bx = predict_boxes(m, reg, Xn[torch.as_tensor(row[kk], device=DEV)], lb, bx)
                keep = nms(bx, sc, lb)
                bx, sc, lb = bx[keep], sc[keep], lb[keep]
            if refined:
                img = Image.open(os.path.join(cf.ROOT, "val2017", files[i])).convert("RGB")
                t = slice(0, refine_top)
                bx[t], sc[t] = refine(m, model, img, bx[t], lb[t])
                keep = nms(bx, sc, lb)  # refined boxes may now overlap
                bx, sc, lb = bx[keep], sc[keep], lb[keep]
            dets += [{"image_id": i, "category_id": meta["cats"][l], "bbox": [float(v) for v in b], "score": float(c)} for b, c, l in zip(bx, sc, lb)]
            # image level: classes named with score > 0 (label beats background) vs classes present (>= 32^2)
            # classes present only as small (< 32^2) or crowd objects are neither right nor wrong (COCOeval ignores them)
            pred, true = {meta["cats"][l] for l, c in zip(lb, sc) if c > 0} - ignored[i], truth[i]
            hit, n_true, n_pred = hit + len(pred & true), n_true + len(true), n_pred + len(pred)
        E = COCOeval(gt, gt.loadRes(dets), "bbox")
        E.params.imgIds = img_ids
        E.params.areaRng = [[32 ** 2, 1e10]] * 4  # objects >= 32^2 only, matching what the memory was taught
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            E.evaluate(); E.accumulate(); E.summarize()
        return E.stats[0] * 100, E.stats[1] * 100, 100 * hit / max(n_true, 1), 100 * hit / max(n_pred, 1)

    truth = {i: {a["category_id"] for a in gt.loadAnns(gt.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] >= cf.MIN_AREA} for i in img_ids}
    ignored = {i: {a["category_id"] for a in gt.loadAnns(gt.getAnnIds(imgIds=i))} - truth[i] for i in img_ids}
    every = np.ones(len(rows), bool)
    kf1, kfk = candidates(L, bb, 1), candidates(L, bb, k)
    nn1, nnk = candidates(D, Db, 1), candidates(D, Db, k)
    print("\nhead                                   mAP@[.5:.95]  AP50  | image-level classes: recall  precision (score > 0)")
    heads = [("keyframe memory, top-1 label", *kf1, every), (f"keyframe memory, top-{k} labels", *kfk, every),
             (f"keyframe memory, top-{k}, unknowns out", *kfk, ~unk), ("1-NN, top-1 label", *nn1, every), (f"1-NN, top-{k} labels", *nnk, every)]
    for name, r, l, s, keep in heads:
        a, a50, rec, pre = ap(r, l, s, keep)
        print(f"{name:<39}{a:8.1f}  {a50:6.1f}  |  {rec:5.1f}  {pre:5.1f}", flush=True)
    if reg is not None:
        a, a50, _, _ = ap(*kfk, every, regress=True)
        print(f"{f'keyframe memory, top-{k} + box deltas':<39}{a:8.1f}  {a50:6.1f}", flush=True)
    if do_refine:
        a, a50, _, _ = ap(*kfk, every, True)
        print(f"{f'keyframe memory, top-{k} + refine top {refine_top}':<39}{a:8.1f}  {a50:6.1f}", flush=True)


def infer(path, out=None, top=15):
    meta = json.load(open(os.path.join(FEATS, "meta.json")))
    names = {int(k): v for k, v in meta["names"].items()}
    m = load_memory()
    t_unk, t_bg = unknown_threshold(m)
    from transformers import AutoModel
    model = AutoModel.from_pretrained(cf.MODEL, dtype=torch.float16).to(DEV).eval()
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # cv2.imread (proposals) applies EXIF rotation too
    stem = os.path.splitext(os.path.basename(path))[0]
    boxes = cf.proposals(path, seed=int(stem) if stem.isdigit() else 1)  # COCO file names are image ids: same boxes as eval
    with torch.no_grad():
        X = torch.cat([model(pixel_values=torch.from_numpy(np.stack([cf.crop(img, b) for b in boxes[i : i + 128]])).to(DEV, torch.float16)).pooler_output.float() for i in range(0, len(boxes), 128)])
    lab, score, bo = decide(m, bits(m, normalize(X)))
    boxes = np.array(boxes)
    bb = bo + score  # bits under the cheapest background keyframe
    unk = (bo > t_unk) & (bb > t_bg)
    lab = np.where(unk, -1, lab)
    rank = np.where(unk, bb - t_bg, score)  # unknowns ranked by how unlike background they are
    k = [j for j in nms(boxes, rank, lab) if rank[j] > 0]
    known = [j for j in k if lab[j] >= 0][:top]
    # at most 3 unknowns, and only where no known detection already is
    unknown = [j for j in k if lab[j] < 0 and all(cf.iou(boxes[j], boxes[i]) < 0.3 for i in known)][:3]
    k = known + unknown
    draw = ImageDraw.Draw(img)
    for j in k:
        x, y, w, h = boxes[j]
        name = "unknown" if lab[j] < 0 else names[meta["cats"][lab[j]]]
        col = (255, 160, 0) if lab[j] < 0 else (0, 200, 80)
        draw.rectangle([x, y, x + w, y + h], outline=col, width=3)
        draw.text((x + 3, y + 2), f"{name} {rank[j]:.0f}b", fill=col)
        print(f"{name:<14} {'unlike background by' if lab[j] < 0 else 'saves'} {rank[j]:6.0f} bits | box {x:.0f},{y:.0f},{w:.0f},{h:.0f}")
    out = out or os.path.splitext(path)[0] + ".det.jpg"
    img.save(out)
    print(f"{len(boxes)} proposals -> {len(k)} detections, drawn to {out}")


def iou_mat(A, B):
    """IoU of every xywh box in A with every xywh box in B (len(A) x len(B))."""
    iw = np.clip(np.minimum((A[:, 0] + A[:, 2])[:, None], (B[:, 0] + B[:, 2])[None]) - np.maximum(A[:, 0][:, None], B[:, 0][None]), 0, None)
    ih = np.clip(np.minimum((A[:, 1] + A[:, 3])[:, None], (B[:, 1] + B[:, 3])[None]) - np.maximum(A[:, 1][:, None], B[:, 1][None]), 0, None)
    inter = iw * ih
    return inter / (A[:, 2:].prod(1)[:, None] + B[:, 2:].prod(1)[None] - inter + 1e-9)


def sam_score(saved, sam_iou, T, a):
    """Detection score of a SAM mask: sigmoid(bits saved over background / T) x SAM predicted IoU ^ a (T = 0: SAM only)."""
    return (1 / (1 + np.exp(-np.clip(saved / T, -50, 50))) if T else np.ones(len(saved))) * sam_iou ** a


def sam_parts(lab, saved, score, area, C, theta, rho):
    """Masks of one image that are parts: >= theta of the mask inside a bigger, credible (bits saved > 0, score >= rho x
    its own) mask of the same label, or an unknown mask inside a known one. C[a, b] = share of mask a inside mask b."""
    same = (lab[None, :] == lab[:, None]) | ((lab[:, None] < 0) & (lab[None, :] >= 0))
    return (same & (C >= theta) & (area[None, :] > area[:, None]) & (saved[None, :] > 0) & (score[None, :] >= rho * score[:, None])).any(1)


def sam_load(split):
    """SAM proposals of a split: features, rows (image_id x y w h -1 sam_iou mask_index), per-image records with RLE masks."""
    X, rows = read(f"{split}_sam")
    recs = {}
    for line in open(os.path.join(cf.ROOT, "sam", f"{split}.jsonl")):
        r = json.loads(line); recs[r["id"]] = r
    return X, rows, recs


def containment(rec, idx, h, w):
    """C[a, b] = share of mask idx[a] inside mask idx[b] (COCO mask IoU with b marked crowd = intersection / area of a)."""
    from pycocotools import mask as mask_util
    if not len(idx):  # no masks: pycocotools cannot take an empty list
        return np.zeros((0, 0))
    R = [{"size": [h, w], "counts": rec["rle"][int(j)].encode()} for j in idx]
    return np.asarray(mask_util.iou(R, R, [1] * len(R))).reshape(len(R), len(R))


# ---- open-world SAM pipeline, shared by scripts/open_world.py (eval) and open_world_infer (any image) ----
# Fixed settings picked on calibration (`coco_detect.py sam cal`); the calibration artifact adds what is learned from
# calibration images (t_nov, p, a_max, rank, K) and may override any of these.
PIPE = dict(T=30.0, a=1.0, theta=0.8, rho=1.0, nms_iou=0.5, top=100, unk_iou=0.5, K=10, a_max=1.0, rank="sam")


def score_proposals(m, Xn):
    """(label, cheapest known-object bits, bits saved over background) of each proposal; Xn = normalize(raw features)."""
    L, bb = class_bits(m, Xn)
    lab = L.argmin(1)
    bo = L[np.arange(len(L)), lab]
    return lab, bo, bb - bo


def open_world_image(boxes, sam_iou, area, frac, C, lab, bo, saved, cal):
    """Postprocess one image's SAM proposals (the single implementation behind eval and demo).
    boxes xywh, C = containment matrix, lab/bo/saved from score_proposals. Returns (lab with unknowns = -1, score,
    known indices, unknown indices): known = not a part, per-class NMS, best `top`; unknown = novel (bo > t_nov), not a
    part of a bigger mask, <= a_max of the image, class-agnostic NMS ranked by `rank`, best K."""
    c = {**PIPE, **cal}
    none = np.zeros(0, int)
    if len(boxes) == 0:  # SAM found no mask
        return np.zeros(0, int), np.zeros(0), none, none
    import torchvision
    unk = (bo > c["t_nov"]) & ~((C >= c["theta"]) & (area[None, :] > area[:, None])).any(1) & (frac <= c["a_max"])
    score = sam_score(saved, sam_iou, c["T"], c["a"])
    lab = np.where(unk, -1, lab)
    key = {"sam": sam_iou, "novelty": bo - c["t_nov"], "area": area}[c["rank"]]
    part = sam_parts(lab, saved, score, area, C, c["theta"], c["rho"])
    xyxy = lambda i: torch.tensor(np.concatenate([boxes[i, :2], boxes[i, :2] + boxes[i, 2:]], 1), dtype=torch.float32)
    k = np.flatnonzero(~part & (lab >= 0))
    if len(k):
        k = k[torchvision.ops.batched_nms(xyxy(k), torch.tensor(score[k], dtype=torch.float32), torch.tensor(lab[k]), c["nms_iou"]).numpy()[: c["top"]]]
    u = np.flatnonzero(~part & (lab < 0))
    if len(u):
        u = u[torchvision.ops.nms(xyxy(u), torch.tensor(key[u], dtype=torch.float32), c["unk_iou"]).numpy()[: c["K"]]]
    return lab, score, k, u


def detect_image(rec, h, w, X, m, cal):
    """Demo/eval-equivalent detection from one image's SAM record (sam_props.propose) and its RAW crop features X
    (N x D, as embed_crops / the .f32 files give them). Returns a dict of per-proposal arrays plus known/unknown indices."""
    n = len(rec["boxes"])
    boxes = np.array(rec["boxes"], float).reshape(n, 4)
    area = np.array(rec["area"], float)
    if n == 0:
        lab = bo = saved = np.zeros(0)
    else:
        lab, bo, saved = score_proposals(m, normalize(X, m["mu"].device))
    C = containment(rec, np.arange(n), h, w)
    lab, score, k, u = open_world_image(boxes, np.array(rec["score"], float), area, area / (h * w), C, lab, bo, saved, cal)
    unknown_score = {"sam": np.asarray(rec["score"]), "novelty": bo - cal["t_nov"], "area": area}[cal["rank"]]
    return dict(boxes=boxes, lab=lab, score=score, saved=saved, unknown_score=unknown_score, known=k, unknown=u)


CAL_VERSION = 1


def make_calibration(memory, known, t_nov, p, a_max, rank, K, **over):
    """Explicit calibration artifact (JSON-able): which memory and known classes it was made for, the feature
    preprocessing it assumes, and every threshold of the pipeline. Made from cached calibration images only."""
    return {**PIPE, "version": CAL_VERSION, "split": "cal", "normalize": "rms", "memory": memory, "known": known,
            "t_nov": float(t_nov), "p": p, "a_max": a_max, "rank": rank, "K": K, **over}


def load_calibration(path):
    with open(path) as f:
        cal = json.load(f)
    if cal.get("version") != CAL_VERSION or cal.get("normalize") != "rms":
        raise ValueError(f"{path}: incompatible calibration artifact")
    return cal


def open_world_infer(path, out=None, cal="ow_calibration.json", mem=None, known=None, device=None, js=None, top=15, gen=None, model=None):
    """Any image -> SAM masks -> DINOv2 crop features -> memory -> known + unknown detections, drawn to `out`
    (default IMG.ow.jpg), optionally written as JSON to `js`. Known detections are drawn only where bits saved > 0.
    cal / mem are file names inside the features dir unless they are paths; mem / known default to the artifact's."""
    import sam_props
    dev = device or DEV
    cal = load_calibration(cal if os.path.exists(cal) else os.path.join(FEATS, cal))
    mem = mem or cal["memory"]
    known = known if known is not None else cal["known"]
    if known != cal["known"] or mem != cal["memory"]:
        raise ValueError("calibrate the selected memory and known classes before inference")
    meta = json.load(open(os.path.join(FEATS, "meta.json"))); names = {int(k): v for k, v in meta["names"].items()}
    m = load_memory(mem if os.path.exists(mem) else os.path.join(FEATS, mem), dev, cal.get("memory_sha256"))
    m = restrict_memory(m, range(known))
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    rec = sam_props.propose(img, gen or sam_props.load_generator(dev))
    X = embed_crops(model or load_dino(dev), img, rec["boxes"])
    r = detect_image(rec, img.height, img.width, X, m, cal)
    dets = [dict(kind="known", label=names[meta["cats"][int(r["lab"][j])]], box=[float(v) for v in r["boxes"][j]], score=float(r["score"][j]), bits_saved=float(r["saved"][j]))
            for j in r["known"]]
    unknown = [dict(kind="unknown", label="unknown", box=[float(v) for v in r["boxes"][j]], score=float(r["unknown_score"][j]), bits_saved=float(r["saved"][j])) for j in r["unknown"]]
    visible = [d for d in dets if d["bits_saved"] > 0][:top] + unknown
    dets += unknown
    draw = ImageDraw.Draw(img)
    for d in visible:
        x, y, bw, bh = d["box"]
        col = (255, 160, 0) if d["kind"] == "unknown" else (0, 200, 80)
        draw.rectangle([x, y, x + bw, y + bh], outline=col, width=3)
        draw.text((x + 3, y + 2), d["label"], fill=col)
        print(f"{d['label']:<14} score {d['score']:.2f} saves {d['bits_saved']:6.0f} bits | box {x:.0f},{y:.0f},{bw:.0f},{bh:.0f}")
    out = out or os.path.splitext(path)[0] + ".ow.jpg"
    img.save(out)
    if js:
        json.dump(dets, open(js, "w"), indent=1)
    print(f"{len(rec['boxes'])} SAM masks -> {len(dets)} detections, {len(visible)} drawn to {out}")
    return dets


def sam_eval(split, mem="memory.bin", known=NC, configs=((30.0, 1.0, 0.8, 0.0),)):
    """The project plan's pipeline: SAM proposals (scripts/sam_props.py) say where, the keyframe memory says what.
    Score = sigmoid(bits saved over background / T) x SAM predicted IoU ^ a (T = 0: SAM only). A mask with >= theta
    of its area inside a bigger, credible (bits saved > 0, score >= rho x its own) mask of the same label is a part of
    that object and is dropped (the plan's same-label merge); so is an unknown mask inside a known one. Then per-class
    NMS 0.5, top 100 per image. known < 80: the memory knows classes 0..known-1 only (memory_t1.bin): AP over known
    classes, unknown recall (U-recall: unknown-class objects hit at IoU >= 0.5 by an 'unknown' mask) and A-OSE
    (unknown-class objects hit by a known-class detection with bits saved > 0). Objects >= 32^2 throughout."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io, torchvision
    meta = json.load(open(os.path.join(FEATS, "meta.json"))); cats = meta["cats"]
    gt = COCO(os.path.join(cf.ROOT, "annotations", "instances_val2017.json"))
    m = load_memory(os.path.join(FEATS, mem))
    X, rows, recs = sam_load(split)
    img_ids = sorted(recs)
    L, bb = class_bits(m, normalize(X)); del X
    lab = L.argmin(1); bo = L[np.arange(len(L)), lab]; saved = bb - bo
    t_unk, t_bg = unknown_threshold(m)
    lab = np.where((bo > t_unk) & (bb > t_bg), -1, lab)
    sam_iou, area = rows[:, 6], np.array([recs[int(r[0])]["area"][int(r[7])] for r in rows], float)
    by = {}
    for j, r in enumerate(rows):
        by.setdefault(int(r[0]), []).append(j)
    by = {i: np.array(s) for i, s in by.items()}
    C, best_iou, best_lab = {}, np.zeros(len(rows)), np.full(len(rows), -1)
    cidx = {c: i for i, c in enumerate(cats)}
    for i, s in by.items():
        C[i] = containment(recs[i], rows[s, 7], gt.imgs[i]["height"], gt.imgs[i]["width"])
        anns = gt.loadAnns(gt.getAnnIds(imgIds=i, iscrowd=False))
        if anns:
            M = iou_mat(rows[s, 1:5], np.array([a["bbox"] for a in anns], float))
            best_iou[s], best_lab[s] = M.max(1), np.array([cidx[anns[k]["category_id"]] for k in M.argmax(1)])
    known_cats = set(cats[:known])
    truth = {i: {a["category_id"] for a in gt.loadAnns(gt.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] >= cf.MIN_AREA} & known_cats for i in img_ids}
    ignored = {i: ({a["category_id"] for a in gt.loadAnns(gt.getAnnIds(imgIds=i))} & known_cats) - truth[i] for i in img_ids}
    unk_gt = {i: np.array([a["bbox"] for a in gt.loadAnns(gt.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] >= cf.MIN_AREA and a["category_id"] not in known_cats], float).reshape(-1, 4) for i in img_ids}
    n_unk = sum(len(v) for v in unk_gt.values())
    print(f"{split}: {len(img_ids)} images | {len(rows)} SAM proposals ({len(rows) / len(img_ids):.0f}/image) | memory {mem}, {known} known classes"
          f" | unknown: object bits > {t_unk:.0f} and background bits > {t_bg:.0f} -> {100 * (lab < 0).mean():.1f}% of proposals"
          + (f" | {n_unk} unknown-class objects" if known < NC else ""))

    def run(lab, score, theta, rho):
        keep = np.ones(len(rows), bool)
        if theta:
            for i, s in by.items():
                keep[s] = ~sam_parts(lab[s], saved[s], score[s], area[s], C[i], theta, rho)
        dets, hit, n_true, n_pred, u_hit, aose, n_unk_det = [], 0, 0, 0, 0, 0, 0
        for i in img_ids:
            s = by.get(i, np.zeros(0, int))
            s = s[keep[s]]
            k = s[lab[s] >= 0]
            if len(k):
                b = torch.tensor(rows[k, 1:5], dtype=torch.float32); b[:, 2:] += b[:, :2]
                k = k[torchvision.ops.batched_nms(b, torch.tensor(score[k], dtype=torch.float32), torch.tensor(lab[k]), 0.5).numpy()[:100]]
            dets += [{"image_id": i, "category_id": cats[int(lab[j])], "bbox": [float(v) for v in rows[j, 1:5]], "score": float(score[j])} for j in k]
            pred = {cats[int(lab[j])] for j in k if saved[j] > 0} - ignored[i]
            hit, n_true, n_pred = hit + len(pred & truth[i]), n_true + len(truth[i]), n_pred + len(pred)
            u = s[lab[s] < 0]
            n_unk_det += len(u)
            if known < NC and len(unk_gt[i]):
                if len(u):
                    u_hit += (iou_mat(unk_gt[i], rows[u, 1:5]).max(1) >= 0.5).sum()
                kk = k[saved[k] > 0]
                if len(kk):
                    aose += (iou_mat(unk_gt[i], rows[kk, 1:5]).max(1) >= 0.5).sum()
        E = COCOeval(gt, gt.loadRes(dets), "bbox")
        E.params.imgIds, E.params.catIds = img_ids, cats[:known]
        E.params.areaRng = [[32 ** 2, 1e10]] * 4
        with contextlib.redirect_stdout(io.StringIO()):
            E.evaluate(); E.accumulate(); E.summarize()
        return E.stats[0] * 100, E.stats[1] * 100, 100 * hit / max(n_true, 1), 100 * hit / max(n_pred, 1), 100 * u_hit / max(n_unk, 1), aose, n_unk_det / len(img_ids), len(dets) / len(img_ids)

    print("score                                        mAP   AP50 | image classes rec  prec" + (" | U-recall  A-OSE  unknowns/img" if known < NC else "") + " | dets/img")
    show = lambda name, r: print(f"{name:<44}{r[0]:5.1f}  {r[1]:5.1f} |        {r[2]:5.1f} {r[3]:5.1f}" + (f" | {r[4]:7.1f}  {r[5]:5d}  {r[6]:7.1f}" if known < NC else "") + f" | {r[7]:5.1f}", flush=True)
    ok = best_iou >= 0.5
    show("oracle label + IoU (ceiling of SAM boxes)", run(np.where(ok, best_lab, -1), best_iou, None, 0))
    show("memory label, oracle objectness (IoU)", run(lab, best_iou, None, 0))
    for T, a, theta, rho in configs:
        score = sam_score(saved, sam_iou, T, a)
        show(f"T={T:g} a={a:g} theta={theta or 0:g} rho={rho:g}", run(lab, score, theta, rho))


def sam_show(split, ids, out_dir, mem="memory.bin", T=30.0, a=1.0, theta=0.8, rho=1.0, top=15):
    """Draw SAM + memory detections for images of a split from the saved masks and features (no SAM rerun): known
    detections (bits saved > 0, parts dropped, per-class NMS, best `top`) filled with their mask, plus up to 3 unknowns
    that overlap no known detection (orange). Prints what was found next to the ground-truth classes."""
    from pycocotools import mask as mask_util
    from pycocotools.coco import COCO
    import torchvision
    meta = json.load(open(os.path.join(FEATS, "meta.json"))); cats = meta["cats"]
    names = {int(k): v for k, v in meta["names"].items()}
    gt = COCO(os.path.join(cf.ROOT, "annotations", "instances_val2017.json"))
    m = load_memory(os.path.join(FEATS, mem))
    X, rows, recs = sam_load(split)
    sel = np.flatnonzero(np.isin(rows[:, 0].astype(int), ids))
    X, rows = X[sel], rows[sel]
    L, bb = class_bits(m, normalize(X))
    lab = L.argmin(1); bo = L[np.arange(len(L)), lab]; saved = bb - bo
    t_unk, t_bg = unknown_threshold(m)
    unk = (bo > t_unk) & (bb > t_bg)
    lab = np.where(unk, -1, lab)
    score = sam_score(saved, rows[:, 6], T, a)
    os.makedirs(out_dir, exist_ok=True)
    for i in ids:
        s = np.flatnonzero(rows[:, 0] == i)
        im = gt.imgs[i]; h, w = im["height"], im["width"]
        area = np.array([recs[i]["area"][int(j)] for j in rows[s, 7]], float)
        part = sam_parts(lab[s], saved[s], score[s], area, containment(recs[i], rows[s, 7], h, w), theta, rho)
        k = s[~part & (lab[s] >= 0) & (saved[s] > 0)]
        if len(k):
            b = torch.tensor(rows[k, 1:5], dtype=torch.float32); b[:, 2:] += b[:, :2]
            k = k[torchvision.ops.batched_nms(b, torch.tensor(score[k], dtype=torch.float32), torch.tensor(lab[k]), 0.5).numpy()[:top]]
        u = s[~part & (lab[s] < 0)]
        u = u[np.argsort(-(bb[u] - t_bg))]
        u = [j for j in u if all(cf.iou(rows[j, 1:5], rows[q, 1:5]) < 0.3 for q in k)][:3]
        img = Image.open(os.path.join(cf.ROOT, "val2017", im["file_name"])).convert("RGB")
        over = np.asarray(img, np.float32).copy()
        for j in list(k) + u:
            mk = mask_util.decode({"size": [h, w], "counts": recs[i]["rle"][int(rows[j, 7])].encode()}).astype(bool)
            col = np.array((255, 160, 0) if lab[j] < 0 else [(37 * (lab[j] + 1)) % 200 + 40, (91 * (lab[j] + 3)) % 200 + 40, (53 * (lab[j] + 7)) % 200 + 40], np.float32)
            over[mk] = 0.55 * over[mk] + 0.45 * col
        img = Image.fromarray(over.astype(np.uint8))
        draw = ImageDraw.Draw(img)
        for j in list(k) + u:
            x, y, bw, bh = rows[j, 1:5]
            name = "unknown" if lab[j] < 0 else names[cats[int(lab[j])]]
            col = (255, 160, 0) if lab[j] < 0 else (255, 255, 255)
            draw.rectangle([x, y, x + bw, y + bh], outline=col, width=2)
            draw.rectangle([x, y, x + 7 * len(name) + 6, y + 12], fill=(0, 0, 0))
            draw.text((x + 3, y), name, fill=col)
        out = os.path.join(out_dir, f"{i:012d}.sam.jpg")
        img.save(out, quality=92)
        found = sorted({names[cats[int(lab[j])]] for j in k})
        truth = sorted({names[a["category_id"]] for a in gt.loadAnns(gt.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] >= cf.MIN_AREA})
        print(f"{i}: {len(s)} SAM masks -> {len(k)} known + {len(u)} unknown | found {found} | truth {truth} -> {out}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["eval"]:
        kw = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
        evaluate("refine" in sys.argv[2:], kw.get("props", "test_prop"))
    elif sys.argv[1:2] == ["sam"]:
        # sam cal: grid on calibration images; sam test T=.. a=.. theta=.. rho=..: one setting on test; mem=memory_t1.bin known=20: open world
        kw = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
        if sys.argv[2] == "cal" and not {"T", "a", "theta", "rho"} & set(kw):
            grid = [(T, a, th, rho) for T in (0.0, 10.0, 30.0, 100.0) for a in (0.0, 1.0) for th in (0.0, 0.8) for rho in ((0.0, 1.0) if th else (0.0,)) if T or a]
        else:
            grid = [(float(kw.get("T", 30)), float(kw.get("a", 1)), float(kw.get("theta", 0.8)), float(kw.get("rho", 0)))]
        sam_eval(sys.argv[2], kw.get("mem", "memory.bin"), int(kw.get("known", NC)), grid)
    elif sys.argv[1:2] == ["show"]:
        # show test|cal OUT_DIR ID [ID ...]: SAM + memory detections drawn from saved masks and features
        sam_show(sys.argv[2], [int(v) for v in sys.argv[4:]], sys.argv[3])
    elif sys.argv[1:2] == ["open"]:
        # open IMG [OUT] [cal=ow_calibration.json mem=.. known=N device=cpu json=out.json]: best evaluated open-world pipeline
        kw = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
        pos = [a for a in sys.argv[2:] if "=" not in a]
        open_world_infer(pos[0], pos[1] if len(pos) > 1 else None, kw.get("cal", "ow_calibration.json"), kw.get("mem"),
                         int(kw["known"]) if "known" in kw else None, kw.get("device"), kw.get("json"))
    elif sys.argv[1:2] == ["infer"]:
        infer(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        print(__doc__)
