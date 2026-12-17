"""Turn per-proposal class scores into OWOD detections, the same way for every method.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

Rule shared by all methods (proposals and features are shared too, so the methods differ only in their scores):

1. best = highest class score of a proposal, over the classes learned so far.
2. Threshold: tau is the `1 - accept` quantile of `best` over calibration ground-truth boxes of the seen classes, so
   `accept` (default 0.95) of known objects stay known. No label of a later class is used.
3. best >= tau: report the arg-max class. best < tau: report unknown (class 80).
4. Confidence is a logistic of the distance to tau in units of the calibration spread, so it lies in (0, 1) and keeps
   the ranking. (ORE's evaluator writes confidences with three decimals; values near 0 or 1 can tie.)
5. Greedy non-maximum suppression per image and per reported class, IoU `nms_iou`.

Open questions for the team (see docs/eval_protocol.md): how background proposals are handled, and how tau is chosen.
This module is the baseline default, not a decision.
"""

import numpy as np

UNKNOWN = 80


def choose_threshold(best_val, accept=0.95):
    """(tau, scale) from the max-scores of calibration boxes of seen classes."""
    best_val = np.asarray(best_val, np.float64)
    tau = float(np.quantile(best_val, 1 - accept))
    scale = float(best_val.std()) or 1.0
    return tau, scale


def heldout_folds(n_tasks=4, folds=4, seed=0):
    """Fold of each of the 80 classes for the held-out threshold rule: each task's 20 classes are shuffled with a fixed
    seed and dealt evenly, so every fold hides a quarter of the classes seen so far, after every task."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(20 * n_tasks, int)
    for t in range(n_tasks):
        fold[20 * t + rng.permutation(20)] = np.arange(20) % folds
    return fold


def heldout_share(best, is_hidden):
    """Share of known boxes kept by the threshold that best separates them from hidden-class boxes.

    best: best score of each calibration box under a learner that never saw the hidden classes. is_hidden: which boxes
    belong to hidden classes. The threshold maximizes balanced accuracy (mean of known kept and hidden flagged); ties go
    to the lowest threshold."""
    best = np.asarray(best, np.float64)
    h = np.asarray(is_hidden, bool)
    kb, hb = np.sort(best[~h]), np.sort(best[h])
    cand = np.unique(best)
    kept = 1.0 - np.searchsorted(kb, cand, side="left") / len(kb)  # known iff best >= threshold
    flagged = np.searchsorted(hb, cand, side="left") / len(hb)
    return float(kept[int(np.argmax(kept + flagged))])


def choose_accept_heldout(shares):
    """Rule (b): the acceptance share for `choose_threshold`, averaged over the folds' held-out shares."""
    shares = [s for s in shares if s is not None]
    if not shares:
        raise ValueError("no fold produced a held-out share")
    return float(np.mean(shares))


def logistic(z):
    """Numerically safe logistic."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def nms(boxes, scores, iou):
    """Indices kept by greedy NMS (boxes x1 y1 x2 y2)."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        order = rest[inter / np.maximum(a_i + a_r - inter, 1e-9) <= iou]
    return np.array(keep, int)


def make_detections(image_ids, boxes, S, tau, scale, nms_iou=0.5, obj=None, alpha=0.0):
    """{image_id: (boxes, confidences, labels)} for the evaluator.

    image_ids, boxes: one entry per proposal. S: proposals x 80 score matrix (-inf for unseen classes).
    obj, alpha: optional objectness probability per proposal; the confidence becomes conf^(1-alpha) * obj^alpha, so
    alpha = 0 is the plain rule and larger alpha ranks object-like proposals higher (known and unknown alike)."""
    return make_detections_nv(image_ids, boxes, S.argmax(1), S.max(1) - tau, scale, nms_iou, obj, alpha)


def make_detections_nv(image_ids, boxes, cls, nv, scale, nms_iou=0.5, obj=None, alpha=0.0):
    """The same from per-proposal labels and novelty margins (baselines/rules.py): known where nv >= 0, unknown otherwise,
    and the confidence grows with |nv| / scale on either side."""
    known = nv >= 0
    labels = np.where(known, cls, UNKNOWN)
    conf = logistic(np.abs(nv) / scale)
    if obj is not None and alpha > 0:
        conf = conf ** (1 - alpha) * np.clip(obj, 1e-6, 1) ** alpha
    dets = {}
    ids = np.asarray(image_ids)
    # group proposals by image with one sort (they are contiguous in the cache, but this does not rely on it)
    order = np.argsort(ids, kind="stable")
    uniq, start = np.unique(ids[order], return_index=True)
    for iid, idx in zip(uniq.tolist(), np.split(order, start[1:])):
        kb, kc, kl = [], [], []
        for lab in np.unique(labels[idx]):
            j = idx[labels[idx] == lab]
            keep = j[nms(boxes[j], conf[j], nms_iou)] if nms_iou < 1 else j
            kb.append(boxes[keep])
            kc.append(conf[keep])
            kl.append(np.full(len(keep), lab))
        dets[iid] = (np.concatenate(kb), np.concatenate(kc), np.concatenate(kl))
    return dets
