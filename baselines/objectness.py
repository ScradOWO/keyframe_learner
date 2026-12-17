"""Class-agnostic objectness: score how much a SAM proposal looks like a whole object, without knowing any class.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

This is option 2 of the background question in docs/eval_protocol.md (item 6): drop proposals that do not look like
objects before the known/unknown rule runs. It is an experiment for the team, not a decision.

Signals (higher means more object-like after the model learns the sign):
  geometric, from the cache and image size only: SAM predicted IoU, mask fill (mask area / box area), box area relative to
  the image (and its square, since mid sizes are most object-like), elongation |log(w/h)|, containment (largest share of
  the box inside a proposal at least 1.5x bigger), and the share of box sides touching the image border;
  features: the 768-d DINOv2 feature of the crop.

Models are logistic regressions, fit on proposals from task-1 training images. A proposal counts as an object when it
overlaps a labelled task-1 box at IoU >= 0.5. Unlabelled objects in those images count as non-objects, a mild form of the
leak option 1 has, mostly for the feature model. The threshold is set on calibration images so that a chosen share of
seen-class object proposals is kept. Labels of later classes are never read.
"""

import numpy as np

GEOM_NAMES = ["sam_iou", "fill", "log_rel_area", "log_rel_area_sq", "elongation", "contained", "border"]
KINDS = ("sam_iou", "geom", "feat", "geom+feat")


def groups(image_ids):
    """(image id, row indices) for each image, from one sort."""
    ids = np.asarray(image_ids)
    order = np.argsort(ids, kind="stable")
    uniq, start = np.unique(ids[order], return_index=True)
    return list(zip(uniq.tolist(), np.split(order, start[1:])))


def iou_matrix(a, b):
    """IoU between every box in a (n x 4) and b (m x 4)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def geom_features(P, sizes):
    """N x len(GEOM_NAMES) geometric features of proposal rows P; sizes = {image_id: (w, h)}."""
    box = P["box"].astype(np.float64)
    bw = np.maximum(box[:, 2] - box[:, 0], 1)
    bh = np.maximum(box[:, 3] - box[:, 1], 1)
    W = np.array([sizes[i][0] for i in P["image_id"]], np.float64)
    H = np.array([sizes[i][1] for i in P["image_id"]], np.float64)
    rel = np.log(bw * bh / (W * H))
    edge = 2.0
    border = (
        (box[:, 0] <= edge).astype(float)
        + (box[:, 1] <= edge)
        + (box[:, 2] >= W - edge)
        + (box[:, 3] >= H - edge)
    ) / 4
    contained = np.zeros(len(box))
    for _, idx in groups(P["image_id"]):
        b = box[idx]
        a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        x1 = np.maximum(b[:, None, 0], b[None, :, 0])
        y1 = np.maximum(b[:, None, 1], b[None, :, 1])
        x2 = np.minimum(b[:, None, 2], b[None, :, 2])
        y2 = np.minimum(b[:, None, 3], b[None, :, 3])
        inside = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None) / np.maximum(a[:, None], 1e-9)
        inside[~(a[None, :] >= 1.5 * a[:, None])] = 0  # only count boxes at least 1.5x bigger
        contained[idx] = inside.max(1)
    fill = P["area"] / (bw * bh)
    return np.stack([P["sam_iou"], fill, rel, rel**2, np.abs(np.log(bw / bh)), contained, border], 1).astype(
        np.float32
    )


def best_overlaps(P, G, n_seen):
    """Per proposal: best IoU with a non-difficult ground-truth box of a seen class (< n_seen) and of a later class."""
    seen = np.zeros(len(P["image_id"]))
    later = np.zeros(len(P["image_id"]))
    gt = {iid: idx for iid, idx in groups(G["image_id"])}
    for iid, idx in groups(P["image_id"]):
        g = gt.get(iid)
        if g is None:
            continue
        g = g[G["difficult"][g] == 0]
        if not len(g):
            continue
        M = iou_matrix(P["box"][idx], G["box"][g])
        s = G["label"][g] < n_seen
        if s.any():
            seen[idx] = M[:, s].max(1)
        if (~s).any():
            later[idx] = M[:, ~s].max(1)
    return seen, later


class Logistic:
    """L2-regularised logistic regression on standardised inputs, class-balanced, full-batch gradient descent."""

    def __init__(self, l2=1e-3, iters=400, lr=0.5):
        """Set the penalty, iteration count and step size for the binary ranker."""
        self.l2, self.iters, self.lr = l2, iters, lr

    def fit(self, X, y):
        """Standardize training inputs and fit the regularized objectness weights."""
        X = np.asarray(X, np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        y = np.asarray(y, np.float32)
        wt = np.where(y > 0, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9)).astype(
            np.float32
        ) / len(y)
        self.w = np.zeros(Z.shape[1], np.float32)
        self.b = 0.0
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(Z @ self.w + self.b, -30, 30)))
            g = wt * (p - y)
            self.w -= self.lr * (Z.T @ g + self.l2 * self.w)
            self.b -= self.lr * float(g.sum())
        return self

    def score(self, X):
        """Apply the saved training normalization and linear weights."""
        return ((np.asarray(X, np.float32) - self.mu) / self.sd) @ self.w + self.b


class Objectness:
    """One objectness scorer: 'sam_iou' (raw SAM confidence), 'geom', 'feat' or 'geom+feat' (logistic models)."""

    def __init__(self, kind):
        """Select the proposal signal shared across classification methods."""
        assert kind in KINDS, kind
        self.kind = kind
        self.model = None

    def _inputs(self, P, sizes, prep):
        """Assemble geometric descriptors, normalized crop features or both."""
        if self.kind == "geom":
            return geom_features(P, sizes)
        if self.kind == "feat":
            return prep(P["feat"])
        return np.concatenate([geom_features(P, sizes), prep(P["feat"])], 1)

    def fit(self, P, is_object, sizes, prep):
        """Fit on proposal rows P with boolean object labels (ignored for 'sam_iou')."""
        if self.kind != "sam_iou":
            self.model = Logistic().fit(self._inputs(P, sizes, prep), is_object)
        return self

    def score(self, P, sizes, prep):
        """Use SAM quality directly or evaluate the fitted ranker."""
        if self.kind == "sam_iou":
            return P["sam_iou"].astype(np.float64)
        return self.model.score(self._inputs(P, sizes, prep))

    def prob(self, scores):
        """Objectness score mapped into (0, 1] for use in a detection's confidence. SAM IoU is already a probability-like
        value; the logistic models give a class-balanced probability, which is fine for ranking."""
        if self.kind == "sam_iou":
            return np.clip(scores, 0, 1)
        return 1 / (1 + np.exp(-np.clip(scores, -30, 30)))


def keep_threshold(scores, is_seen_object, keep):
    """Score threshold that keeps the share `keep` of seen-class object proposals; keep >= 1 means no cut at all."""
    if keep >= 1:
        return -np.inf
    return float(np.quantile(scores[is_seen_object], 1 - keep))


def auc(scores, y):
    """ROC AUC by the rank-sum formula (ties get average ranks)."""
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    s = np.asarray(scores)[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(scores, y):
    """Area under the precision-recall curve, step-wise (positives ranked by score)."""
    y = np.asarray(y, bool)
    if not y.any():
        return float("nan")
    o = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.cumsum(y[o])
    prec = tp / np.arange(1, len(y) + 1)
    return float(prec[y[o]].sum() / y.sum())
