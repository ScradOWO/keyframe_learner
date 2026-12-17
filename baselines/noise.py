"""Label noise for the learning sets, to measure how each method copes with mislabelled training boxes.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    X, y, info = corrupt_labels(X, y, data.task_classes(t), p=0.10, kind="nearest", seed=0)

Exactly round(p * n) rows are chosen without replacement (seeded) and then, by kind:
  uniform  - relabelled as a different class of the same task, uniformly at random
  nearest  - relabelled as the other class of the same task whose mean (over the rows given, scaled to root-mean-square 1
             like `data.prep`) is closest, which is the confusion a real annotator or detector is most likely to make
  missing  - dropped, as if the object had never been labelled (a known object the benchmark left unannotated)
Labels stay inside the task's own classes, so the memory's task-file check (every label allowed) still passes. The test
images, calibration boxes and proposals are never touched; only what a method learns from changes.
"""

import numpy as np

KINDS = ("uniform", "nearest", "missing")


def _unit_rms(X):
    """Scale feature rows to root-mean-square 1, the scaling `data.prep` applies.

    Args:
        X: array-like (n x d), feature rows.

    Returns:
        float32 array (n x d), each row divided by its RMS (floored at 1e-6).
    """
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.sqrt((X * X).mean(1, keepdims=True)), 1e-6)


def corrupt_labels(X, y, classes, p, kind="uniform", seed=0):
    """Corrupt a share of one task's learning rows: relabel them (uniform or nearest) or drop them (missing).

    Exactly round(p * n) rows are chosen without replacement, seeded. The inputs are not changed.

    Args:
        X: array (n x d), feature rows.
        y: array (n), the rows' labels.
        classes: iterable of ints, the labels belonging to the task; every label in y must be one of them.
        p: float in [0, 1), share of rows to corrupt.
        kind: "uniform" (another class of the task at random), "nearest" (the other class with the closest mean) or "missing" (row dropped).
        seed: int, seed of the draw.

    Returns:
        (X, y, info). X and y are the corrupted copies (fewer rows under "missing"). info is a dict: kind, p, rows (n before),
        corrupted (count), kept (rows returned), index (sorted row numbers chosen) and confusion ({"a->b": count}, relabelling kinds).
    """
    if kind not in KINDS:
        raise ValueError(f"noise kind must be one of {KINDS}, not {kind!r}")
    if not 0 <= p < 1:
        raise ValueError(f"noise share must be in [0, 1), not {p}")
    X, y = np.asarray(X), np.asarray(y)
    n = len(y)
    classes = np.asarray(sorted(set(int(c) for c in classes)))
    if n and not np.isin(y, classes).all():
        raise ValueError("a label lies outside the task's classes")
    n_bad = int(round(p * n))
    info = {
        "kind": kind,
        "p": float(p),
        "rows": n,
        "corrupted": n_bad,
        "kept": n,
        "index": np.zeros(0, int),
        "confusion": {},
    }
    if n_bad == 0:
        return X.copy(), y.copy(), info
    # Select once so all corruption modes affect the same rows for a given seed.
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, n_bad, replace=False))
    info["index"] = idx
    if kind == "missing":
        keep = np.ones(n, bool)
        keep[idx] = False
        info["kept"] = int(keep.sum())
        return X[keep], y[keep], info

    y2 = y.copy()
    if kind == "uniform":
        if len(classes) < 2:
            raise ValueError("a relabelling needs at least two classes")
        pos = np.searchsorted(classes, y[idx])
        step = rng.integers(1, len(classes), size=n_bad)  # 1..len-1, so the new class is never the old one
        y2[idx] = classes[(pos + step) % len(classes)]
    else:  # nearest
        present = np.array([c for c in classes if (y == c).any()])
        if len(present) < 2:
            raise ValueError("a relabelling needs rows of at least two classes")
        U = _unit_rms(X)
        means = np.stack([U[y == c].mean(0) for c in present])
        d = ((U[idx, None, :] - means[None, :, :]) ** 2).sum(2)  # n_bad x classes
        d[y[idx, None] == present[None, :]] = np.inf  # never its own class
        y2[idx] = present[d.argmin(1)]
    for a, b in zip(y[idx].tolist(), y2[idx].tolist()):
        key = f"{a}->{b}"
        info["confusion"][key] = info["confusion"].get(key, 0) + 1
    return X.copy(), y2, info
