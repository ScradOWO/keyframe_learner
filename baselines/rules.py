"""Unknown-threshold rules: a novelty score per proposal and a way to set the cutoff on it.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-30
CS 7170 Advanced Perception

Every rule labels a proposal with the method's best class (the argmax of its scores, as before) and calls it unknown
when its novelty score falls below a cutoff. A rule id is "<novelty>:<cut>".

Novelty scores (higher = more like a known class):
  raw       the best class score (the rule used so far)
  norm      the best class score, centred and scaled per class by the median and spread of that class's own
            calibration boxes
  perclass  the best class score minus a per-class cutoff, set so a share of that class's own calibration boxes stays
            known (with the usual finite-sample correction), scaled by the class's spread; its cut is always 0
  margin    best class score minus the second best
  energy    log-sum-exp of the seen classes' scores
  gate      memory only: the gate z-score of the best class's closest keyframe, or how unusual the row's dropped part
            is, whichever is lower
  null      memory only: bits saved by the best class over a class-agnostic "any object" memory

Cuts:
  s95       keep 95% of calibration known boxes known (rule a)
  hmean     the held-out share (rule b): mean over folds of the share that best separates hidden classes
  hmedian   the same with the median over folds
  zero      a fixed cutoff of 0 (perclass only)

Only calibration boxes of classes seen so far are read; held-out cuts read the fold copies, which never saw the hidden
classes. All per-class statistics are 2 numbers per seen class; the gate rule also uses 2 per keyframe.
"""

import numpy as np

import detect

MEMORY_ONLY = ("gate", "null")
NOVELTIES = ("raw", "norm", "perclass", "margin", "energy", "gate", "null")
CUTS = ("s95", "hmean", "hmedian", "zero")
ALL_RULES = [
    "raw:s95",
    "raw:hmean",
    "raw:hmedian",
    "norm:s95",
    "norm:hmean",
    "norm:hmedian",
    "perclass:zero",
    "margin:s95",
    "margin:hmean",
    "energy:s95",
    "energy:hmean",
    "gate:s95",
    "gate:hmean",
    "null:s95",
    "null:hmean",
]
MIN_BOXES = 10  # classes with fewer calibration boxes borrow the pooled statistics
SHARE = 0.95


def parse(rule):
    """(novelty, cut) of a rule id, checked."""
    nov, cut = rule.split(":")
    if nov not in NOVELTIES or cut not in CUTS or (cut == "zero") != (nov == "perclass"):
        raise ValueError(f"unknown rule {rule}")
    return nov, cut


def rules_for(names, is_memory):
    """The rules that apply to a method: memory-only novelties are dropped for the baselines."""
    return [r for r in names if is_memory or parse(r)[0] not in MEMORY_ONLY]


def _robust(v):
    """Median and scaled MAD of v (spread floored so it is never 0)."""
    med = float(np.median(v))
    return med, max(1.4826 * float(np.median(np.abs(v - med))), 1e-3)


def fit(nov, ext, y, seen, mem=None):
    """Statistics a novelty score needs, from calibration boxes of seen classes.

    ext: the method's outputs on those boxes ({"S": n x 80, and for the memory "Z", "off", "N"}); y: their labels;
    seen: the classes the method has learned; mem: the memory (for its training statistics), or None."""
    p = {}
    if nov in ("norm", "perclass"):
        S = ext["S"]
        own = S[np.arange(len(y)), y]
        pooled = _robust(own)
        med, sd, cut = np.zeros(S.shape[1]), np.ones(S.shape[1]), np.full(S.shape[1], -np.inf)
        for c in seen:
            v = own[y == c]
            med[c], sd[c] = _robust(v) if len(v) >= MIN_BOXES else pooled
            if nov == "perclass":
                # split-conformal lower quantile: keeps at least SHARE of this class's boxes in expectation
                k = int(np.floor((len(v) + 1) * (1 - SHARE)))
                cut[c] = np.sort(v)[k - 1] if k >= 1 else (np.min(v) if len(v) else pooled[0])
        p.update(med=med, sd=sd, cut=cut)
    if nov == "gate":
        p["off_mean"], p["off_sd"] = mem.off_stats()
        p["has_off"] = (
            mem.space["d_off"] > 0
        )  # with K = D nothing is dropped, and its z would be 0 for every row
    return p


def novelty(nov, ext, p, seen):
    """(labels, novelty) per row: the argmax class of S, and the rule's novelty score (higher = more known)."""
    S = ext["S"]
    lab = S.argmax(1)
    best = S[np.arange(len(S)), lab]
    if nov == "raw":
        v = best
    elif nov == "norm":
        v = (best - p["med"][lab]) / p["sd"][lab]
    elif nov == "perclass":
        v = (best - p["cut"][lab]) / p["sd"][lab]
    elif nov == "margin":
        Ss = S[:, seen]
        top2 = np.partition(Ss, -2, axis=1)[:, -2:] if Ss.shape[1] >= 2 else np.stack([Ss[:, 0], Ss[:, 0]], 1)
        v = top2.max(1) - top2.min(1)
    elif nov == "energy":
        Ss = S[:, seen].astype(np.float64)
        m = Ss.max(1)
        v = m + np.log(np.exp(Ss - m[:, None]).sum(1))
    elif nov == "gate":
        z_in = ext["Z"][np.arange(len(S)), lab]
        z_off = -(ext["off"] - p["off_mean"]) / p["off_sd"]
        v = np.minimum(z_in, z_off) if p.get("has_off", True) else z_in
    elif nov == "null":
        v = best - ext["N"]
    else:
        raise ValueError(nov)
    return lab, np.nan_to_num(np.asarray(v, np.float64), nan=-1e9, neginf=-1e9, posinf=1e9)


def cut_value(v, share):
    """Cutoff on novelty scores v that keeps `share` of them known."""
    return float(np.quantile(v, 1 - share))


def choose(rule, main, yv, seen, folds, mem=None):
    """Fit a rule on calibration boxes. Returns the fitted rule and its calibration diagnostics.

    main: the method's outputs on calibration boxes of seen classes. folds: list of (outputs of a fold copy on the same
    boxes, which boxes belong to classes that copy never saw, the fold copy's seen classes, the fold copy itself), used
    by held-out cuts and by the fold proxy. Returns {"nov", "params", "tau", "scale", "share", "fold_ba", "fold_kept",
    "fold_flagged"}; share is the share of known boxes the cut keeps."""
    nov, cut = parse(rule)
    params = fit(nov, main, yv, seen, mem)
    _, v = novelty(nov, main, params, seen)
    # section: per fold, the same novelty fitted on the visible boxes only
    per_fold = []
    for out, hid, fseen, fm in folds:
        if hid.all() or not hid.any():
            continue
        fp = fit(
            nov,
            {k: (x[~hid] if x is not None else None) for k, x in out.items()},
            yv[~hid],
            fseen,
            fm if mem is not None else None,
        )
        per_fold.append((novelty(nov, out, fp, fseen)[1], hid))
    if cut == "s95":
        share = SHARE
    elif cut == "zero":
        share = float((v >= 0).mean())
    else:
        shares = [detect.heldout_share(fv, hid) for fv, hid in per_fold]
        if not shares:
            share = SHARE  # no fold could hide a class (cannot happen with 4 folds of 20 classes per task)
        else:
            share = float(np.mean(shares) if cut == "hmean" else np.median(shares))
    tau = 0.0 if cut == "zero" else cut_value(v, share)
    # section: fold proxy, balanced accuracy of known kept and hidden flagged with this rule's cut
    kept, flagged = [], []
    for fv, hid in per_fold:
        t = 0.0 if cut == "zero" else cut_value(fv[~hid], share)
        kept.append(float((fv[~hid] >= t).mean()))
        flagged.append(float((fv[hid] < t).mean()))
    fk = float(np.mean(kept)) if kept else None
    ff = float(np.mean(flagged)) if flagged else None
    return {
        "rule": rule,
        "nov": nov,
        "params": params,
        "tau": tau,
        "scale": float(np.std(v)) or 1.0,
        "share": share,
        "fold_kept": fk,
        "fold_flagged": ff,
        "fold_ba": None if fk is None else 0.5 * (fk + ff),
    }


def apply(fitted, ext, seen):
    """(labels, novelty minus cutoff) for new rows; unknown where the second is below 0."""
    lab, v = novelty(fitted["nov"], ext, fitted["params"], seen)
    return lab, v - fitted["tau"]


def extra_floats(rule, n_seen, n_keyframes=0):
    """Stored numbers a rule adds on top of the method: 2 per seen class for per-class statistics, 2 per keyframe plus 2
    for the gate. The null memory is counted separately (its keyframes)."""
    nov, _ = parse(rule)
    if nov in ("norm", "perclass"):
        return 2 * n_seen
    if nov == "gate":
        return 2 * n_keyframes + 2
    return 0
