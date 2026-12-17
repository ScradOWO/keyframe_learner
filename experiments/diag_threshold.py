"""Calibration-only diagnostic of the unknown threshold: which boxes and proposals each rule keeps, split by the task that
introduced their class.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-30
CS 7170 Advanced Perception

    python experiments/diag_threshold.py --kf-run RESULTS/<full_kf_heldout run> --base-run RESULTS/<full_base_heldout run> \
        --tasks 2,3 --out diag.json

It reloads the memory's saved states and relearns nearest class mean (cheap) on the same training shards. Then it scores
calibration ground-truth boxes and calibration proposals. Test images are never read. For each method, task and threshold
rule (share 0.95 and the held-out share from that run's metrics.csv), it reports, per task group of the true class:
- GT boxes: share kept known, share labelled correctly, and share both kept and correct
- proposals overlapping a seen-class box (IoU >= 0.5): the same three shares
- proposals overlapping no box: share kept known (background that passes the threshold)
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines"))
import data  # noqa: E402
import detect  # noqa: E402
import keyframe as KF  # noqa: E402
import methods as M  # noqa: E402
import objectness as O  # noqa: E402


def heldout_accept(run, method):
    """Task -> held-out acceptance share recorded for `method` in a run's metrics.csv."""
    out = {}
    with open(os.path.join(run, "metrics.csv")) as f:
        for r in csv.DictReader(f):
            if r["method"] == method:
                out[int(r["task"])] = float(r["accept"])
    return out


def match(P, G, n_seen):
    """Per proposal: best IoU with a non-difficult seen-class GT box and that box's label (-1 when there is none)."""
    iou = np.zeros(len(P["image_id"]))
    lab = np.full(len(P["image_id"]), -1)
    gt = {iid: idx for iid, idx in O.groups(G["image_id"])}
    for iid, idx in O.groups(P["image_id"]):
        g = gt.get(iid)
        if g is None:
            continue
        g = g[(G["difficult"][g] == 0) & (G["label"][g] < n_seen)]
        if not len(g):
            continue
        Mx = O.iou_matrix(P["box"][idx], G["box"][g])
        j = Mx.argmax(1)
        iou[idx] = Mx[np.arange(len(idx)), j]
        lab[idx] = G["label"][g][j]
    return iou, lab


def shares(S, y, tau, n_groups):
    """kept / correct / kept-and-correct shares per task group of the true labels y."""
    best, pred = S.max(1), S.argmax(1)
    out = []
    for g in range(n_groups):
        m = (y // 20) == g
        if not m.any():
            out.append(None)
            continue
        kept, ok = best[m] >= tau, pred[m] == y[m]
        out.append(
            {
                "n": int(m.sum()),
                "kept": round(float(kept.mean()), 4),
                "correct": round(float(ok.mean()), 4),
                "kept_and_correct": round(float((kept & ok).mean()), 4),
            }
        )
    return out


def main():
    """Compare novelty scores for known, unknown and background proposals."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--kf-run", required=True)
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--tasks", default="2,3")
    ap.add_argument("--background-sample", type=int, default=50000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = [int(t) for t in a.tasks.split(",")]
    rng = np.random.default_rng(0)

    # section: the memory's saved states and object space
    space = KF.load_space(os.path.join(a.kf_run, "kf", "object_space.npz"))
    kf = KF.KeyframeMemory(space, os.path.join(a.kf_run, "kf", "diag"))
    kf_name = kf.name
    accept_b = {kf_name: heldout_accept(a.kf_run, kf_name), "ncm": heldout_accept(a.base_run, "ncm")}

    # section: nearest class mean relearned on the run's training shards (labels of task t only, as in the run)
    with open(os.path.join(a.kf_run, "train_shards.json")) as f:
        used = json.load(f)
    roles = data.load_roles()
    queues = sorted(set(data.TASK_QUEUE[: max(tasks)]))
    train_gt = {q: data.read_queue(q, "G", shards=used[q]) for q in queues}
    ncm = M.NCM()

    # section: calibration boxes and proposals
    val = data.read_queue("q1_val", "G")
    cal_p = data.read_queue("q1_val", "P")

    report = {}
    for t in range(1, max(tasks) + 1):
        X, y = data.learning_set(train_gt[data.TASK_QUEUE[t - 1]], roles, t - 1)
        ncm.learn(t - 1, data.prep(X), y)
        if t not in tasks:
            continue
        kf.state = os.path.join(a.kf_run, "kf", "main", f"state{t}.kfm")
        n_seen = 20 * t
        Xv, yv = data.seen_gt(val, n_seen)
        Xv = data.prep(Xv)
        iou, lab = match(cal_p, val, n_seen)
        on = np.flatnonzero(iou >= 0.5)
        off = np.flatnonzero(iou < 0.1)
        off = rng.choice(off, min(a.background_sample, len(off)), replace=False)
        Xp_on, Xp_off = data.prep(cal_p["feat"][on]), data.prep(cal_p["feat"][off])
        for name, m in ((kf_name, kf), ("ncm", ncm)):
            Sv = m.scores(Xv)
            S_on, S_off = m.scores(Xp_on), m.scores(Xp_off)
            res = {}
            for rule, acc in (("share0.95", 0.95), ("heldout", accept_b[name][t])):
                tau, _ = detect.choose_threshold(Sv.max(1), acc)
                res[rule] = {
                    "accept": round(acc, 4),
                    "gt": shares(Sv, yv, tau, t),
                    "proposals_on_object": shares(S_on, lab[on], tau, t),
                    "background_kept": round(float((S_off.max(1) >= tau).mean()), 4),
                }
            report[f"{name} task {t}"] = res
            print(name, "task", t, json.dumps(res), flush=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
