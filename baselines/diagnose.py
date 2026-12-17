"""Diagnostics for detection numbers: how much is lost to the proposals, to background proposals, and to the classifier.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

    python baselines/diagnose.py [--max-test-shards N] [--task 0]

Uses test ground truth, so it is for understanding numbers only and never for tuning anything. It prints:
  * proposal recall: share of known-class test boxes covered by some SAM proposal at IoU >= 0.5
  * oracle labels: each proposal takes the class of its best-overlapping ground-truth box (IoU >= 0.5, confidence = IoU),
    proposals matching nothing are dropped; this is the known mAP ceiling for these proposals and this evaluator
  * NCM with background removed: NCM labels, but proposals that overlap no ground-truth box are dropped; the gap to
    plain NCM is what background proposals cost
Writes results/<run_id>/diagnose.csv.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for sub in ("baselines", "eval", "pipeline"):
    sys.path.insert(0, os.path.join(REPO, sub))
import common as C  # noqa: E402
import data  # noqa: E402
import detect  # noqa: E402
import methods as M  # noqa: E402
import owod_eval  # noqa: E402
import runlog  # noqa: E402


def iou_matrix(a, b):
    """IoU between every box in a (n x 4) and b (m x 4)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def main():
    """Measure detection errors under controlled proposal and label substitutions."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-test-shards", type=int, default=None)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--name", default="diagnose")
    ap.add_argument(
        "--train-shards",
        default=None,
        help="JSON {queue: [shards]} pinning the task-1 shards NCM learns from",
    )
    a = ap.parse_args()
    n_seen = 20 * (a.task + 1)
    run_dir = runlog.start_run(a.name, vars(a), 0)

    P = data.read_queue("q0_test", "P", max_shards=a.max_test_shards)
    G = data.read_queue("q0_test", "G", max_shards=a.max_test_shards)
    gt_by_img = {}
    for i, iid in enumerate(G["image_id"]):
        gt_by_img.setdefault(iid, []).append(i)

    # best-overlapping ground truth of every proposal, and best proposal of every ground-truth box
    best_iou = np.zeros(len(P["image_id"]))
    best_cls = np.full(len(P["image_id"]), -1)
    gt_cover = np.zeros(len(G["image_id"]))
    order = np.argsort(P["image_id"], kind="stable")
    uniq, start = np.unique(P["image_id"][order], return_index=True)
    for iid, idx in zip(uniq.tolist(), np.split(order, start[1:])):
        g = np.array(gt_by_img.get(iid, []), int)
        if not len(g):
            continue
        M_ = iou_matrix(P["box"][idx], G["box"][g])
        j = M_.argmax(1)
        best_iou[idx] = M_.max(1)
        best_cls[idx] = G["label"][g][j]
        gt_cover[g] = np.maximum(gt_cover[g], M_.max(0))

    known = (G["label"] < n_seen) & (G["difficult"] == 0)
    stats = {
        "test_images": len(uniq),
        "proposals": len(P["image_id"]),
        "proposals_per_image": len(P["image_id"]) / max(len(uniq), 1),
        "proposal_recall_iou50_pct": 100 * float((gt_cover[known] >= 0.5).mean()),
        "proposal_recall_iou70_pct": 100 * float((gt_cover[known] >= 0.7).mean()),
        "proposals_matching_gt_iou50_pct": 100 * float((best_iou >= 0.5).mean()),
    }
    for k, v in stats.items():
        print(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")
    rows = [{"setting": "stats", **stats}]

    test_ids = set(P["image_id"].tolist())
    with open(os.path.join(C.SPLITS, "all_task_test.txt")) as f:
        lines = [l.strip() for l in f if l.strip() in test_ids]
    imageset = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"diag_images_{os.getpid()}.txt")
    with open(imageset, "w") as f:
        f.write("\n".join(lines) + "\n")
    ann = os.path.join(C.INDEX, "eval", "Annotations")

    def report(name, dets):
        """Evaluate one diagnostic setting and save the metrics immediately."""
        r = owod_eval.evaluate_owod(dets, a.task, ann, imageset)
        rows.append({"setting": name, **{k: r[k] for k in ("known_map50", "u_recall", "a_ose", "wi")}})
        runlog.write_metrics(run_dir, rows, "diagnose.csv")
        print(
            f"{name:<36} known mAP {r['known_map50']:6.2f}  U-Recall {r['u_recall']:6.2f}  A-OSE {r['a_ose']:6d}  WI {r['wi']:.4f}"
        )

    # oracle: class of the best-overlapping ground truth (future classes become unknown), confidence = IoU
    m = best_iou >= 0.5
    lab = np.where(best_cls >= n_seen, detect.UNKNOWN, best_cls)
    dets = {}
    for iid, idx in zip(uniq.tolist(), np.split(order, start[1:])):
        k = idx[m[idx]]
        dets[iid] = (P["box"][k], best_iou[k], lab[k])
    report("oracle labels, matched proposals", dets)

    # NCM, with and without background proposals
    roles = data.load_roles()
    shards = None
    if a.train_shards:
        with open(a.train_shards) as f:
            shards = json.load(f)["q2_t1"]
    tr = data.read_queue("q2_t1", "G", shards=shards)
    X, y = data.learning_set(tr, roles, 0)
    ncm = M.NCM()
    ncm.learn(0, data.prep(X), y)
    val = data.read_queue("q1_val", "G")
    Xv, yv = data.seen_gt(val, n_seen)
    tau, scale = detect.choose_threshold(ncm.scores(data.prep(Xv)).max(1))
    S = np.concatenate(
        [ncm.scores(data.prep(P["feat"][i : i + 16384])) for i in range(0, len(P["feat"]), 16384)]
    )
    report("NCM", detect.make_detections(P["image_id"], P["box"], S, tau, scale))
    report(
        "NCM, background proposals dropped",
        detect.make_detections(P["image_id"][m], P["box"][m], S[m], tau, scale),
    )
    # threshold just below the lowest score: every proposal known, confidences still ordered by score
    report(
        "NCM, no unknowns (all known)",
        detect.make_detections(P["image_id"], P["box"], S, float(S.max(1).min()) - 1e-3, scale),
    )
    os.remove(imageset)


if __name__ == "__main__":
    main()
