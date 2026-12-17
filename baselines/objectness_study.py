"""How well do class-agnostic signals tell object proposals from background? Measured on calibration images.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

    python baselines/objectness_study.py [--train-shards 60] [--name objectness_study]

Scorers are fit on proposals of task-1 training images (baselines/objectness.py). On calibration images, a proposal is
  object      IoU >= 0.5 with a seen-class (task-1) ground-truth box,
  background  IoU < 0.5 with every ground-truth box,
  later-class IoU >= 0.5 with a box of a later class only.
AUC and AP are object vs background. At each `keep` level the threshold keeps that share of object proposals, and the
table gives the share of all proposals, of background and of later-class objects that survive. The later-class column
reads future labels, so it is analysis only and must never be used to choose anything.

Writes results/<run_id>/objectness.csv.
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for sub in ("baselines", "eval", "pipeline"):
    sys.path.insert(0, os.path.join(REPO, sub))
import data  # noqa: E402
import methods as M  # noqa: E402
import objectness as O  # noqa: E402
import runlog  # noqa: E402

KEEPS = (0.95, 0.9, 0.8)


def main():
    """Compare proposal ranking features against the available object labels."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train-shards", type=int, default=60, help="task-1 training shards used to fit the scorers"
    )
    ap.add_argument("--name", default="objectness_study")
    a = ap.parse_args()
    run_dir = runlog.start_run(a.name, vars(a), 0)
    t0 = time.time()

    sizes = data.load_sizes()
    roles = data.load_roles()
    trP = data.read_queue("q2_t1", "P", max_shards=a.train_shards)
    trG = data.read_queue("q2_t1", "G", max_shards=a.train_shards)
    tr_obj = O.best_overlaps(trP, trG, 20)[0] >= 0.5
    caP = data.read_queue("q1_val", "P")
    caG = data.read_queue("q1_val", "G")
    seen, later = O.best_overlaps(caP, caG, 20)
    obj = seen >= 0.5
    bg = (seen < 0.5) & (later < 0.5)
    unk = (later >= 0.5) & ~obj
    print(
        f"train: {len(trP['image_id'])} proposals, {100 * tr_obj.mean():.1f}% objects | calibration: {len(caP['image_id'])} "
        f"proposals, {obj.sum()} object, {bg.sum()} background, {unk.sum()} later-class ({time.time() - t0:.0f}s)",
        flush=True,
    )

    scores = {}
    # single geometric signals, sign set on the training images
    gtr, gca = O.geom_features(trP, sizes), O.geom_features(caP, sizes)
    for j, name in enumerate(O.GEOM_NAMES):
        sign = 1.0 if O.auc(gtr[:, j], tr_obj) >= 0.5 else -1.0
        scores[f"single:{name}{'' if sign > 0 else ' (negated)'}"] = sign * gca[:, j].astype(np.float64)
    for kind in O.KINDS:
        t1 = time.time()
        scores[f"model:{kind}"] = (
            O.Objectness(kind).fit(trP, tr_obj, sizes, data.prep).score(caP, sizes, data.prep)
        )
        print(f"fit {kind} in {time.time() - t1:.0f}s", flush=True)
    # reference: the NCM novelty score the baselines already use (best class score), learned on task-1 boxes
    X, y = data.learning_set(data.read_queue("q2_t1", "G"), roles, 0)
    ncm = M.NCM()
    ncm.learn(0, data.prep(X), y)
    scores["reference:ncm_best_score"] = np.concatenate(
        [ncm.scores(data.prep(caP["feat"][i : i + 16384])).max(1) for i in range(0, len(caP["feat"]), 16384)]
    )

    rows = []
    ob = obj | bg
    for name, s in scores.items():
        row = {
            "signal": name,
            "auc_obj_vs_bg": O.auc(s[ob], obj[ob]),
            "ap_obj_vs_bg": O.average_precision(s[ob], obj[ob]),
            "base_rate_obj": float(obj[ob].mean()),
        }
        for k in KEEPS:
            thr = O.keep_threshold(s, obj, k)
            kept = s >= thr
            row[f"keep{k}_kept_all"] = float(kept.mean())
            row[f"keep{k}_kept_bg"] = float(kept[bg].mean())
            row[f"keep{k}_kept_later_obj"] = float(kept[unk].mean()) if unk.any() else None
        rows.append(row)
        print(
            f"{name:<34} AUC {row['auc_obj_vs_bg']:.3f}  AP {row['ap_obj_vs_bg']:.3f}  | keep 90% of objects: "
            f"{100 * row['keep0.9_kept_all']:.0f}% of proposals, {100 * row['keep0.9_kept_bg']:.0f}% of background, "
            f"{100 * (row['keep0.9_kept_later_obj'] or 0):.0f}% of later-class objects",
            flush=True,
        )
    runlog.write_metrics(run_dir, rows, "objectness.csv")
    print(f"done in {time.time() - t0:.0f}s; {run_dir}/objectness.csv")


if __name__ == "__main__":
    main()
