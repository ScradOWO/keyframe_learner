"""Choices made on calibration data only: the keyframe-memory configuration and the objectness scorer.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-29
CS 7170 Advanced Perception

    python experiments/pick_config.py memory  RESULTS/*_pilot_kf_*      # memory configuration from the VOC check
    python experiments/pick_config.py scorer  RUN_GEOM RUN_GEOMFEAT     # objectness scorer from the full rank runs

Both read only the calibration columns of metrics.csv (cal_known_map50, cal_gt_acc_seen), never test columns.
For every (method, task) the objectness weight alpha is the one with the best calibration known mAP, as in the runs.

memory: a configuration (K, r, growth) is scored by its calibration known mAP at its best alpha, averaged over the
objectness scorers it was run with; the highest wins and fewer bytes break ties. It also reports the gate: the chosen
configuration's calibration accuracy on ground-truth boxes against nearest class mean's in the same runs.
scorer: the scorer with the higher calibration known mAP averaged over methods and tasks wins.
The choice is printed and written as JSON to --out.
"""

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict


def rows_of(run_dir):
    """metrics.csv rows of a run folder, numbers parsed."""
    with open(os.path.join(run_dir, "metrics.csv")) as f:
        out = []
        for r in csv.DictReader(f):
            for k, v in r.items():
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
            out.append(r)
        return out


def best_alpha(rows):
    """{(method, task): row with the highest cal_known_map50} over the alphas of one run."""
    best = {}
    for r in rows:
        key = (r["method"], int(r["task"]))
        if key in best and best[key].get("threshold_rule") != r.get("threshold_rule"):
            raise ValueError("Multiple rules require summarize_rules.py")
        if key in best and "cal_known_map50" not in r:
            raise ValueError("report fixed ranking weights separately with local_tables.py")
        if key not in best or r["cal_known_map50"] > best[key]["cal_known_map50"]:
            best[key] = r
    return best


def pick_memory(run_dirs):
    """Memory configuration with the best calibration known mAP (mean over scorers), plus the NCM gate."""
    score, size, acc, ncm_acc, where = (
        defaultdict(list),
        {},
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for d in run_dirs:
        for (method, task), r in best_alpha(rows_of(d)).items():
            if task != 1:
                continue
            if method.startswith("keyframe"):
                score[method].append(r["cal_known_map50"])
                size[method] = r["bytes"]
                acc[method].append(r["cal_gt_acc_seen"])
                where[method].append(
                    (os.path.basename(d), r["objectness"], r["obj_alpha"], r["cal_known_map50"])
                )
            elif method == "ncm":
                ncm_acc[r["objectness"]].append(r["cal_gt_acc_seen"])
    if not score:
        raise SystemExit("no keyframe rows found")
    table = sorted(((sum(v) / len(v), -size[m], m) for m, v in score.items()), reverse=True)
    for s, neg_bytes, m in table:
        print(
            f"{m:32s} cal known mAP {s:6.2f}  bytes {-neg_bytes:>12.0f}  cal GT acc {sum(acc[m]) / len(acc[m]):6.2f}"
        )
    chosen = table[0][2]
    k, r, g = re.match(r"keyframe_K(\d+)_r(\d+)_(\w+)", chosen).groups()
    all_ncm = [v for vs in ncm_acc.values() for v in vs]
    gate = None
    if all_ncm:
        gate = {
            "memory_cal_gt_acc": sum(acc[chosen]) / len(acc[chosen]),
            "ncm_cal_gt_acc": sum(all_ncm) / len(all_ncm),
        }
        gate["passed"] = gate["memory_cal_gt_acc"] >= gate["ncm_cal_gt_acc"]
    return {
        "method": chosen,
        "K": int(k),
        "r": int(r),
        "growth": g,
        "cal_known_map50": table[0][0],
        "runs": where[chosen],
        "gate": gate,
    }


def pick_scorer(run_dirs):
    """Objectness scorer whose run has the best mean calibration known mAP over methods and tasks."""
    out = {}
    for d in run_dirs:
        best = best_alpha(rows_of(d))
        kind = next(iter(best.values()))["objectness"]
        vals = [r["cal_known_map50"] for r in best.values()]
        out[kind] = {
            "run": os.path.basename(d),
            "mean_cal_known_map50": sum(vals) / len(vals),
            "cells": len(vals),
        }
        print(
            f"{kind:10s} mean cal known mAP {out[kind]['mean_cal_known_map50']:.3f} over {len(vals)} (method, task) cells"
        )
    chosen = max(out, key=lambda k: out[k]["mean_cal_known_map50"])
    return {"objectness": chosen, "candidates": out}


def main():
    """Select a memory or ranking configuration from calibration scores."""
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("memory", "scorer"))
    ap.add_argument("runs", nargs="+", help="run folders (globs allowed)")
    ap.add_argument("--out", default=None, help="JSON file for the choice")
    a = ap.parse_args()
    runs = sorted({d for p in a.runs for d in glob.glob(p) if os.path.exists(os.path.join(d, "metrics.csv"))})
    choice = pick_memory(runs) if a.what == "memory" else pick_scorer(runs)
    print(json.dumps(choice, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(choice, f, indent=1)


if __name__ == "__main__":
    main()
