"""Cost of adding one class: time and bytes for each method to learn a single new class after task 1.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-30
CS 7170 Advanced Perception

    python experiments/add_class_cost.py --kf-run RESULTS/<full_kf run> --base-run RESULTS/<full_rank run> --out cost.csv

Every method first learns task 1 on the training shards that the keyframe run used. The memory starts from that run's saved
task-1 state, so it is not relearned. Then, starting from that task-1 state each time, every method learns each task-2
class on its own (only that class's boxes from task-2 training images). One CSV row per (method, class) gives the wall
time, the bytes before and after, and the number of boxes learned. The linear heads use the learning rate and weight decay
that the baseline run chose on calibration. No test or calibration images are read.
"""

import argparse
import copy
import csv
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
import data  # noqa: E402
import keyframe as KF  # noqa: E402
import methods as M  # noqa: E402
import bytes as B  # noqa: E402  (eval/bytes.py, put on the path by methods)


def linear_hparams(run):
    """(lr, wd) the baseline run chose on calibration, read from its metrics.csv."""
    with open(os.path.join(run, "metrics.csv")) as f:
        for r in csv.DictReader(f):
            if r.get("linear_lr"):
                return float(r["linear_lr"]), float(r["linear_wd"])
    raise SystemExit("no linear_lr in the baseline run's metrics.csv")


def memory_add(kf, state1, X, c, workdir):
    """Learn class c alone from the saved task-1 state with kfmem. Returns (seconds, bytes before, bytes after)."""
    kf.state, kf.info = state1, json.loads(kf._run(["info", "--state", state1]))
    before = B.count_bytes(kf.parts())
    task = os.path.join(workdir, f"add{c}.tsk")
    KF.write_task(task, KF.project(X, kf.space)[:, :-1], np.full(len(X), c), [c])
    t0 = time.time()
    kf.info = json.loads(
        kf._run(["step", "--state", state1, "--task", task, "--out", os.path.join(workdir, f"add{c}.kfm")])
    )
    sec = time.time() - t0
    return sec, before, B.count_bytes(kf.parts())


def main():
    """Measure independent class additions from the same task 1 state."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--kf-run", required=True, help="run folder with kf/main/state1.kfm and kf/object_space.npz"
    )
    ap.add_argument(
        "--base-run", required=True, help="baseline run, for the linear heads' calibration-chosen lr and wd"
    )
    ap.add_argument("--methods", default="keyframe,ncm,slda,knn,linear_ft,linear_replay,linear_joint")
    ap.add_argument("--replay-mb", type=float, default=5.0)
    ap.add_argument("--epochs", type=int, default=30)
    output = ap.add_mutually_exclusive_group(required=True)
    output.add_argument("--out")
    output.add_argument(
        "--local-study", action="store_true", help="log a seed-zero run using the reference T1 budget"
    )
    a = ap.parse_args()
    if a.local_study:
        import runlog
        from run_baselines import replay_limits

        for path in (a.kf_run, a.base_run):
            with open(os.path.join(path, "config.json")) as f:
                if json.load(f)["seed"] != 0:
                    ap.error("local class costs require seed zero")
        a.replay_mb = replay_limits(os.path.join(a.kf_run, "metrics.csv"), 1)[0] / 1e6
        folder = runlog.start_run("add_cost", vars(a), 0)
        a.out = os.path.join(folder, "metrics.csv")
    names = a.methods.split(",")

    # section: training data of tasks 1 and 2, from the shards the keyframe run used
    with open(os.path.join(a.kf_run, "train_shards.json")) as f:
        used = json.load(f)
    roles = data.load_roles()
    X1, y1 = data.learning_set(data.read_queue("q2_t1", "G", shards=used["q2_t1"]), roles, 0)
    X2, y2 = data.learning_set(data.read_queue("q3_coco", "G", shards=used["q3_coco"]), roles, 1)
    X1, X2 = data.prep(X1), data.prep(X2)
    lr, wd = linear_hparams(a.base_run)

    rows = []
    for name in names:
        # section: one learner after task 1
        if name == "keyframe":
            space = KF.load_space(os.path.join(a.kf_run, "kf", "object_space.npz"))
            workdir = tempfile.mkdtemp(prefix="addcls_")
            base = KF.KeyframeMemory(space, workdir)
            state1 = os.path.join(a.kf_run, "kf", "main", "state1.kfm")
        else:
            base = {
                "ncm": lambda: M.NCM(),
                "slda": lambda: M.SLDA(),
                "knn": lambda: M.OneNN(),
                "linear_ft": lambda: M.LinearHead("ft", lr=lr, wd=wd, epochs=a.epochs),
                "linear_replay": lambda: M.LinearHead(
                    "replay", budget_bytes=a.replay_mb * 10**6, lr=lr, wd=wd, epochs=a.epochs
                ),
                "linear_joint": lambda: M.LinearHead("joint", lr=lr, wd=wd, epochs=a.epochs),
            }[name]()
            base.learn(0, X1, y1)

        # section: each task-2 class on its own, always from the task-1 state
        for c in data.task_classes(1):
            Xc = X2[y2 == c]
            if name == "keyframe":
                sec, before, after = memory_add(base, state1, Xc, c, workdir)
            else:
                m = copy.deepcopy(base)
                before = B.count_bytes(m.parts())
                t0 = time.time()
                m.learn(1, Xc, np.full(len(Xc), c))
                sec = time.time() - t0
                after = B.count_bytes(m.parts())
            rows.append(
                {
                    "method": base.name,
                    "class": c,
                    "boxes": len(Xc),
                    "seconds": round(sec, 4),
                    "bytes_before": before,
                    "bytes_after": after,
                    "bytes_added": after - before,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
        if name == "keyframe":
            shutil.rmtree(workdir, ignore_errors=True)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
