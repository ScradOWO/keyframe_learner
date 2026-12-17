"""Audit and aggregate the local four-task study, preserving every ranking and seed.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import argparse
import csv
import json
import math
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import common as C
from summarize import latest
from pick_config import rows_of

DESIGN = dict(ref=3, simple=1, knn=1, linear=3, K32=3, K64=3, one=3, q4=3, q8=3, fullwidth=3, rules=3)
FULL_TEST = {k: DESIGN[k] for k in ("ref", "fullwidth", "simple", "knn", "linear")}
PARALLEL = dict(ref=3, fullwidth=3, ncm=1, slda=1, knn=1, linear_joint=3, linear_ft=3, linear_replay=3)
EXPLORER = dict(ref=3, fullwidth=3, linear_replay=3)
GROUP = dict(ncm="simple", slda="simple", linear_joint="linear", linear_ft="linear", linear_replay="linear")
FIELDS = (
    "known_map50",
    "prev_map50",
    "curr_map50",
    "u_recall",
    "unknown_ap50",
    "a_ose",
    "wi",
    "total_bytes",
    "total_bytes_with_deltas",
    "checkpoint_bytes",
    "checkpoint_bytes_with_deltas",
    "gt_acc_seen",
    "gt_acc_task1",
    "n_keyframes",
    "unknown_detections",
    "t1_map",
    "loss",
    "replay_budget",
    "learn_boxes",
    "eval_images",
    "list_images",
    "proposals",
    "unknown_per_image",
)


def write(path, rows):
    """Write a derived table with an explicit field order."""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def check_explorer(name, cfg, shards, rows):
    """Reject pilot training, a partial test cache, or a different ranking and memory setup."""
    if shards != {"q2_t1": list(range(312)), "q3_coco": list(range(1910))}:
        raise ValueError("Incomplete Explorer training shards")
    width, q = (768, 4) if name == "fullwidth" else (256, 16)
    method = "linear_replay_matched" if name == "linear_replay" else f"keyframe_K{width}_r16_dl"
    if (cfg["kf_K"], cfg["kf_q"], cfg["obj_train_shards"], cfg["fixed_alpha"]) != (width, q, 60, True):
        raise ValueError("Unexpected Explorer configuration")
    alphas = {0.5} if name == "fullwidth" else {0.5, 1.0}
    if {(r["task"], r["obj_alpha"]) for r in rows} != {(t, a) for t in range(1, 5) for a in alphas}:
        raise ValueError("Incomplete Explorer rankings")
    for r in rows:
        boxes = (37594, 109847, 109291, 132689)[int(r["task"]) - 1]
        if (
            r["method"],
            r["learn_boxes"],
            r["proposals"],
            r["threshold_rule"],
            r["accept"],
            r["objectness"],
        ) != (method, boxes, 763155, "share", 0.95, "geom+feat"):
            raise ValueError("Unexpected Explorer metrics or coverage")


def aggregate(runs, design=DESIGN):
    """Validate paired splits and average only within the same method, rule, task and alpha."""
    groups = defaultdict(list)
    manifest, split, budgets = [], None, {}
    # Match the task, seed and training split before averaging any runs.
    for name, seeds in design.items():
        for seed in range(seeds):
            path = latest(runs, name, seed)
            if not path:
                raise ValueError(f"missing {name} seed {seed}")
            d = Path(path)
            config = json.loads((d / "config.json").read_text())
            current = (json.loads((d / "train_shards.json").read_text()), (d / "eval_images.txt").read_text())
            if split is None:
                split = current
            if current != split or config["seed"] != seed or "done in " not in (d / "run.log").read_text():
                raise ValueError(f"unpaired or incomplete run {d}")
            manifest.append(dict(run=d.name, commit=config["git_commit"], seed=seed))
            aps = defaultdict(dict)
            for row in read_csv(d / "per_class.csv"):
                k = (row["method"], row["threshold_rule"], float(row["obj_alpha"]), int(row["task"]))
                aps[k][row["class"]] = float(row["ap50"])
            rows = rows_of(d)
            if design == EXPLORER:
                check_explorer(name, config["config"], current[0], rows)
            expected = {"linear": 24, "simple": 16, "ref": 8, "knn": 8, "rules": 12}.get(name, 4)
            if name in GROUP:
                expected = 8
                method = "linear_replay_matched" if name == "linear_replay" else name
                if {r["method"] for r in rows} != {method}:
                    raise ValueError(f"wrong method in {d}")
            if len(rows) != expected:
                raise ValueError(f"{d} expected {expected} rows")
            for r in rows:
                method, rule, alpha, t = r["method"], r["threshold_rule"], r["obj_alpha"], int(r["task"])
                if r["eval_images"] != len(set(current[1].split())) or r["seed"] != seed:
                    raise ValueError(f"bad coverage or seed in {d}")
                if name == "ref":
                    budgets[seed, t] = r["total_bytes"]
                if (
                    method == "linear_replay_matched"
                    and not r["total_bytes"] <= r["replay_budget"] == budgets[seed, t]
                ):
                    raise ValueError(f"incorrect replay limit {d}")

                def task_one(stage):
                    """Compare the same twenty original classes after every task."""
                    return stats.mean(aps[method, rule, alpha, stage][c] for c in C.VOC_CLASSES)

                r.update(
                    t1_map=task_one(t),
                    loss=task_one(1) - task_one(t),
                    unknown_per_image=r["unknown_detections"] / r["eval_images"],
                )
                key = (name, method, rule, alpha, t)
                groups[key].append(r)
    # Compute sample deviations within each ranking and threshold setting.
    table = []
    for (name, method, rule, alpha, t), rows in groups.items():
        if sorted(r["seed"] for r in rows) != list(range(design[name])):
            raise ValueError(f"missing or duplicate replicate in {name}")
        out = dict(experiment=name, method=method, rule=rule, alpha=alpha, task=t, seeds=len(rows))
        for k in FIELDS:
            values = [r[k] for r in rows if r.get(k) not in ("", None)]
            if values:
                if len(values) != len(rows) or not all(map(math.isfinite, values)):
                    raise ValueError(f"incomplete {k} in {name}")
                out[k] = stats.mean(values)
                if len(values) > 1:
                    out[k + "_sd"] = stats.stdev(values)
        table.append(out)
    if any({row["task"] for row in table if row["experiment"] == n} != {1, 2, 3, 4} for n in design):
        raise ValueError("incomplete study design")
    for row in table:
        row["experiment"] = GROUP.get(row["experiment"], row["experiment"])
    return table, manifest


def read_csv(path):
    """Keep text fields intact in companion CSVs."""
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    """Make one row per result cell and one cost summary per method."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--full-test",
        action="store_true",
        help="require the entire ORE list for both memories and six baselines",
    )
    mode.add_argument(
        "--explorer", action="store_true", help="full Explorer training, both memories and matched replay"
    )
    a = ap.parse_args()
    full_design = PARALLEL if a.full_test and latest(a.runs, "linear_joint", 0) else FULL_TEST
    design = EXPLORER if a.explorer else full_design if a.full_test else DESIGN
    table, manifest = aggregate(a.runs, design)
    if len(table) != (20 if a.explorer else 60 if a.full_test else 92):
        raise ValueError("unexpected number of result cells")
    out = a.runs / "tables"
    out.mkdir(exist_ok=True)
    # Preserve repeated test IDs exactly as listed by ORE.
    published = (Path(C.SPLITS) / "all_task_test.txt").read_text().split()
    ids = (a.runs / manifest[0]["run"] / "eval_images.txt").read_text().split()
    set_ids = set(ids)
    if ids != [i for i in published if i in set_ids]:
        raise ValueError("test IDs must retain published ordering and duplicates")
    coverage = [
        dict(
            published_unique=len(set(published)),
            published_lines=len(published),
            evaluated_unique=len(set_ids),
            evaluated_lines=len(ids),
            voc07=sum(C.image_source(i) == "voc07" for i in set_ids),
            coco=sum(C.image_source(i) == "coco" for i in set_ids),
        )
    ]
    if a.full_test or a.explorer:
        if ids != published:
            raise ValueError("Full test set required, including repeated IDs")
        write(out / "study.csv", table)
        write(out / "coverage.csv", coverage)
        write(out / "runs.csv", manifest)
        training = "Explorer" if a.explorer else "pilot"
        print(
            f"Full test / {training} training. {len(set_ids):,} images, {len(manifest)} runs. Results in {out}"
        )
        print(f"{'Task 4, alpha 0.5':<30} {'mAP50':>8} {'MB':>8} {'T1 loss':>9}")
        for r in table:
            if r["task"] == 4 and r["alpha"] == 0.5:
                print(
                    f"{r['method']:<30} {r['known_map50']:8.2f} {r['total_bytes'] / 1e6:8.3f} {r['loss']:9.2f}"
                )
        return
    # Only the local pilot bundles the independent class-cost study.
    run = latest(a.runs, "add_cost", 0)
    if not run:
        raise ValueError("missing seed-zero class cost run")
    cost = Path(run)
    manifest.append(
        dict(run=cost.name, seed=0, commit=json.loads((cost / "config.json").read_text())["git_commit"])
    )
    groups = defaultdict(list)
    for r in read_csv(cost / "metrics.csv"):
        groups[r["method"]].append(r)
    if len(groups) != 7:
        raise ValueError("expected class costs for the reference and six baselines")
    summary = []
    for m, rows in groups.items():
        if sorted(int(r["class"]) for r in rows) != list(range(20, 40)):
            raise ValueError(f"missing class costs for {m}")
        summary.append(
            dict(
                method=m,
                seconds=stats.median(float(r["seconds"]) for r in rows),
                bytes_added=stats.median(int(r["bytes_added"]) for r in rows),
            )
        )
    write(out / "study.csv", table)
    write(out / "coverage.csv", coverage)
    write(out / "runs.csv", manifest)
    write(out / "cost.csv", summary)
    print(len(manifest), "runs,", len(table), "cells in", out)


if __name__ == "__main__":
    main()
