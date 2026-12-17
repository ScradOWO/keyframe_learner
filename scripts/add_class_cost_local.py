"""Cost of adding one class on the local COCO crops: bytes each method stores for every class it learns.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    python scripts/add_class_cost_local.py FEATS_DIR [--out cost.csv] [--nohard] [--part]

Run `coco-inc` on FEATS_DIR first: it writes memory_inc1..4.bin, the memory after each of the four tasks.
The memory's cost of a class is the floats of that class's keyframes (anchor, directions, variances, constants), 2 bytes each
as in scripts/cil_baselines.py. Its old classes must not change when a task is added (the frozen-keyframe rule), and the
script checks that on the exports. The baselines' cost is worked out from how each stores a class, with the training rows
(calibration images left out, as in cil_baselines.py) counted from the tsv files:
  NCM, SLDA   one D-vector mean per class (SLDA's shared covariance is a fixed cost, not charged to a class)
  linear head D weights and a bias per class
  1-NN        every training crop of the class, D numbers each
Replay is not listed: it holds a fixed budget however many classes it learns.
"""

import argparse
import csv
import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import memory_format as MF  # noqa: E402
import noise_feats as NF  # noqa: E402

BG, TASK_SIZE, BYTES = 80, 20, 2  # background label; classes per task; bytes per stored number (f16)


def floats_by_label(path):
    """Count the numbers a memory export stores for each label.

    A keyframe stores dim * (1 + r) + r + 3 numbers (anchor, r directions, r variances and three scalars).

    Args:
        path: a memory_inc*.bin file.

    Returns:
        (dim, {label: (keyframes, stored floats)}).
    """
    with open(path, "rb") as f:
        dim, patches = MF.read_patches(f.read())
    out = {}
    for label, _, _, _, _, lam, _ in patches:
        n, floats = out.get(label, (0, 0))
        r = len(lam)
        out[label] = (n + 1, floats + dim * (1 + r) + r + 3)
    return dim, out


def class_counts(feats, hard=True, part=False):
    """Count the training rows of each class that cil_baselines.py learns from (calibration images left out).

    Args:
        feats: feature folder.
        hard: bool, include train_pos and train_hneg (False for `nohard`).
        part: bool, include train_part.

    Returns:
        dict {label: row count}.
    """
    names = ["train_gt", "train_pos", "train_bg", "train_hneg"] if hard else ["train_gt", "train_bg"]
    names += ["train_part"] if part else []
    counts = {}
    for name in names:
        path = os.path.join(feats, name + ".tsv")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            ids, _, labels = NF.fields(f.read().splitlines())
        for i, c in zip(ids, labels):
            if int(i) % 10 != 1:
                counts[int(c)] = counts.get(int(c), 0) + 1
    return counts


def cost_table(feats, hard=True, part=False):
    """Work out what each class costs in storage, in the memory and in the baselines, from the exports after each task.

    Args:
        feats: feature folder holding memory_inc1..4.bin and the training splits.
        hard: bool, whether the run read the hard splits.
        part: bool, whether the run read train_part.

    Returns:
        (rows, summary). rows: one dict per class (task, class, keyframes, memory_bytes, ncm_bytes, slda_bytes, linear_bytes,
        knn_bytes, train_rows). summary: one dict per task (classes_added, memory_total_bytes, memory_increase_bytes,
        old_classes_unchanged).
    """
    counts, rows, summary, prev = class_counts(feats, hard, part), [], [], None
    for t in range(1, 5):
        path = os.path.join(feats, f"memory_inc{t}.bin")
        if not os.path.exists(path):
            break
        dim, now = floats_by_label(path)
        classes = [c for c in range(TASK_SIZE * (t - 1), TASK_SIZE * t) if c in now]
        unchanged = prev is None or all(now.get(c) == v for c, v in prev.items())
        for c in classes + ([BG] if t == 1 and BG in now else []):
            kf, floats = now[c]
            rows.append(
                {
                    "task": t,
                    "class": c if c != BG else "background",
                    "keyframes": kf,
                    "memory_bytes": floats * BYTES,
                    "ncm_bytes": dim * BYTES,
                    "slda_bytes": dim * BYTES,
                    "linear_bytes": (dim + 1) * BYTES,
                    "knn_bytes": counts.get(c, 0) * dim * BYTES,
                    "train_rows": counts.get(c, 0),
                }
            )
        total = sum(f for _, f in now.values()) * BYTES
        summary.append(
            {
                "task": t,
                "classes_added": len(classes),
                "memory_total_bytes": total,
                "memory_increase_bytes": total - (sum(f for _, f in prev.values()) * BYTES if prev else 0),
                "old_classes_unchanged": unchanged,
            }
        )
        prev = now
    return rows, summary


def mean(rows, key):
    """Average one field over a list of dicts.

    Args:
        rows: list of dicts.
        key: the field to average.

    Returns:
        float mean, or 0.0 for an empty list.
    """
    v = [r[key] for r in rows]
    return sum(v) / len(v) if v else 0.0


def main():
    """Command-line entry point: print the per-task cost table and optionally write one CSV row per class.

    Args:
        None (reads sys.argv: FEATS [--out CSV] [--nohard] [--part]).

    Returns:
        None. Exits with a message if there are no memory_inc*.bin files.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("feats")
    ap.add_argument("--out", default=None, help="CSV with one row per class")
    ap.add_argument("--nohard", action="store_true", help="the run was given `nohard`")
    ap.add_argument("--part", action="store_true", help="the run was given `part`")
    a = ap.parse_args()
    rows, summary = cost_table(a.feats, hard=not a.nohard, part=a.part)
    if not rows:
        raise SystemExit(f"no memory_inc*.bin in {a.feats}; run `coco-inc` first")
    print(
        "task | classes | memory total | increase | old classes unchanged | per class (bytes): memory / NCM / linear / 1-NN"
    )
    for s in summary:
        r = [x for x in rows if x["task"] == s["task"] and x["class"] != "background"]
        print(
            f"{s['task']:>4} | {s['classes_added']:>7} | {s['memory_total_bytes']:>12,} | {s['memory_increase_bytes']:>8,} | "
            f"{str(s['old_classes_unchanged']):<21} | {mean(r, 'memory_bytes'):>9,.0f} / {mean(r, 'ncm_bytes'):,.0f} / "
            f"{mean(r, 'linear_bytes'):,.0f} / {mean(r, 'knn_bytes'):,.0f}"
        )
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.out} ({len(rows)} classes)")


if __name__ == "__main__":
    main()
