"""Unknown -> labeled on the local COCO crops: how much does learning from cluster labels cost against ground truth?

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    python experiments/summarize_promote_local.py OUT_DIR [--out promote_local.md]

OUT_DIR is the output folder of scripts/promote_local_sweep.sh: clean_s0.txt and promote_k<K>_b<B>_s<SEED>.txt (the printed
tables of cil_baselines.py), and feats/<run>/promotion.json (what the simulated teacher got right). Tasks 2-4 of a promoted
run are learned from cluster names; the clean run uses ground truth. Mean +- sample sd over seeds.
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_noise_local import TABLES, mean_sd, parse_table  # noqa: E402

FILE = re.compile(r"^(clean|promote_k(\d+)_b(\d+))_s(\d+)\.txt$")
KEEP = ("t1_after_T4", "all_after_T4", "objects81", "mb")


def label(key):
    """Name a column of the promotion tables.

    Args:
        key: ("clean", 0) for the ground-truth run, otherwise (k, budget).

    Returns:
        "ground truth" or "k=20, budget 5" (budget 0 reads "all").
    """
    return "ground truth" if key == ("clean", 0) else f"k={key[0]}, budget {key[1] or 'all'}"


def collect(out_dir):
    """Gather the promotion results in a folder.

    Args:
        out_dir: folder with clean_sN.txt and promote_kK_bB_sN.txt files (and feats/<name>/promotion.json beside them).

    Returns:
        (data, teacher, files). data: {key: {method: {column: [value per seed]}}}; teacher: {key: [promotion.json per seed]};
        files: {key: [file names used]}; key is ("clean", 0) or (k, budget).
    """
    data, teacher, files = (
        defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        defaultdict(list),
        defaultdict(list),
    )
    for path in sorted(glob.glob(os.path.join(out_dir, "*.txt"))):
        m = FILE.match(os.path.basename(path))
        if not m:
            continue
        key = ("clean", 0) if m.group(1) == "clean" else (int(m.group(2)), int(m.group(3)))
        with open(path) as f:
            table = parse_table(f.read())
        for method, cols in table.items():
            for c, v in cols.items():
                data[key][method][c].append(v)
        if table:
            files[key].append(os.path.basename(path))
        pj = os.path.join(out_dir, "feats", os.path.basename(path)[:-4], "promotion.json")
        if key != ("clean", 0) and os.path.exists(pj):
            with open(pj) as f:
                teacher[key].append(json.load(f))
    return data, teacher, files


def tables(data, teacher, files):
    """Build the markdown: how well the simulated teacher named the clusters, then one table per metric.

    Args:
        data: first value returned by `collect`.
        teacher: second value returned by `collect`.
        files: third value returned by `collect`.

    Returns:
        str, markdown text ending with the list of files used.
    """
    keys = sorted(k for k in data if k != ("clean", 0))
    cols = [("clean", 0)] + keys
    parts = []
    if teacher:
        parts += [
            "## What the simulated teacher got right",
            "",
            "| clusters / budget | boxes named right | purity (mean over tasks) | classes recovered (mean per task) | boxes left unlabeled |",
            "|---|---|---|---|---|",
        ]
        for k in keys:
            runs = teacher.get(k, [])
            if not runs:
                continue
            acc = [r["label_accuracy"] for r in runs if r["label_accuracy"] is not None]
            tasks = [t for r in runs for t in r["per_task"] if "purity" in t]
            if not tasks:
                continue
            # Average tasks within a run before estimating the spread across seeds.
            purity = []
            for run in runs:
                values = [t["purity"] for t in run["per_task"] if "purity" in t]
                if values:
                    purity.append(100 * sum(values) / len(values))
            parts.append(
                f"| {label(k)} | {mean_sd([100 * a for a in acc])}% | {mean_sd(purity)}% | "
                f"{sum(t['classes_recovered'] for t in tasks) / len(tasks):.1f} of {tasks[0]['classes']} | "
                f"{mean_sd([float(r['gt_dropped']) for r in runs])} |"
            )
        parts.append("")
    for col, title in TABLES:
        if col not in KEEP:
            continue
        rows = []
        for m in sorted({m for k in data for m in data[k]}):
            cells = [mean_sd(data.get(k, {}).get(m, {}).get(col, [])) for k in cols]
            if any(cells):
                rows.append("| " + " | ".join([m] + cells) + " |")
        if rows:
            header = ["method"] + [label(k) for k in cols]
            parts += (
                [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                + rows
                + [""]
            )
    parts += ["Files used:", ""] + [
        f"- {label(k)}: " + ", ".join(v)
        for k, v in sorted(files.items(), key=lambda kv: (kv[0] != ("clean", 0), str(kv[0])))
    ]
    return "\n".join(parts)


def main():
    """Command-line entry point: summarize a promotion sweep folder and print (and optionally save) the markdown.

    Args:
        None (reads sys.argv: OUT_DIR [--out FILE]).

    Returns:
        None. Exits with a message if no tables are found.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data, teacher, files = collect(a.out_dir)
    if not data:
        raise SystemExit(f"no clean_s*.txt / promote_k*_b*_s*.txt tables in {a.out_dir}")
    text = (
        "# Unknown -> labeled: cluster-named labels against ground truth\n\n"
        + tables(data, teacher, files)
        + "\n"
    )
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
