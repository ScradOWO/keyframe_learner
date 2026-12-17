"""Label-noise sweep: mean and spread over seeds, built straight from metrics.csv files (no number is typed by hand).

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    python experiments/summarize_noise.py RESULTS_DIR [--out noise.md]

Reads the run folders written by scripts/slurm/noise_sweep.sh, named <time>_noise_<kf|base>_<clean|KIND_pPP>_s<seed>
(the newest folder wins when a name repeats). For each (method, task) the objectness weight is the one with the best
calibration known mAP, as in the runs, and the table cell is the mean +- sample standard deviation over seeds at the last
task that every run reached. The clean column is shared by all noise kinds. Each table names the run folders it used.
"""

import argparse
import glob
import math
import os
import re
from collections import defaultdict

from pick_config import best_alpha, rows_of

NAME = re.compile(r"^\d{8}-\d{6}_noise_(kf|base)_(clean|(uniform|nearest|missing)_p(\d+))_s(\d+)$")

METRICS = [
    ("known_map50", "Known mAP50 (all classes seen so far)"),
    ("prev_map50", "Previously-known mAP50 (forgetting; tasks 2 and later)"),
    ("u_recall", "U-Recall"),
    ("gt_acc_seen", "Closed-set accuracy on ground-truth test boxes, seen classes (%)"),
    ("bytes", "Stored bytes"),
    ("n_keyframes", "Keyframes (keyframe memory only)"),
]


def find_runs(results):
    """{(kind, rate, seed): [(group, folder)]} of the sweep folders, newest per (group, kind, rate, seed); clean is kind 'clean'."""
    newest = {}
    for d in sorted(glob.glob(os.path.join(results, "*_noise_*"))):
        m = NAME.match(os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, "metrics.csv")):
            continue
        group, cond, kind, rate, seed = m.groups()
        key = (group, kind or "clean", int(rate) if rate else 0, int(seed))
        newest[key] = d
    return newest


def collect(newest):
    """{(kind, rate): {method: {metric: [value per seed]}}} and the task each cell was read at, plus the folders used."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    last_task, used = {}, defaultdict(list)
    for (group, kind, rate, seed), d in sorted(newest.items()):
        best = best_alpha(rows_of(d))
        for (method, task), r in best.items():
            last_task[(group, kind, rate, seed, method)] = max(
                task, last_task.get((group, kind, rate, seed, method), 0)
            )
        for (method, task), r in best.items():
            if task != last_task[(group, kind, rate, seed, method)]:
                continue
            for metric, _ in METRICS:
                v = r.get(metric)
                if isinstance(v, float) and not math.isnan(v):
                    out[(kind, rate)][method][metric].append(v)
        used[(kind, rate)].append(os.path.basename(d))
    return out, used


def mean_sd(vals):
    """'mean +- sd (n)' with the sample standard deviation; just the mean and n=1 for a single seed."""
    if not vals:
        return ""
    n = len(vals)
    mu = sum(vals) / n
    big = abs(mu) >= 1e4
    f = (lambda v: f"{v / 1e6:.2f} MB") if big else (lambda v: f"{v:.2f}")
    if n == 1:
        return f"{f(mu)} (n=1)"
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))
    return f"{f(mu)} ± {f(sd) if not big else f'{sd / 1e6:.2f}'} (n={n})"


def tables(data, used):
    """Markdown: one block per metric, rows = (noise kind, method), columns = noise share."""
    kinds = sorted({k for k, _ in data if k != "clean"})
    rates = sorted({r for k, r in data if k != "clean"})
    parts = []
    for metric, title in METRICS:
        header = ["noise kind", "method", "clean"] + [f"{r}%" for r in rates]
        rows = []
        for kind in kinds:
            methods = sorted({m for key in data if key[0] in (kind, "clean") for m in data[key]})
            for m in methods:
                cells = [mean_sd(data.get(("clean", 0), {}).get(m, {}).get(metric, []))]
                cells += [mean_sd(data.get((kind, r), {}).get(m, {}).get(metric, [])) for r in rates]
                if any(cells):
                    rows.append([kind, m] + cells)
        if not rows:
            continue
        parts += [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        parts += ["| " + " | ".join(r) + " |" for r in rows] + [""]
    parts += ["Runs used:", ""]
    parts += [f"- {k[0]} {k[1]}%: " + ", ".join(v) for k, v in sorted(used.items())]
    return "\n".join(parts)


def main():
    """Summarize the latest matching runs and optionally write the Markdown table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    newest = find_runs(a.results)
    if not newest:
        raise SystemExit(f"no noise_* run folders with a metrics.csv in {a.results}")
    data, used = collect(newest)
    text = "# Label-noise sweep\n\n" + tables(data, used) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
