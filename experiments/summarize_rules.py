"""Tables comparing the unknown-threshold rules, built from the metrics.csv files of runs made with --rules.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-30
CS 7170 Advanced Perception

    python experiments/summarize_rules.py RUN_DIR [RUN_DIR ...] [--out rules.md]

For each (method, task, rule) the objectness weight is the one with the best calibration known mAP, as everywhere else.
One table per task lists every method and rule with its test metrics and three calibration-only columns:
- fold BA: balanced accuracy of known kept and hidden flagged on the fold copies (a proxy for unknown detection that
  reads no future-class labels; optimistic for the held-out cuts, whose share was chosen on those same folds)
- fold kept and fold flagged: its two halves
A last table averages over tasks 1 to 3, the tasks that have unknowns.
"""

import argparse
import os
from collections import defaultdict

from pick_config import rows_of
from summarize import table


def best_alpha_rules(rows):
    """{(method, task, rule): row with the highest cal_known_map50} over the alphas."""
    best = {}
    for r in rows:
        key = (r["method"], int(r["task"]), r.get("threshold_rule") or "share")
        if key in best and "cal_known_map50" not in r:
            raise ValueError("report fixed ranking weights separately with local_tables.py")
        if key not in best or r["cal_known_map50"] > best[key]["cal_known_map50"]:
            best[key] = r
    return best


def main():
    """Compare threshold rules using the selected ranking weights."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cells = {}
    for d in a.runs:
        for (method, task, rule), row in best_alpha_rules(rows_of(d)).items():
            # Preserve run identity even when method names omit q, seed or other settings.
            cells[(os.path.basename(os.path.normpath(d)), method, task, rule)] = row
    parts = [
        "# Unknown-threshold rules",
        "",
        "Runs: " + ", ".join(os.path.basename(d.rstrip("/")) for d in a.runs),
        "",
    ]
    head = [
        "run",
        "method",
        "rule",
        "accept",
        "known mAP",
        "prev mAP",
        "curr mAP",
        "U-Recall",
        "WI",
        "A-OSE",
        "fold BA",
        "fold kept",
        "fold flagged",
        "rule bytes",
    ]
    # section: one table per task
    for t in sorted({k[2] for k in cells}):
        rows = [
            (
                run,
                m,
                rule,
                r["accept"],
                r["known_map50"],
                r["prev_map50"],
                r["curr_map50"],
                r["u_recall"],
                r["wi"],
                r["a_ose"],
                r.get("cal_fold_ba"),
                r.get("cal_fold_kept"),
                r.get("cal_fold_flagged"),
                r.get("rule_bytes"),
            )
            for (run, m, tt, rule), r in sorted(cells.items())
            if tt == t
        ]
        parts += [f"## Task {t}", "", table(head, rows), ""]
    # section: means over tasks 1 to 3 (the tasks with unknowns)
    acc = defaultdict(lambda: defaultdict(list))
    for (run, m, t, rule), r in cells.items():
        if t <= 3:
            for k in ("known_map50", "curr_map50", "u_recall", "wi", "a_ose", "cal_fold_ba"):
                if r.get(k) not in (None, ""):
                    acc[(run, m, rule)][k].append(r[k])
    rows = [
        (run, m, rule)
        + tuple(
            sum(v[k]) / len(v[k]) if v[k] else None
            for k in ("known_map50", "curr_map50", "u_recall", "wi", "a_ose", "cal_fold_ba")
        )
        for (run, m, rule), v in sorted(acc.items())
    ]
    parts += [
        "## Mean over tasks 1 to 3",
        "",
        table(["run", "method", "rule", "known mAP", "curr mAP", "U-Recall", "WI", "A-OSE", "fold BA"], rows),
        "",
    ]
    text = "\n".join(parts)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
