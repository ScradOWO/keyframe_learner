"""Markdown tables of the keyframe-memory study, built straight from metrics.csv files (no number is typed by hand).

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-29
CS 7170 Advanced Perception

    python experiments/summarize.py RESULTS_DIR --scorer geom [--out summary.md]

For each run and each (method, task), the objectness weight alpha is the one with the best calibration known mAP, the same
rule the runs use. Run folders are found by name: pilot_* (VOC check, task 1), full_rank_* / full_kf_* / full_base_heldout_*
(4 tasks), abl_kf_* (ablations). The newest folder wins when a name repeats. Every table names the run folders it came from.
"""

import argparse
import csv
import glob
import os
import re

from pick_config import best_alpha, rows_of

TAG = {"geom": "geom", "geom+feat": "geomfeat"}


def latest(results, name, seed=None):
    """Require an explicit seed when the directory contains multiple replicates."""
    hits = sorted(
        d
        for d in glob.glob(os.path.join(results, f"*_{name}_s*"))
        if os.path.exists(os.path.join(d, "metrics.csv"))
        and re.fullmatch(rf"\d{{8}}-\d{{6}}_{re.escape(name)}_s\d+", os.path.basename(d))
    )
    if seed is not None:
        hits = [d for d in hits if d.endswith(f"_s{seed}")]
    elif len({d.rsplit("_s", 1)[1] for d in hits}) > 1:
        raise ValueError(f"{name} has multiple seeds. Select --seed explicitly.")
    return hits[-1] if hits else None


def fmt(v, nd=2):
    """Number for a table cell; blank when missing."""
    if v is None or v == "" or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, float):
        if abs(v) >= 1e5:
            return f"{v / 1e6:.2f} MB"
        if v.is_integer():
            return str(int(v))
        if abs(v) < 0.1:
            return f"{v:.4f}"
        return f"{v:.{nd}f}"
    return str(v)


def table(header, rows):
    """Markdown table."""
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cells(run_dirs, tasks=None):
    """(run, method, task) -> row at the calibration-chosen alpha, over several runs."""
    out = {}
    for d in run_dirs:
        if not d:
            continue
        for (m, t), r in best_alpha(rows_of(d)).items():
            if tasks is None or t in tasks:
                out[(os.path.basename(d), m, t)] = r
    return out


def main():
    """Collect matched baseline and memory runs into benchmark tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--scorer", default="geom", choices=("geom", "geom+feat"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R, tag = a.results, TAG[a.scorer]

    def selected(name):
        """Resolve only the requested replicate."""
        return latest(R, name, a.seed)

    parts = [f"# Keyframe memory study (objectness scorer: {a.scorer})", ""]

    # section: VOC check, task 1 on VOC 2007 test images, rules a and b
    voc = [
        selected(n)
        for n in (
            f"pilot_kf_K256_r16_dl_{tag}",
            f"pilot_ref_{tag}",
            f"pilot_kf_heldout_{tag}",
            f"pilot_ref_heldout_{tag}",
        )
    ]
    c = cells(voc, {1})
    rows = [
        (
            r["method"],
            r["threshold_rule"] if "threshold_rule" in r else "share",
            r["accept"],
            r["obj_alpha"],
            r["known_map50"],
            r["cal_known_map50"],
            r.get("cal_gt_acc_seen"),
            r["gt_acc_seen"],
            r.get("total_bytes", r["bytes"]),
            r.get("total_bytes_with_deltas", r.get("bytes_with_deltas")),
        )
        for r in c.values()
    ]
    rows.sort(key=lambda x: (str(x[1]), str(x[0])))
    parts += [
        "## VOC check (task 1, VOC 2007 test images)",
        "",
        table(
            [
                "method",
                "threshold rule",
                "accept",
                "alpha",
                "known mAP (test)",
                "known mAP (cal)",
                "GT acc (cal)",
                "GT acc (test)",
                "bytes",
                "bytes with deltas",
            ],
            rows,
        ),
        "",
        "Runs: " + ", ".join(os.path.basename(d) for d in voc if d),
        "",
    ]

    # section: full M-OWODB, memory vs baselines per task, rule a and rule b
    full = [
        selected(n)
        for n in (
            f"full_kf_{tag}",
            f"full_rank_{'gf' if tag == 'geomfeat' else 'geom'}",
            f"full_kf_heldout_{tag}",
            f"full_base_heldout_{tag}",
        )
    ]
    c = cells(full)
    rows = [
        (
            r["method"],
            r.get("threshold_rule") or "share",
            int(r["task"]),
            r["accept"],
            r["known_map50"],
            r["prev_map50"],
            r["curr_map50"],
            r["u_recall"],
            r["a_ose"],
            r["wi"],
            r["gt_acc_task1"],
            r.get("total_bytes", r["bytes"]),
            r.get("total_bytes_with_deltas", r.get("bytes_with_deltas")),
        )
        for r in c.values()
    ]
    rows.sort(key=lambda x: (str(x[1]), str(x[0]), x[2]))
    coverage = sorted({f"{int(r['eval_images'])}/{int(r['list_images'])}" for r in c.values()})
    parts += [
        "## M-OWODB results",
        "",
        "Evaluated / listed images: " + (", ".join(coverage) or "no runs"),
        "",
        table(
            [
                "method",
                "threshold rule",
                "task",
                "accept",
                "known mAP",
                "prev mAP",
                "curr mAP",
                "U-Recall",
                "A-OSE",
                "WI",
                "task-1 GT acc",
                "bytes",
                "bytes with deltas",
            ],
            rows,
        ),
        "",
        "Runs: " + ", ".join(os.path.basename(d) for d in full if d),
        "",
    ]

    # section: ablations of the memory, all at the calibration-chosen alpha
    names = [f"full_kf_{tag}"] + [
        f"abl_kf_{x}_{tag}" for x in ("K32", "K64", "one", "accept0.80", "accept0.90", "accept0.99")
    ]
    abl = [selected(n) for n in names]
    c = cells(abl)
    rows = [
        (
            k[0].split("_", 1)[1].rsplit("_s", 1)[0],
            r["method"],
            int(r["task"]),
            r["accept"],
            r.get("n_keyframes"),
            r["known_map50"],
            r["u_recall"],
            r["wi"],
            r["a_ose"],
            r["gt_acc_task1"],
            r.get("total_bytes", r["bytes"]),
            r.get("total_bytes_with_deltas", r.get("bytes_with_deltas")),
            r["learn_sec"],
        )
        for k, r in c.items()
    ]
    rows.sort(key=lambda x: (x[0], x[2]))
    parts += [
        "## Ablations",
        "",
        table(
            [
                "run",
                "method",
                "task",
                "accept",
                "keyframes",
                "known mAP",
                "U-Recall",
                "WI",
                "A-OSE",
                "task-1 GT acc",
                "bytes",
                "bytes with deltas",
                "learn s",
            ],
            rows,
        ),
        "",
    ]
    # section: published M-OWODB numbers beside the memory's (rule a), copied from eval/published, nothing estimated
    pub = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "eval", "published", "m_owodb_published.csv"
    )
    cols = ("u_recall", "wi", "a_ose", "map_previous", "map_current", "map_both")
    vals = {}
    with open(pub) as f:
        for r in csv.DictReader(f):
            vals.setdefault((r["method"], int(r["task"].lstrip("T"))), {})[r["metric"]] = float(r["value"])
    rows = [(m, t) + tuple(v.get(c) for c in cols) for (m, t), v in sorted(vals.items())]
    ours = cells([selected(f"full_kf_{tag}")])
    # WI, A-OSE and U-Recall are undefined at task 4 (no unknowns left), so those cells stay blank as in the papers
    rows += [
        ("ours: " + r["method"], int(r["task"]))
        + tuple(None if int(r["task"]) == 4 else r[c] for c in ("u_recall", "wi", "a_ose"))
        + (r["prev_map50"], r["curr_map50"], r["known_map50"])
        for r in sorted(ours.values(), key=lambda r: int(r["task"]))
    ]
    parts += [
        "## Published M-OWODB results",
        "",
        "Copied from the papers listed in eval/published/CITATIONS.md. Those systems train detectors with their own "
        "backbones and proposals, so the gaps do not isolate the memory.",
        "",
        table(["method", "task", "U-Recall", "WI", "A-OSE", "prev mAP", "curr mAP", "known mAP"], rows),
        "",
    ]
    text = "\n".join(parts)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
