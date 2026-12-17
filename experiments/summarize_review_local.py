"""Accuracy against labelling budget: summarize the runs of scripts/review_local_sweep.sh.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-15
CS 7170 Advanced Perception

    python experiments/summarize_review_local.py OUT_DIR --base SWEEP_DIR --kind nearest --rate 20 --out review_local.md

OUT_DIR holds review_<kind>_p<rate>_n<N>_s<seed>.txt (+ .json); SWEEP_DIR holds the unreviewed runs (<kind>_p<rate>_s<seed>.txt and clean_s0.txt).
"""

import argparse
import glob
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_noise_local import mean_sd, parse_table  # noqa: E402

M = "keyframe memory"


def memory_row(path):
    """Read the keyframe memory's row from one results table.

    Args:
        path: a cil_baselines.py results .txt file.

    Returns:
        dict of the memory's columns, or None if the file holds no table.
    """
    with open(path) as f:
        return parse_table(f.read()).get(M)


def collect(out_dir, base, kind, rate):
    """Gather the memory's accuracy for every labelling budget.

    Args:
        out_dir: folder with the review runs.
        base: folder with the unreviewed runs and clean_s0.txt.
        kind: noise kind.
        rate: noise percentage.

    Returns:
        (runs, clean). runs: {N: list of (memory row, review.json dict or None)}, N = 0 for no review; clean: the clean-label memory row.
    """
    runs = {
        0: [(memory_row(f), None) for f in sorted(glob.glob(os.path.join(base, f"{kind}_p{rate}_s?.txt")))]
    }
    for f in sorted(glob.glob(os.path.join(out_dir, f"review_{kind}_p{rate}_n*_s*.txt"))):
        m = re.search(r"_n(\d+)_s(\d+)\.txt$", f)
        row = memory_row(f)
        if row is None:
            continue
        info = None
        if os.path.exists(f[:-4] + ".json"):
            with open(f[:-4] + ".json") as log:
                info = json.load(log)
        runs.setdefault(int(m.group(1)), []).append((row, info))
    return runs, memory_row(os.path.join(base, "clean_s0.txt"))


def markdown(runs, clean, kind, rate):
    """Build the markdown table of accuracy against the number of rows reviewed.

    Args:
        runs: first value returned by `collect`.
        clean: second value returned by `collect`.
        kind: noise kind (for the title).
        rate: noise percentage (for the title).

    Returns:
        str, markdown text.
    """
    lines = [
        f"# Labelling budget against accuracy ({kind} noise {rate}%)",
        "",
        "| rows reviewed (top by saved bits) | wrong labels fixed | task 1 after T4 | all seen after T4 | points gained per 1,000 reviews |",
        "|---|---|---|---|---|",
    ]
    base = st.mean(r["t1_after_T4"] for r, _ in runs[0])
    for n in sorted(runs):
        rs = runs[n]
        infos = [i for _, i in rs if i]
        reviewed = st.mean(i["reviewed"] for i in infos) if infos else 0
        fixed = st.mean(i["fixed"] for i in infos) if infos else 0
        t1 = [r["t1_after_T4"] for r, _ in rs]
        gain = f"{(st.mean(t1) - base) / (reviewed / 1000):.2f}" if reviewed else ""
        lines.append(
            f"| {'0 (no review)' if n == 0 else f'{reviewed:,.0f}'} | {fixed:,.0f} | {mean_sd(t1)} | {mean_sd([r['all_after_T4'] for r, _ in rs])} | {gain} |"
        )
    if clean:
        lines.append(
            f"| all wrong labels fixed (clean labels) | | {clean['t1_after_T4']:.1f} (n=1) | {clean['all_after_T4']:.1f} (n=1) | |"
        )
    return "\n".join(lines) + "\n"


def main():
    """Command-line entry point: summarize a review sweep and print (and optionally save) the markdown.

    Args:
        None (reads sys.argv: OUT_DIR --base DIR [--kind K] [--rate R] [--out FILE]).

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--base", required=True)
    ap.add_argument("--kind", default="nearest")
    ap.add_argument("--rate", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs, clean = collect(a.out_dir, a.base, a.kind, a.rate)
    text = markdown(runs, clean, a.kind, a.rate)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
