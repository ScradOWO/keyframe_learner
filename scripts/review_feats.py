"""Simulated human review of the label screen's most suspicious rows: a copy of a noisy feature folder in which the top-N flagged rows get their true label.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-15
CS 7170 Advanced Perception

    python scripts/review_feats.py CLEAN_FEATS NOISY_FEATS DST_FEATS --top 2500

NOISY_FEATS is a noise_feats.py copy (uniform or nearest) on which `coco-inc screen=audit` has written screen_flags.tsv.
The N rows that saved the most bits are shown to a reviewer who knows the truth: a wrong label becomes the clean label, a right label
stays. Everything else is left as it was. N is the labelling budget, so accuracy against N is the price of better labels. The memory is
then run on DST_FEATS without any screen (KF_FEATS=DST cargo run --manifest-path local_coco/Cargo.toml --release --locked --offline).
Only train_gt and train_pos can change (background and hard-negative rows are never flagged). DST gets review.json (N, rows reviewed,
labels fixed); every other file is a symlink to NOISY_FEATS.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_feats as NF  # noqa: E402
import screen_report as SR  # noqa: E402

CARRY_NOT = (
    "memory",
    "ow_calibration",
    "label_noise",
    "screen_flags",
    "review",
)  # name prefixes that are not carried over


def learned_rows(noisy, hard=True, part=False):
    """Locate every row the Rust run learns, in its order.

    Args:
        noisy: feature folder whose tsv files are read.
        hard: bool, whether the run read train_pos and train_hneg (False for `nohard`).
        part: bool, whether the run read train_part.

    Returns:
        list of (split name, line number in that split's tsv), one per learned row (calibration images left out).
    """
    names = (
        ["train_gt", "train_bg"]
        + (["train_pos", "train_hneg"] if hard else [])
        + (["train_part"] if part else [])
    )
    out = []
    for name in names:
        path = os.path.join(noisy, name + ".tsv")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            ids = NF.fields(f.read().splitlines())[0]
        out += [(name, i) for i, im in enumerate(ids) if int(im) % 10 != 1]
    return out


def review_copy(clean, noisy, dst, top_n, hard=True, part=False, flags=None):
    """Build DST: the top-N flagged rows of NOISY get their true label, the rest stay as they are.

    Args:
        clean: folder with the original labels.
        noisy: folder with the noisy labels and an audit screen_flags.tsv.
        dst: destination folder (must be empty or new).
        top_n: int, rows reviewed; rows are ranked by saved bits, flagged ones only (saved bits above 0).
        hard: bool, whether the audit run read the hard splits.
        part: bool, whether the audit run read train_part.
        flags: optional path of the flag log (default NOISY/screen_flags.tsv).

    Returns:
        dict: top_n, reviewed (rows shown), fixed (wrong labels corrected), wrong_checked (wrong labels among rows the screen compared), flagged.
    """
    y_clean, y_noisy, _ = SR.train_rows(clean, noisy, hard, part)
    where = learned_rows(noisy, hard, part)
    fl = SR.read_flags(flags or os.path.join(noisy, "screen_flags.tsv"))
    rows, saved = fl["row"], fl["saved_bits"]
    cand = np.flatnonzero(saved > 0)
    chosen = rows[cand[np.argsort(-saved[cand], kind="stable")][:top_n]]
    wrong = y_clean != y_noisy
    fix = chosen[wrong[chosen]]
    NF.prepare_dst(noisy, dst)
    changed = {}
    for r in fix:
        name, line = where[r]
        changed.setdefault(name, {})[line] = int(y_clean[r])
    for name, edits in changed.items():
        X, lines = NF.read_split(noisy, name)
        for line, lab in edits.items():
            lines[line] = NF.with_label(lines[line], lab)
        NF.write_split(dst, name, X, lines)
    for name in sorted(os.listdir(noisy)):
        base = name.split(".")[0]
        if base in changed or name.startswith(CARRY_NOT) or name.startswith("."):
            continue
        os.symlink(os.path.abspath(os.path.join(noisy, name)), os.path.join(dst, name))
    info = {
        "top_n": top_n,
        "reviewed": int(len(chosen)),
        "fixed": int(len(fix)),
        "wrong_checked": int(wrong[rows].sum()),
        "flagged": int(len(cand)),
    }
    with open(os.path.join(dst, "review.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def main():
    """Command-line entry point: build the reviewed copy and print what the review fixed.

    Args:
        None (reads sys.argv: CLEAN NOISY DST --top N [--nohard] [--part]).

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clean")
    ap.add_argument("noisy")
    ap.add_argument("dst")
    ap.add_argument(
        "--top",
        type=int,
        required=True,
        help="rows reviewed (the most suspicious first); a huge number reviews every flagged row",
    )
    ap.add_argument("--nohard", action="store_true")
    ap.add_argument("--part", action="store_true")
    a = ap.parse_args()
    s = review_copy(a.clean, a.noisy, a.dst, a.top, hard=not a.nohard, part=a.part)
    print(
        f"reviewed {s['reviewed']} of {s['flagged']} flagged rows, fixed {s['fixed']} of {s['wrong_checked']} wrong labels the screen could check -> {a.dst}"
    )


if __name__ == "__main__":
    main()
