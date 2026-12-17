"""How well did the learn-time label screen find the mislabelled rows? Precision and recall against the noise injector's truth.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    python scripts/screen_report.py CLEAN_FEATS NOISY_FEATS [--nohard] [--part] [--out screen.md]

NOISY_FEATS is a copy made by scripts/noise_feats.py (`uniform` or `nearest`; `missing` changes the row order, so it has no
mislabels to find) on which `coco-inc screen=audit` has written screen_flags.tsv. An audit run learns every row as
labelled, so the memory the screen consults never depends on the screen's own verdicts, and one run scores every margin.

A row is truly mislabelled when its label in NOISY_FEATS differs from CLEAN_FEATS. The Rust run numbers the rows it learns in
the order it reads them: train_gt, train_bg, train_pos, train_hneg (and train_part), calibration images (id % 10 == 1) left
out. `--nohard` and `--part` must match the flags the run was given.
Rows are only compared once their claimed label holds `warm` rows (screen_flags.tsv lists exactly those), so some mislabelled
rows are never checked; recall is reported both among the checked rows and over all mislabelled rows.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_feats as NF  # noqa: E402


def train_rows(clean, noisy, hard=True, part=False):
    """List the labels of every row the Rust run learns, in its order.

    The order is train_gt, train_bg, then train_pos and train_hneg (unless hard=False), then train_part (if part=True),
    with calibration images (id % 10 == 1) left out.

    Args:
        clean: folder with the original labels.
        noisy: folder made by noise_feats.py (a relabelling kind; same row count as clean).
        hard: bool, whether the run read the hard splits (False when it was given `nohard`).
        part: bool, whether the run read train_part (True when it was given `part`).

    Returns:
        (clean_labels, noisy_labels, split_names): two int arrays and a string array, one entry per learned row.
    """
    names = (
        ["train_gt", "train_bg"]
        + (["train_pos", "train_hneg"] if hard else [])
        + (["train_part"] if part else [])
    )
    out_c, out_n, out_s = [], [], []
    for name in names:
        if not os.path.exists(os.path.join(noisy, name + ".tsv")):
            continue
        with open(os.path.join(clean, name + ".tsv")) as f:
            lc = f.read().splitlines()
        with open(os.path.join(noisy, name + ".tsv")) as f:
            ln = f.read().splitlines()
        if len(lc) != len(ln):
            raise ValueError(
                f"{name}: {len(lc)} rows in the clean folder but {len(ln)} in the noisy one; the screen report needs "
                "a relabelling copy (uniform or nearest), not `missing`"
            )
        ids, _, yc = NF.fields(lc)
        yn = NF.fields(ln)[2]
        keep = np.array([int(i) % 10 != 1 for i in ids], bool)
        out_c.append(yc[keep])
        out_n.append(yn[keep])
        out_s += [name] * int(keep.sum())
    return np.concatenate(out_c), np.concatenate(out_n), np.array(out_s)


def read_flags(path):
    """Read screen_flags.tsv, the screen's log of every row it compared.

    Args:
        path: path of the file. Columns: row, claimed, other, saved_bits, flagged, plus own_bits and own_z in newer logs.

    Returns:
        dict with arrays "row", "claimed", "other", "saved_bits", "flagged" and "own_z" (None for an older log without it).
    """
    with open(path) as f:
        head = f.readline().split()
    data = np.loadtxt(path, delimiter="\t", skiprows=1, ndmin=2)
    if not data.size:
        data = np.zeros((0, len(head)))
    col = {h: data[:, i] for i, h in enumerate(head)}
    out = {
        "row": col["row"].astype(int),
        "claimed": col["claimed"].astype(int),
        "other": col["other"].astype(int),
        "saved_bits": col["saved_bits"],
        "flagged": col["flagged"].astype(bool),
    }
    out["own_z"] = col.get("own_z")
    return out


def score(flag, noisy_row, other, clean_label, n_noisy_total):
    """Count hits for one choice of flagged rows.

    Args:
        flag: bool array over the checked rows, True where the row is flagged.
        noisy_row: bool array over the checked rows, True where the label is truly wrong.
        other: int array, the label the screen suggests for each checked row.
        clean_label: int array, the true label of each checked row.
        n_noisy_total: int, truly mislabelled rows overall (checked or not).

    Returns:
        dict: flagged, true_positives, precision, recall_checked, recall_all and suggestion_right (None where undefined).
    """
    tp = int((flag & noisy_row).sum())
    n_flag, n_noisy_checked = int(flag.sum()), int(noisy_row.sum())
    return {
        "flagged": n_flag,
        "true_positives": tp,
        "precision": tp / n_flag if n_flag else None,
        "recall_checked": tp / n_noisy_checked if n_noisy_checked else None,
        "recall_all": tp / n_noisy_total if n_noisy_total else None,
        "suggestion_right": float((other[flag & noisy_row] == clean_label[flag & noisy_row]).mean())
        if tp
        else None,
    }


def report(clean, noisy, hard=True, part=False):
    """Score the screen against the injector's truth: recorded verdicts, a margin sweep and a margin x own-label-outlier grid.

    Args:
        clean: folder with the original labels.
        noisy: folder with the noisy labels and the screen_flags.tsv written by an audit run.
        hard: bool, whether the run read the hard splits.
        part: bool, whether the run read train_part.

    Returns:
        dict: train_rows, mislabelled, checked, mislabelled_checked, recorded (score), sweep (list), grid (list), by_split.
    """
    y_clean, y_noisy, split = train_rows(clean, noisy, hard, part)
    fl = read_flags(os.path.join(noisy, "screen_flags.tsv"))
    if len(fl["row"]) and fl["row"].max() >= len(y_clean):
        raise ValueError(
            f"flags name row {fl['row'].max()} but only {len(y_clean)} rows were learned; check --nohard / --part"
        )
    truth = y_clean != y_noisy
    rows = fl["row"]
    if len(rows) and not (fl["claimed"] == y_noisy[rows]).all():
        raise ValueError(
            "the labels in screen_flags.tsv do not match NOISY_FEATS (wrong folder, or --nohard / --part differ)"
        )
    noisy_row, other, clean_label = truth[rows], fl["other"], y_clean[rows]
    out = {
        "train_rows": len(y_clean),
        "mislabelled": int(truth.sum()),
        "checked": len(rows),
        "mislabelled_checked": int(noisy_row.sum()),
        "recorded": score(fl["flagged"], noisy_row, other, clean_label, int(truth.sum())),
        "sweep": [],
        "grid": [],
    }
    for name in sorted(set(split.tolist())):
        out.setdefault("by_split", {})[name] = {
            "rows": int((split == name).sum()),
            "mislabelled": int(truth[split == name].sum()),
        }
    if len(rows):
        qs = np.unique(
            np.concatenate([[0.0], np.quantile(fl["saved_bits"], [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99])])
        )
        for m in qs:
            out["sweep"].append(
                {
                    "margin": float(m),
                    **score(fl["saved_bits"] > m, noisy_row, other, clean_label, int(truth.sum())),
                }
            )
        if fl["own_z"] is not None:
            # flag only rows that are also outliers for their own label (own_z above z; NaN while the label had too few rows)
            z_all = np.nan_to_num(fl["own_z"], nan=-np.inf)
            for z in (0.0, 1.0, 2.0, 3.0):
                for m in (0.0, float(np.quantile(fl["saved_bits"], 0.9))):
                    out["grid"].append(
                        {
                            "own_z": z,
                            "margin": m,
                            **score(
                                (fl["saved_bits"] > m) & (z_all > z),
                                noisy_row,
                                other,
                                clean_label,
                                int(truth.sum()),
                            ),
                        }
                    )
    return out


def pct(v):
    """Format a rate as a percentage.

    Args:
        v: float in [0, 1] or None.

    Returns:
        "12.3%" style string, or "" when v is None.
    """
    return "" if v is None else f"{100 * v:.1f}%"


def markdown(r):
    """Turn a report into markdown text.

    Args:
        r: dict returned by `report`.

    Returns:
        str, a summary list plus the margin-sweep table and, when present, the margin x own_z table.
    """
    rec = r["recorded"]
    lines = [
        "# Label screen vs the injector's truth",
        "",
        f"- training rows learned: {r['train_rows']}; truly mislabelled: {r['mislabelled']}",
        f"- rows the screen could compare: {r['checked']} ({r['mislabelled_checked']} of them mislabelled)",
        f"- as run: flagged {rec['flagged']}, precision {pct(rec['precision'])}, recall among checked {pct(rec['recall_checked'])}, "
        f"recall over all mislabelled {pct(rec['recall_all'])}, the suggested label was right for {pct(rec['suggestion_right'])} of the hits",
        "",
        "## Margin sweep (valid for an `audit` run)",
        "",
        "| margin (bits) | flagged | precision | recall (checked) | recall (all) | suggestion right |",
        "|---|---|---|---|---|---|",
    ]
    for s in r["sweep"]:
        lines.append(
            f"| {s['margin']:.1f} | {s['flagged']} | {pct(s['precision'])} | {pct(s['recall_checked'])} | {pct(s['recall_all'])} | {pct(s['suggestion_right'])} |"
        )
    if r["grid"]:
        lines += [
            "",
            "## Margin and own-label outlier rule together (valid for an `audit` run)",
            "",
            "| own_z above | margin (bits) | flagged | precision | recall (checked) | recall (all) | suggestion right |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in r["grid"]:
            lines.append(
                f"| {s['own_z']:.0f} | {s['margin']:.1f} | {s['flagged']} | {pct(s['precision'])} | {pct(s['recall_checked'])} | {pct(s['recall_all'])} | {pct(s['suggestion_right'])} |"
            )
    return "\n".join(lines) + "\n"


def main():
    """Command-line entry point: score one audit run and print (and optionally save) the markdown.

    Args:
        None (reads sys.argv: CLEAN NOISY [--nohard] [--part] [--out FILE]).

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clean")
    ap.add_argument("noisy")
    ap.add_argument("--nohard", action="store_true", help="the run was given `nohard`")
    ap.add_argument("--part", action="store_true", help="the run was given `part`")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    text = markdown(report(a.clean, a.noisy, hard=not a.nohard, part=a.part))
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
