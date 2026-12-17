"""Label-noise sweep on the local COCO crops: mean and spread over seeds, from the saved scripts/cil_baselines.py output.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    python experiments/summarize_noise_local.py OUT_DIR [--out noise_local.md]

OUT_DIR holds one text file per run, written by scripts/noise_local_sweep.sh: clean_s0.txt and KIND_pPP_sSEED.txt, each the
printed table of cil_baselines.py. The noise only changes which labels a method learns from; the learners themselves are
seeded the same in every run, so the clean file is a single run and the spread comes from the noise draw alone.
Task-1 accuracy after task 4 is the forgetting measure: how much of the first 20 classes survives three more tasks.
"""

import argparse
import glob
import math
import os
import re
from collections import defaultdict

FILE = re.compile(r"^(clean|(uniform|nearest|missing)_p(\d+))_s(\d+)\.txt$")
COLS = (
    [f"t1_after_T{i}" for i in range(1, 5)]
    + [f"all_after_T{i}" for i in range(1, 5)]
    + ["objects81", "background", "mean"]
)
TABLES = [
    ("t1_after_T4", "Accuracy on task-1 objects after task 4 (forgetting; higher is better)"),
    ("all_after_T4", "Accuracy on all seen objects after task 4"),
    ("t1_after_T1", "Accuracy on task-1 objects after task 1 (noise cost before any forgetting)"),
    ("objects81", "Objects, background competing (81-way) after task 4"),
    ("mean", "Mean of objects and background (81-way) after task 4"),
    ("mb", "Stored size (MB, f16)"),
]


def parse_table(text):
    """Read the table that cil_baselines.py prints.

    Args:
        text: the contents of one results .txt file.

    Returns:
        dict {method: {column: value, "mb": stored size}}; method names lose any "(...)" detail; unparsable lines are skipped.
    """
    out = {}
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) != 4:
            continue
        try:
            head = parts[0]
            m = re.search(
                r"\s(\d+\.\d+)\s*$", head
            )  # the size follows the name; a long name can run into the size column
            if m is None:  # the header line, or a line that is not a method row
                continue
            size = float(m.group(1))
            head = head[: m.start()]
            vals = [float(v) for v in parts[1].split() + parts[2].split() + parts[3].split()]
        except ValueError:
            continue
        if len(vals) != len(COLS):
            continue
        name = re.sub(r"\s*\(.*$", "", head.strip())
        out[name] = dict(zip(COLS, vals), mb=size)
    return out


def mean_sd(vals):
    """Format values as mean ± sample standard deviation.

    Args:
        vals: list of floats (one per seed).

    Returns:
        "71.9 ± 1.7 (n=3)", "71.9 (n=1)" for a single value, or "" for none.
    """
    if not vals:
        return ""
    n, mu = len(vals), sum(vals) / len(vals)
    if n == 1:
        return f"{mu:.1f} (n=1)"
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))
    return f"{mu:.1f} ± {sd:.1f} (n={n})"


def collect(out_dir):
    """Gather every results table in a folder, grouped by noise kind and rate.

    Args:
        out_dir: folder with clean_sN.txt and KIND_pRATE_sN.txt files.

    Returns:
        (data, files). data: {(kind, rate): {method: {column: [value per seed]}}}, the clean run being ("clean", 0).
        files: {(kind, rate): [file names used]}.
    """
    data, files = defaultdict(lambda: defaultdict(lambda: defaultdict(list))), defaultdict(list)
    for path in sorted(glob.glob(os.path.join(out_dir, "*.txt"))):
        m = FILE.match(os.path.basename(path))
        if not m:
            continue
        key = ("clean", 0) if m.group(1) == "clean" else (m.group(2), int(m.group(3)))
        with open(path) as f:
            table = parse_table(f.read())
        if not table:
            continue
        for method, cols in table.items():
            for c, v in cols.items():
                data[key][method][c].append(v)
        files[key].append(os.path.basename(path))
    return data, files


def tables(data, files):
    """Build the markdown tables, one per metric, with a column per noise rate.

    Args:
        data: the first value returned by `collect`.
        files: the second value returned by `collect`.

    Returns:
        str, markdown text ending with the list of files used.
    """
    kinds = sorted({k for k, _ in data if k != "clean"})
    rates = sorted({r for k, r in data if k != "clean"})
    parts = []
    for col, title in TABLES:
        header = ["noise kind", "method", "clean"] + [f"{r}%" for r in rates]
        rows = []
        for kind in kinds:
            for m in sorted({m for key in data if key[0] in (kind, "clean") for m in data[key]}):
                cells = [mean_sd(data.get(("clean", 0), {}).get(m, {}).get(col, []))]
                cells += [mean_sd(data.get((kind, r), {}).get(m, {}).get(col, [])) for r in rates]
                if any(cells):
                    rows.append([kind, m] + cells)
        if rows:
            parts += [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            parts += ["| " + " | ".join(r) + " |" for r in rows] + [""]
    parts += ["Files used:", ""] + [f"- {k[0]} {k[1]}%: " + ", ".join(v) for k, v in sorted(files.items())]
    return "\n".join(parts)


def main():
    """Command-line entry point: summarize a sweep folder and print (and optionally save) the markdown.

    Args:
        None (reads sys.argv: OUT_DIR [--out FILE]).

    Returns:
        None. Exits with a message if no tables are found.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data, files = collect(a.out_dir)
    if not data:
        raise SystemExit(f"no clean_s*.txt / KIND_pPP_sSEED.txt tables in {a.out_dir}")
    text = "# Label-noise sweep on the local COCO crops\n\n" + tables(data, files) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
