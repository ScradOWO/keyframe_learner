"""Accuracy against stored bytes on the local COCO crops, from one saved scripts/cil_baselines.py table.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    python experiments/plot_bytes_local.py TABLE.txt --out results/bytes_local

TABLE.txt is the printed table of cil_baselines.py (for example clean_s0.txt from scripts/noise_local_sweep.sh). Writes
<out>.png, <out>.pdf and <out>.csv. Two panels share the bytes axis (log scale): accuracy on the task-1 objects after task 4
(the forgetting measure) and on all seen objects after task 4. The memory is blue and the baselines gray, as in
experiments/plot_bytes.py, and every point carries its name.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_noise_local import parse_table  # noqa: E402

SHORT = {"keyframe memory": "memory", "NCM": "NCM", "SLDA": "SLDA", "1-NN": "1-NN",
         "linear, joint": "linear joint (keeps all data)", "linear, task by task, no replay": "linear fine-tuned",
         "linear + replay, same MB": "replay (same MB)", "linear + replay, including delta budget": "replay (+ delta MB)"}


def points(table_text):
    """[(name, is_memory, bytes, None, task-1 accuracy after T4, all-seen accuracy after T4, source)] from a printed table,
    in the tuple layout experiments/plot_bytes.py draws."""
    out = []
    for name, c in parse_table(table_text).items():
        out.append((SHORT.get(name, name), name == "keyframe memory", c["mb"] * 1e6, None, c["t1_after_T4"], c["all_after_T4"], name))
    return sorted(out, key=lambda p: p[2])


def draw(pts, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_bytes import TEXT, panel, unclash

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, layout="constrained")
    for ax, col, name in ((axes[0], 4, "task-1 objects after task 4"), (axes[1], 5, "all seen objects after task 4")):
        unclash(fig, ax, panel(ax, pts, col, f"accuracy on {name} (%)", "memory"))
    fig.suptitle(title, color=TEXT, fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.table) as f:
        pts = points(f.read())
    if not pts:
        raise SystemExit(f"no method rows found in {a.table}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    draw(pts, a.out, f"Accuracy against storage, local COCO crops, 4 tasks ({os.path.basename(a.table)})")
    with open(f"{a.out}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "bytes", "task1_acc_after_T4", "all_seen_acc_after_T4"])
        for p in pts:
            w.writerow([p[0], int(p[2]), p[4], p[5]])
    print(f"wrote {a.out}.png, .pdf and .csv ({len(pts)} points)")


if __name__ == "__main__":
    main()
