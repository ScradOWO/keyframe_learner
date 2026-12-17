"""Accuracy against stored bytes for every method, from the runs' metrics.csv files.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-30
CS 7170 Advanced Perception

    python experiments/plot_bytes.py RESULTS_DIR --scorer geom+feat --rule share --task 4 --out results/bytes_share

Writes <out>.png, <out>.pdf and <out>.csv (the plotted points, as a table). Two panels share the x axis (bytes, log
scale): known mAP and previously-known mAP after the chosen task, each at the calibration-chosen objectness weight. The
memory is drawn in blue, with a hollow marker joined by a thin line for its size with deltas kept (main configuration
only). Its ablations (other K, one keyframe per class) are blue too. The baselines are gray. Every point carries its name, so colour never has to.
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pick_config import best_alpha, rows_of  # noqa: E402
from summarize import TAG, latest  # noqa: E402

MEMORY, BASE = "#257de0", "#666666"
TEXT, GRID = "#191919", "#e6e6e6"


def pretty(method):
    """Short label for a method name."""
    if method.startswith("keyframe_"):
        k, r, g = method.split("_")[1:4]
        if g != "dl":
            return "mem. one/class" if k == "K256" else f"mem. {k} one/class"
        return "memory" if k == "K256" else f"mem. {k}"
    if method.startswith("linear_replay_"):
        return "replay " + method.rsplit("_", 1)[1].replace("MB", " MB")
    return {
        "knn": "1-NN",
        "ncm": "NCM",
        "slda": "SLDA",
        "linear_ft": "linear fine-tuned",
        "linear_joint": "linear joint",
    }.get(method, method)


def points(results, scorer, rule, task, seed=None):
    """Rows (label, is_memory, bytes, bytes_with_deltas, known, prev, run) for the chosen rule and task."""
    tag = TAG[scorer]
    if rule == "share":
        runs = [
            f"full_rank_{'gf' if tag == 'geomfeat' else 'geom'}",
            f"full_kf_{tag}",
            f"abl_kf_K32_{tag}",
            f"abl_kf_K64_{tag}",
            f"abl_kf_one_{tag}",
        ]
    else:
        runs = [f"full_base_heldout_{tag}", f"full_kf_heldout_{tag}"]
    out = []
    for name in runs:
        d = latest(results, name, seed)
        if d is None:
            continue
        for (m, t), r in best_alpha(rows_of(d)).items():
            if t != task:
                continue
            wd = r.get("total_bytes_with_deltas", r.get("bytes_with_deltas"))
            out.append(
                (
                    pretty(m),
                    m.startswith("keyframe_"),
                    float(r.get("total_bytes", r["bytes"])),
                    float(wd) if wd not in (None, "") else None,
                    float(r["known_map50"]),
                    float(r["prev_map50"]),
                    os.path.basename(d),
                )
            )
    return out


def panel(ax, pts, col, ylabel, main_label):
    """One scatter panel: y = column `col` of the points against bytes. Only the main memory gets its with-deltas marker."""
    notes = []
    for p in pts:
        x, y, color = p[2], p[col], MEMORY if p[1] else BASE
        if p[3] and p[0] == main_label:
            ax.plot([x, p[3]], [y, y], color=color, lw=1, zorder=1)
            ax.scatter([p[3]], [y], s=64, facecolors="white", edgecolors=color, linewidths=2, zorder=2)
        ax.scatter([x], [y], s=64, color=color, edgecolors="white", linewidths=2, zorder=3)
        notes.append(
            ax.annotate(p[0], (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT)
        )
    ax.set_xscale("log")
    ax.set_xlabel("stored bytes (log scale; hollow = memory with deltas kept)", color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors="#666666")
    return notes


def unclash(fig, ax, notes):
    """Place each label at the first of a few spots around its point that overlaps no other label and no marker."""
    spots = [
        (6, 4, "left"),
        (6, -12, "left"),
        (-6, 4, "right"),
        (-6, -12, "right"),
        (0, 9, "center"),
        (0, -17, "center"),
        (6, -24, "left"),
        (0, 20, "center"),
    ]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    marks = []
    for c in ax.collections:
        for xy in ax.transData.transform(c.get_offsets()):
            marks.append(matplotlib.transforms.Bbox.from_bounds(xy[0] - 5, xy[1] - 5, 10, 10))
    marks += [ln.get_window_extent(r) for ln in ax.lines]
    placed = []
    for n in sorted(notes, key=lambda n: -n.xy[1]):
        for dx, dy, ha in spots:
            n.set_position((dx, dy))
            n.set_ha(ha)
            box = n.get_window_extent(r)
            inside = ax.get_window_extent(r).contains(box.x0, box.y0) and ax.get_window_extent(r).contains(
                box.x1, box.y1
            )
            if inside and not any(box.overlaps(b) for b in placed + marks):
                break
        else:
            n.set_position(spots[0][:2])
            n.set_ha("left")
        placed.append(n.get_window_extent(r))


def main():
    """Plot known detection AP against the storage cost of each method."""
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--scorer", default="geom+feat", choices=tuple(TAG))
    ap.add_argument("--rule", default="share", choices=("share", "heldout"))
    ap.add_argument("--task", type=int, default=4)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pts = points(a.results, a.scorer, a.rule, a.task, a.seed)
    if not pts:
        raise SystemExit("no runs found")

    # section: figure, two panels over the same bytes axis
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, layout="constrained")
    main_label = next(
        (
            p[0]
            for p in pts
            if p[1]
            and (
                p[6].rsplit("_s", 1)[0].endswith(f"full_kf_{TAG[a.scorer]}")
                or p[6].rsplit("_s", 1)[0].endswith(f"full_kf_heldout_{TAG[a.scorer]}")
            )
        ),
        None,
    )
    for ax, col, name in ((axes[0], 4, "known mAP"), (axes[1], 5, "previously-known mAP")):
        unclash(fig, ax, panel(ax, pts, col, f"{name} after task {a.task}", main_label))
    rule = "share 0.95" if a.rule == "share" else "held-out share"
    fig.suptitle(
        f"Accuracy against storage, M-OWODB task {a.task} (threshold: {rule}; objectness: {a.scorer})",
        color=TEXT,
        fontsize=11,
    )
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)

    # section: the same points as a table
    with open(f"{a.out}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "bytes", "bytes_with_deltas", "known_map50", "prev_map50", "run"])
        for p in sorted(pts, key=lambda p: p[2]):
            w.writerow([p[0], int(p[2]), int(p[3]) if p[3] else "", p[4], p[5], p[6]])
    print(f"wrote {a.out}.png, .pdf and .csv ({len(pts)} points)")


if __name__ == "__main__":
    main()
