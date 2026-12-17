"""Create a copy of the COCO crop features with controlled noise in the training labels.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    python scripts/noise_feats.py SRC_FEATS DST_FEATS --noise 0.10 --kind nearest --seed 0

What changes (baselines/noise.py does the draw, one task of 20 classes at a time, as the 4-task stream learns them):
  train_gt   a share of the labelled objects is relabelled (uniform | nearest) or dropped (missing)
  train_pos  each IoU >= 0.7 positive proposal follows the object it was cut from: the same new label, or dropped with it
What never changes: calibration images (id % 10 == 1), the test files, background and hard-negative crops, and the features
themselves. Only labels, and under `missing` which rows exist, differ.
Not copied: memory*.bin and ow_calibration.json. They belong to the labels they were fitted on, so run the memory again
on the new folder (KF_FEATS=DST cargo run --manifest-path local_coco/Cargo.toml --release --offline) before scripts/cil_baselines.py.
Every other file is a symlink to SRC. DST gets label_noise.json (counts, confusions) and label_noise.npz (row numbers).
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "baselines"))
import noise  # noqa: E402

D = 768
N_OBJ, TASK_SIZE = 80, 20  # classes 0..79 in tasks of 20; label 80 is background and is never touched
POS_IOU = 0.5  # a positive proposal belongs to the object of its own class it overlaps most (>= 0.7 when cut)
SKIP = (
    "memory",
    "ow_calibration",
    "label_noise",
    "screen_flags",
    "promotion",
)  # name prefixes that are not carried over


def read_split(path, name):
    """Read one feature split from disk.

    Args:
        path: folder holding NAME.f32 and NAME.tsv.
        name: split name, e.g. "train_gt".

    Returns:
        (X, lines): X is a float32 array (N x 768); lines is the list of tsv lines, kept as text so their format is untouched.
    """
    X = np.fromfile(os.path.join(path, name + ".f32"), "<f4")
    with open(os.path.join(path, name + ".tsv")) as f:
        lines = f.read().splitlines()
    if X.size != len(lines) * D:
        raise ValueError(f"{name}: .f32 and .tsv disagree")
    return X.reshape(len(lines), D), lines


def write_split(path, name, X, lines):
    """Write one feature split (NAME.f32 and NAME.tsv) to disk.

    Args:
        path: destination folder (must exist).
        name: split name.
        X: array (N x 768), feature rows, stored as little-endian float32.
        lines: list of N tsv lines, one per row.

    Returns:
        None.
    """
    np.ascontiguousarray(X, "<f4").tofile(os.path.join(path, name + ".f32"))
    with open(os.path.join(path, name + ".tsv"), "w") as f:
        f.write("".join(l + "\n" for l in lines))


def fields(lines):
    """Split tsv lines into their columns.

    Args:
        lines: list of tsv lines "image_id x y w h label".

    Returns:
        (ids, boxes, labels): ids is a string array (N), boxes a float array (N x 4, x y w h), labels an int array (N).
    """
    ids, boxes, labels = [], [], []
    for l in lines:
        f = l.split("\t")
        ids.append(f[0])
        boxes.append([float(v) for v in f[1:5]])
        labels.append(int(f[5]))
    return np.array(ids), np.array(boxes).reshape(-1, 4), np.array(labels, int)


def with_label(line, label):
    """Replace the label column of one tsv line.

    Args:
        line: tsv line "image_id x y w h label".
        label: the new label.

    Returns:
        The line as a string with its sixth column set to the new label.
    """
    f = line.split("\t")
    f[5] = str(int(label))
    return "\t".join(f)


def iou(a, b):
    """Intersection over union of one box against many.

    Args:
        a: sequence of 4 numbers (x y w h), one box.
        b: array (n x 4), boxes in the same format.

    Returns:
        float array (n) of IoU values in [0, 1].
    """
    ix = np.clip(np.minimum(a[0] + a[2], b[:, 0] + b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[1] + a[3], b[:, 1] + b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = ix * iy
    return inter / np.maximum(a[2] * a[3] + b[:, 2] * b[:, 3] - inter, 1e-9)


def follow_to_positives(src, dst, gid, gbox, glab, new_lab, dropped):
    """Write DST/train_pos from SRC/train_pos so each positive proposal follows the object it was cut from.

    The object is the one of its own class in its image that the proposal overlaps most (IoU >= POS_IOU). The proposal takes
    that object's new label, or is dropped with it. Calibration images and positives with no such object are copied unchanged.

    Args:
        src: source feature folder.
        dst: destination feature folder (must exist).
        gid: string array, image id of every SRC/train_gt row.
        gbox: array (n x 4), box of every train_gt row.
        glab: int array, original label of every train_gt row.
        new_lab: int array, label each train_gt row has after the noise.
        dropped: bool array, True for train_gt rows that were dropped.

    Returns:
        (positives relabelled, positives dropped, positives with no matching object), three ints.
    """
    Xp, lp = read_split(src, "train_pos")
    pid, pbox, plab = fields(lp)
    by_image = {}
    for i, im in enumerate(gid):
        by_image.setdefault(im, []).append(i)
    pos_new, pos_keep, unmatched, changed = plab.copy(), np.ones(len(plab), bool), 0, 0
    for i in range(len(plab)):
        if int(pid[i]) % 10 == 1 or plab[i] >= N_OBJ:
            continue
        cand = [g for g in by_image.get(pid[i], []) if glab[g] == plab[i]]
        best = max(cand, key=lambda g: iou(pbox[i], gbox[g : g + 1])[0], default=None)
        if best is None or iou(pbox[i], gbox[best : best + 1])[0] < POS_IOU:
            unmatched += 1
            continue
        if dropped[best]:
            pos_keep[i] = False
        elif new_lab[best] != plab[i]:
            pos_new[i] = new_lab[best]
            changed += 1
    write_split(
        dst,
        "train_pos",
        Xp[pos_keep],
        [with_label(l, pos_new[i]) if pos_new[i] != plab[i] else l for i, l in enumerate(lp) if pos_keep[i]],
    )
    return changed, int((~pos_keep).sum()), unmatched


def prepare_dst(src, dst):
    """Create the destination folder, refusing the source itself and any folder that already holds files.

    Args:
        src: source feature folder.
        dst: destination feature folder.

    Returns:
        None. Raises ValueError if dst is src or is not empty.
    """
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError("the destination must be a different folder")
    os.makedirs(dst, exist_ok=True)
    if any(not f.startswith(".") for f in os.listdir(dst)):
        raise ValueError(f"{dst} is not empty")


def write_copy(src, dst, Xg, lg, gid, gbox, glab, new_lab, dropped):
    """Write the destination's train_gt and train_pos from new labels, and symlink every other source file.

    memory*, ow_calibration* and label_noise* files are not carried over: they belong to the labels they were fitted on.

    Args:
        src: source feature folder.
        dst: destination feature folder (prepared).
        Xg: array (n x 768), train_gt features.
        lg: list of n train_gt tsv lines.
        gid: string array, image id per train_gt row.
        gbox: array (n x 4), box per train_gt row.
        glab: int array, original label per train_gt row.
        new_lab: int array, label per row after the noise or promotion.
        dropped: bool array, True for rows that are left out.

    Returns:
        What `follow_to_positives` returns: (positives relabelled, dropped, unmatched).
    """
    keep = ~dropped
    write_split(
        dst,
        "train_gt",
        Xg[keep],
        [with_label(l, new_lab[i]) if new_lab[i] != glab[i] else l for i, l in enumerate(lg) if keep[i]],
    )
    stats = follow_to_positives(src, dst, gid, gbox, glab, new_lab, dropped)
    for name in sorted(os.listdir(src)):
        if (
            name in ("train_gt.f32", "train_gt.tsv", "train_pos.f32", "train_pos.tsv")
            or name.startswith(SKIP)
            or name.startswith(".")
        ):
            continue
        os.symlink(os.path.abspath(os.path.join(src, name)), os.path.join(dst, name))
    return stats


def noisy_copy(src, dst, p, kind, seed):
    """Build a copy of a feature folder whose training labels carry noise, one task of 20 classes at a time.

    Calibration images, test files, background and hard negatives are never changed. Writes DST/label_noise.json (counts,
    confusions) and DST/label_noise.npz (the corrupted train_gt row numbers).

    Args:
        src: source feature folder.
        dst: destination folder (must be empty or new).
        p: float in [0, 1), share of each task's labelled objects to corrupt.
        kind: "uniform", "nearest" or "missing" (see baselines/noise.py).
        seed: int, seed of the draw (task t uses seed * 1000 + t).

    Returns:
        The summary dict also written to label_noise.json: source, kind, p, seed, per_task, gt_rows, gt_corrupted, gt_dropped,
        pos_relabelled, pos_dropped, pos_unmatched, confusion.
    """
    prepare_dst(src, dst)
    Xg, lg = read_split(src, "train_gt")
    gid, gbox, glab = fields(lg)
    cal = np.array([int(i) % 10 == 1 for i in gid])
    new_lab, dropped = glab.copy(), np.zeros(len(glab), bool)
    per_task, confusion, chosen_rows = [], {}, []
    # Choose replacement labels only from the current task.
    for t in range(N_OBJ // TASK_SIZE):
        classes = list(range(TASK_SIZE * t, TASK_SIZE * (t + 1)))
        rows = np.flatnonzero(~cal & np.isin(glab, classes))
        if not len(rows):
            per_task.append({"task": t + 1, "rows": 0, "corrupted": 0})
            continue
        _, y2, info = noise.corrupt_labels(Xg[rows], glab[rows], classes, p, kind, seed * 1000 + t)
        hit = rows[info["index"]]
        if kind == "missing":
            dropped[hit] = True
        else:
            new_lab[rows] = y2
        chosen_rows += hit.tolist()
        for k, v in info["confusion"].items():
            confusion[k] = confusion.get(k, 0) + v
        per_task.append({"task": t + 1, "rows": len(rows), "corrupted": info["corrupted"]})

    # Apply each object’s new label to its matching positive proposals.
    changed, dropped_pos, unmatched = write_copy(src, dst, Xg, lg, gid, gbox, glab, new_lab, dropped)

    summary = {
        "source": os.path.abspath(src),
        "kind": kind,
        "p": p,
        "seed": seed,
        "per_task": per_task,
        "gt_rows": len(glab),
        "gt_corrupted": len(chosen_rows),
        "gt_dropped": int(dropped.sum()),
        "pos_relabelled": changed,
        "pos_dropped": dropped_pos,
        "pos_unmatched": unmatched,
        "confusion": confusion,
    }
    with open(os.path.join(dst, "label_noise.json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.savez(os.path.join(dst, "label_noise.npz"), gt_rows=np.array(sorted(chosen_rows), int))
    return summary


def main():
    """Command-line entry point: parse arguments, build the noisy copy and print a one-line summary.

    Args:
        None (reads sys.argv: SRC DST --noise P [--kind K] [--seed S]).

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument(
        "--noise", type=float, required=True, help="share of each task's labelled objects, in [0, 1)"
    )
    ap.add_argument("--kind", default="uniform", choices=noise.KINDS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    s = noisy_copy(a.src, a.dst, a.noise, a.kind, a.seed)
    print(
        f"{a.kind} noise {a.noise:g}, seed {a.seed}: {s['gt_corrupted']} of {s['gt_rows']} objects "
        f"({s['gt_dropped']} dropped); positives: {s['pos_relabelled']} relabelled, {s['pos_dropped']} dropped, "
        f"{s['pos_unmatched']} unmatched -> {a.dst}"
    )


if __name__ == "__main__":
    main()
