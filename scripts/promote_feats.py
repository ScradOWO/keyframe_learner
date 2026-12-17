"""Unknown -> labeled: a copy of a COCO feature folder where later tasks are learned from cluster labels, not ground truth.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-12-13
CS 7170 Advanced Perception

    python scripts/promote_feats.py SRC_FEATS DST_FEATS --k 20 --budget 5 [--tasks 2,3,4] [--label-clusters M] [--seed 0]

Task 1 is learned from ground truth. For each later task, the crops of its classes are the unknowns the memory met before
that task: unlabeled boxes that nobody has named. This simulates the loop that turns them into a class:
  1. cluster the unknown crops (k-means on L2-normalised DINOv2 features, `--k` clusters);
  2. a simulated teacher names each cluster: it looks at `--budget` random members (0 = all of them) and gives the cluster the
     majority true class of those. Every member then gets that name, including members the teacher never saw and members of
     another class that landed in the cluster, so cluster impurity becomes label noise;
  3. with `--label-clusters M` the teacher names only the M biggest clusters; boxes of the rest stay unlabeled and are dropped;
  4. the named boxes replace that task's ground-truth labels in train_gt, and train_pos follows (scripts/noise_feats.py).
Calibration images (id % 10 == 1), the test files, background and hard-negative crops never change, and neither does the
memory: it is re-fitted on the promoted folder, so compare it with the clean run to see what the promotion loop costs.
DST/promotion.json records cluster purity, NMI, the share of boxes that got their true class, and the classes recovered.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_feats as NF  # noqa: E402


def l2_normalise(X):
    """Scale feature rows to unit length.

    Args:
        X: array-like (n x d), feature rows.

    Returns:
        float32 array (n x d), each row divided by its L2 norm (floored at 1e-9).
    """
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def _kmeans_once(X, k, rng, iters):
    """One k-means run: k-means++ start, then Lloyd's iterations. An empty cluster is re-seeded on the row farthest from its centre.

    Args:
        X: float array (n x d), rows to cluster.
        k: int, number of clusters (at most n).
        rng: numpy Generator, used for the start.
        iters: int, maximum Lloyd iterations.

    Returns:
        (assign, cost): assign is an int array (n) of cluster numbers; cost is the sum of squared distances to the centres.
    """
    n = len(X)
    C = X[[rng.integers(n)]]
    for _ in range(1, k):
        d = np.min([((X - c) ** 2).sum(1) for c in C], axis=0)
        C = np.vstack([C, X[rng.choice(n, p=d / d.sum())] if d.sum() > 0 else X[rng.integers(n)]])
    assign = np.full(n, -1)
    for step in range(iters):
        d = np.stack([((X - c) ** 2).sum(1) for c in C], axis=1)
        new = d.argmin(1)
        for j in range(k):
            if not (new == j).any():
                new[d.min(1).argmax()] = j
        if (new == assign).all():
            break
        assign = new
        C = np.stack([X[assign == j].mean(0) for j in range(k)])
    return assign, float(sum(((X[assign == j] - C[j]) ** 2).sum() for j in range(k)))


def kmeans(X, k, seed=0, iters=30, restarts=8):
    """Cluster rows with k-means, keeping the best of several restarts.

    Args:
        X: float array (n x d), rows to cluster.
        k: int, number of clusters (capped at n).
        seed: int, seed of the random starts.
        iters: int, maximum Lloyd iterations per restart.
        restarts: int, number of runs; the one with the lowest within-cluster squared distance wins.

    Returns:
        int array (n), the cluster number of each row.
    """
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    runs = [_kmeans_once(X, k, rng, iters) for _ in range(restarts)]
    return min(runs, key=lambda r: r[1])[0]


def purity_and_nmi(clusters, truth):
    """Score a clustering against the true classes.

    Args:
        clusters: int array-like (n), cluster number of each row.
        truth: array-like (n), true class of each row.

    Returns:
        (purity, nmi): purity is the share of rows in their cluster's majority class; nmi is normalised mutual information
        (arithmetic mean normalisation), both floats in [0, 1].
    """
    clusters, truth = np.asarray(clusters), np.asarray(truth)
    n = len(truth)
    cl, ti = np.unique(clusters, return_inverse=True)[1], np.unique(truth, return_inverse=True)[1]
    joint = np.zeros((cl.max() + 1, ti.max() + 1))
    np.add.at(joint, (cl, ti), 1)
    purity = joint.max(1).sum() / n
    pc, pt, pj = joint.sum(1) / n, joint.sum(0) / n, joint / n
    nz = pj > 0
    mi = (pj[nz] * np.log(pj[nz] / (pc[:, None] * pt[None, :])[nz])).sum()
    h = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    denom = (h(pc) + h(pt)) / 2
    return float(purity), float(mi / denom) if denom > 0 else 1.0


def name_cluster(true_labels, budget, rng):
    """Play the teacher: name a cluster by the majority true class of a few members.

    Args:
        true_labels: int array, true class of every member of the cluster.
        budget: int, how many random members the teacher looks at; 0 (or at least the cluster size) means all of them.
        rng: numpy Generator, picks the members.

    Returns:
        int, the class that most of the inspected members belong to.
    """
    seen = (
        true_labels
        if budget <= 0 or budget >= len(true_labels)
        else rng.choice(true_labels, budget, replace=False)
    )
    values, counts = np.unique(seen, return_counts=True)
    return int(values[counts.argmax()])


def promote(src, dst, tasks=(2, 3, 4), k=20, budget=5, label_clusters=None, seed=0):
    """Simulate turning unknown objects into labelled ones: cluster later-task crops, name each cluster, and learn from the names.

    Each task's training objects are clustered with k-means; the teacher names a cluster from `budget` members; every member
    gets that name. Clusters beyond `label_clusters` stay unlabelled and their rows are dropped. Writes DST/promotion.json.

    Args:
        src: source feature folder.
        dst: destination folder (must be empty or new).
        tasks: iterable of task numbers (1-4) learned from cluster names; task 1 stays ground truth.
        k: int, clusters per task (a task has 20 classes).
        budget: int, members the teacher inspects per cluster; 0 = all.
        label_clusters: int or None, name only this many of the biggest clusters per task; None = name all.
        seed: int, seed of the clustering and the teacher (task t uses seed * 1000 + t).

    Returns:
        The summary dict also written to promotion.json: k, budget, label_clusters, seed, tasks, per_task (purity, nmi, rows
        named, rows right, classes recovered ...), rows_named, rows_right, label_accuracy, gt_dropped, gt_relabelled and positive counts.
    """
    NF.prepare_dst(src, dst)
    Xg, lg = NF.read_split(src, "train_gt")
    gid, gbox, glab = NF.fields(lg)
    cal = np.array([int(i) % 10 == 1 for i in gid])
    new_lab, dropped = glab.copy(), np.zeros(len(glab), bool)
    per_task, all_true, all_got = [], [], []
    # Cluster each task separately so later classes cannot affect earlier labels.
    for t in tasks:
        classes = list(range(NF.TASK_SIZE * (t - 1), NF.TASK_SIZE * t))
        rows = np.flatnonzero(~cal & np.isin(glab, classes))
        if not len(rows):
            per_task.append({"task": t, "rows": 0})
            continue
        rng = np.random.default_rng(seed * 1000 + t)
        assign = kmeans(l2_normalise(Xg[rows]), k, seed * 1000 + t)
        purity, nmi = purity_and_nmi(assign, glab[rows])
        order = sorted(set(assign.tolist()), key=lambda c: -int((assign == c).sum()))
        named = order if label_clusters is None else order[:label_clusters]
        names = {c: name_cluster(glab[rows][assign == c], budget, rng) for c in named}
        for c in order:
            members = rows[assign == c]
            if c in names:
                new_lab[members] = names[c]
            else:
                dropped[members] = True
        got = np.array([names.get(c, -1) for c in assign])
        labelled = got >= 0
        all_true.append(glab[rows][labelled])
        all_got.append(got[labelled])
        per_task.append(
            {
                "task": t,
                "rows": len(rows),
                "clusters": len(order),
                "named": len(names),
                "purity": purity,
                "nmi": nmi,
                "rows_named": int(labelled.sum()),
                "rows_unlabelled": int((~labelled).sum()),
                "rows_right": int((got[labelled] == glab[rows][labelled]).sum()),
                "classes_recovered": len({n for n in names.values()} & set(glab[rows].tolist())),
                "classes": len(classes),
            }
        )
    # Apply each object’s new label to its matching positive proposals.
    changed, dropped_pos, unmatched = NF.write_copy(src, dst, Xg, lg, gid, gbox, glab, new_lab, dropped)
    true, got = (np.concatenate(v) if v else np.zeros(0, int) for v in (all_true, all_got))
    summary = {
        "source": os.path.abspath(src),
        "k": k,
        "budget": budget,
        "label_clusters": label_clusters,
        "seed": seed,
        "tasks": list(tasks),
        "per_task": per_task,
        "rows_named": int(len(true)),
        "rows_right": int((true == got).sum()),
        "label_accuracy": float((true == got).mean()) if len(true) else None,
        "gt_dropped": int(dropped.sum()),
        "gt_relabelled": int(((new_lab != glab) & ~dropped).sum()),
        "pos_relabelled": changed,
        "pos_dropped": dropped_pos,
        "pos_unmatched": unmatched,
    }
    with open(os.path.join(dst, "promotion.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def main():
    """Command-line entry point: parse arguments, run `promote` and print a one-line summary.

    Args:
        None (reads sys.argv: SRC DST [--k K] [--budget B] [--tasks 2,3,4] [--label-clusters N] [--seed S]).

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument(
        "--k",
        type=int,
        default=20,
        help="clusters per task (the task has 20 classes; more = over-clustering)",
    )
    ap.add_argument("--budget", type=int, default=5, help="members the teacher looks at per cluster; 0 = all")
    ap.add_argument(
        "--tasks", default="2,3,4", help="tasks learned from cluster labels (task 1 stays ground truth)"
    )
    ap.add_argument(
        "--label-clusters", type=int, default=None, help="name only this many biggest clusters per task"
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    s = promote(a.src, a.dst, [int(t) for t in a.tasks.split(",")], a.k, a.budget, a.label_clusters, a.seed)
    print(
        f"promoted tasks {a.tasks}: {s['rows_named']} boxes named, {s['rows_right']} right ({100 * (s['label_accuracy'] or 0):.1f}%), "
        f"{s['gt_dropped']} left unlabelled; purity per task {[round(t.get('purity', 0), 3) for t in s['per_task']]} -> {a.dst}"
    )


if __name__ == "__main__":
    main()
