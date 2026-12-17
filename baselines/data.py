"""Cache reader and per-task learning sets for the baselines.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

All methods read the same proposals and raw feature vectors from the cache written by pipeline/extract.py.
The prep function scales each feature vector to unit RMS before learning or scoring. See docs/cache_format.md.

Learning data for task t (0-based) is the ground-truth boxes of the classes introduced in task t, taken only from images
listed in `t<t+1>_train.txt` that are neither test nor calibration images. Boxes of any other class are never returned,
so no method can read the label of a class from a later task.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import common as C

TASK_QUEUE = ["q2_t1", "q3_coco", "q3_coco", "q3_coco"]  # where the training images of each task were cached


def done_shards(qdir):
    """Sorted shard numbers whose `.done` marker exists."""
    if not os.path.isdir(qdir):
        return []
    return sorted(int(f[:6]) for f in os.listdir(qdir) if f.endswith(".done") and f[:6].isdigit())


def read_shard(qdir, k):
    """One shard as a dict of arrays: image_id, kind, label, difficult, box (n x 4) and feat (n x 768, float16)."""
    base = os.path.join(qdir, f"{k:06d}")
    with open(base + ".rows.tsv") as f:
        cols = list(zip(*(line.rstrip("\n").split("\t") for line in f if line.strip())))
    feat = np.fromfile(base + ".feat.f16", dtype="<f2").reshape(-1, C.FEAT_DIM)
    if not cols:
        return empty_rows(feat[:0])
    out = {
        "image_id": np.array(cols[0]),
        "kind": np.array(cols[1]),
        "label": np.array(cols[2], int),
        "difficult": np.array(cols[3], int),
        "box": np.array(cols[4:8], np.float32).T,
        "sam_iou": np.array(cols[8], np.float32),
        "area": np.array(cols[9], np.float64),
        "feat": feat,
    }
    assert len(out["image_id"]) == len(feat), f"{base}: row count and feature count differ"
    return out


def read_queue(queue, kind, root=None, max_shards=None, shards=None):
    """All rows of one kind ('P' proposals or 'G' ground truth) of the finished shards of a queue, concatenated.
    max_shards: read only shards numbered below it, so the same value always means the same images (unfinished
    shards in that range are skipped, which the image counts in each run record).
    shards: read exactly these shard numbers (all must be finished), to repeat a run while extraction continues."""
    qdir = os.path.join(root or C.CACHE, queue)
    done = done_shards(qdir)
    if shards is not None:
        missing = sorted(set(shards) - set(done))
        assert not missing, f"{queue}: shards {missing[:5]} are not finished"
        done = sorted(shards)
    parts = []
    for k in done:
        if max_shards is not None and k >= max_shards:
            break
        s = read_shard(qdir, k)
        m = s["kind"] == kind
        parts.append({key: v[m] for key, v in s.items()})
    if not parts:
        return empty_rows(np.zeros((0, C.FEAT_DIM), np.float16))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def empty_rows(feat):
    """Row dict with no rows, same keys as read_shard."""
    return {
        "image_id": np.array([], str),
        "kind": np.array([], str),
        "label": np.zeros(0, int),
        "difficult": np.zeros(0, int),
        "box": np.zeros((0, 4), np.float32),
        "sam_iou": np.zeros(0, np.float32),
        "area": np.zeros(0),
        "feat": feat,
    }


def load_sizes(index_path=None):
    """{image_id: (w, h)} from images.jsonl."""
    path = index_path or os.path.join(C.INDEX, "images.jsonl")
    sizes = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            sizes[r["id"]] = (r["w"], r["h"])
    return sizes


def load_sources(index_path=None):
    """{image_id: source} from images.jsonl (e.g. "voc07", "voc12", or a COCO source name)."""
    path = index_path or os.path.join(C.INDEX, "images.jsonl")
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r["source"]
    return out


def subset(rows, mask):
    """The rows of a row dict (from `read_queue`) where mask is true."""
    return {k: v[mask] for k, v in rows.items()}


def load_roles(index_path=None):
    """{image_id: roles} from images.jsonl (roles are the split files an image appears in)."""
    path = index_path or os.path.join(C.INDEX, "images.jsonl")
    roles = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            roles[r["id"]] = r["roles"]
    return roles


def prep(X):
    """Float32 rows scaled to root-mean-square 1."""
    X = np.asarray(X, np.float32)
    rms = np.sqrt((X * X).mean(1, keepdims=True))
    return X / np.maximum(rms, 1e-6)


def task_classes(task):
    """ORE class indices introduced in task `task` (0-based)."""
    return list(range(20 * task, 20 * (task + 1)))


def learning_set(gt, roles, task):
    """Features and labels a learner may read in task `task`: boxes of that task's classes in that task's training images.

    gt: rows of kind 'G' (from `read_queue`). Difficult/crowd boxes are dropped. Returns (X float16, y int)."""
    role = f"t{task + 1}_train"
    ok = np.fromiter(
        (
            role in roles.get(i, ()) and "test" not in roles[i] and "val" not in roles[i]
            for i in gt["image_id"]
        ),
        bool,
        len(gt["image_id"]),
    )
    cls = np.isin(gt["label"], task_classes(task))
    m = ok & cls & (gt["difficult"] == 0)
    return gt["feat"][m], gt["label"][m]


def seen_gt(gt, n_seen):
    """Ground-truth boxes of classes 0..n_seen-1, difficult boxes dropped (calibration and closed-set accuracy)."""
    m = (gt["label"] < n_seen) & (gt["difficult"] == 0)
    return gt["feat"][m], gt["label"][m]
