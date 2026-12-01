"""Measure what a bounded reconstruction error buys for instance retrieval on held-out COCO crops.

Use the pilot's first 512 calibration crops as the gallery. Query with crops from other calibration
images. Labels are available to the episode encoder and never used to find a neighbor.
"""
import argparse
from pathlib import Path
import struct

import numpy as np

from episode_codec import Archive, angular_limits, encode, rel_err
from memory_format import pack, read_patches


def mean_dictionary(dictionary):
    """Pool a class's frozen patch means using its stored membership fractions. Archive-only rank-zero control."""
    dim, patches = read_patches(dictionary)
    groups = {}
    for label, _, _, prior, mu, _, _ in patches:
        groups.setdefault(label, []).append((2.0**-float(prior), mu))
    out = bytearray(struct.pack("<4sII", b"KFM1", len(groups), dim))
    for label, members in groups.items():
        weights, anchors = zip(*members)
        mean = np.average(anchors, axis=0, weights=weights).astype("<f4")
        out.extend(struct.pack("<IIfff", label, 0, 1, 0, 0))
        out.extend(mean.tobytes())
    return pack(bytes(out), "int8")


def nearest(gallery, queries):
    # Cosine similarity, including after a lossy decode changes the vector norm. Ties go to the first row.
    unit = gallery / np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-12)
    return (queries @ unit.T).argmax(axis=1)


def experiment(feats, memory, n, confirm):
    dictionary = memory.read_bytes()
    dim, _ = read_patches(dictionary)
    rows = np.loadtxt(feats / "train_gt.tsv", ndmin=2)
    ids = rows[:, 0].astype(int)
    cal = np.flatnonzero(ids % 10 == 1)
    ix = cal[:n]
    candidates = cal[~np.isin(ids[cal], ids[ix])]
    if confirm:
        candidates = candidates[~np.isin(ids[candidates], ids[candidates[:n]])]
    q = candidates[:n]
    if n < 1 or len(ix) != n or not len(q):
        raise ValueError("need a nonempty gallery and queries from separate calibration images")
    X = np.memmap(feats / "train_gt.f32", "<f4", "r", shape=(len(rows), dim))
    G, Q = X[ix], X[q]
    G = G / (np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-6) / dim**.5)
    y, truth = rows[ix, 5].astype(int), rows[q, 5].astype(int)
    exact = nearest(G, Q)
    print(f"{len(ix)} gallery, {len(q)} queries, {len(set(ids[ix]) & set(ids[q]))} shared images; "
          f"uncompressed 1-NN class accuracy {100*np.mean(y[exact] == truth):.2f}%")
    print("ceiling variant archive_B total_B mean_error reference_neighbor_% class_accuracy_% clean_self_%")
    means = mean_dictionary(dictionary)
    limits = angular_limits(G)
    clean = nearest(G, G)
    for ceiling in (.25, .5, .75):
        arms = [("scalar", None, None), ("means", means, None), ("hybrid", dictionary, None)]
        if ceiling == .5:
            arms += [("scalar-margin", None, limits), ("hybrid-margin", dictionary, limits)]
        for name, book, bounds in arms:
            data = encode(G, y, book, ceiling, row_ceilings=bounds)
            decoded_labels, gallery = Archive(data, book).decode_all()
            error = rel_err(G, gallery)
            if not np.array_equal(y, decoded_labels) or error.max() > ceiling:
                raise ValueError("decoded labels or reconstruction error violated the archive contract")
            neighbor = nearest(gallery, Q)
            self_recall = np.mean(nearest(gallery, G) == clean)
            print(f"{ceiling:7.2f} {name:13} {len(data):9} {len(data) + (len(book) if book else 0):8} "
                  f"{error.mean():10.4f} {100*np.mean(exact == neighbor):20.2f} {100*np.mean(y[neighbor] == truth):16.2f} {100*self_recall:12.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--feats", type=Path, default=Path("datasets/coco/feats"))
    p.add_argument("--memory", default="memory_inc4.int8", help="dictionary filename under --feats, or an absolute path")
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--confirm", action="store_true", help="use a second set of query images, disjoint from the first query block")
    a = p.parse_args()
    experiment(a.feats, a.feats / a.memory, a.rows, a.confirm)
