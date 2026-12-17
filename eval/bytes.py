"""One byte-counting function for every method.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

Every method (keyframe memory, 1-NN, nearest class mean, streaming LDA, linear head, replay) reports what it must keep in
order to keep learning or predicting as a dict of named parts. `count_bytes` turns that into bytes with one rule:

  * floating-point arrays and `Floats(n)` count `FLOAT_BYTES` (2, i.e. f16, the precision the features are cached in)
    per value, whatever dtype the array happens to hold in memory;
  * integer arrays count their own item size; `Ints(n, width)` counts n * width bytes;
  * nested dicts and lists are summed.

Frozen encoder weights (DINOv2, SAM) are shared by every method and not counted; the report says so.
"""

from dataclasses import dataclass

import numpy as np

FLOAT_BYTES = 2  # f16 storage for every float a method keeps


@dataclass(frozen=True)
class Floats:
    """n floats stored at FLOAT_BYTES each, when the caller has a count and no array."""

    n: int


@dataclass(frozen=True)
class Ints:
    """n integers of `width` bytes each."""

    n: int
    width: int = 4


def count_bytes(parts, float_bytes=FLOAT_BYTES):
    """Bytes needed to store `parts` (an array, Floats, Ints, or a dict/list of those, nested)."""
    if isinstance(parts, Floats):
        return parts.n * float_bytes
    if isinstance(parts, Ints):
        return parts.n * parts.width
    if isinstance(parts, np.ndarray):
        return parts.size * (float_bytes if np.issubdtype(parts.dtype, np.floating) else parts.dtype.itemsize)
    if isinstance(parts, dict):
        return sum(count_bytes(v, float_bytes) for v in parts.values())
    if isinstance(parts, (list, tuple)):
        return sum(count_bytes(v, float_bytes) for v in parts)
    raise TypeError(f"cannot count bytes of {type(parts).__name__}")


# --- Standard parts for the baselines, so each method states its storage the same way ----------------------------------


def knn_parts(n_examples, d=768):
    """1-NN keeps every training example and its label."""
    return {"features": Floats(n_examples * d), "labels": Ints(n_examples, 1)}


def ncm_parts(n_classes, d=768):
    """Nearest class mean keeps one mean and one count per class."""
    return {"means": Floats(n_classes * d), "counts": Ints(n_classes, 4)}


def slda_parts(n_classes, d=768):
    """Streaming LDA keeps class means, counts, and one shared d x d covariance."""
    return {"means": Floats(n_classes * d), "counts": Ints(n_classes, 4), "covariance": Floats(d * d)}


def linear_head_parts(n_classes, d=768):
    """A linear head keeps weights and biases."""
    return {"weights": Floats(n_classes * d), "bias": Floats(n_classes)}


def replay_parts(n_classes, n_exemplars, d=768):
    """Linear head plus a replay buffer of stored examples."""
    return {"head": linear_head_parts(n_classes, d), "exemplars": knn_parts(n_exemplars, d)}


def keyframe_parts(
    n_keyframes, d, r, n_deltas=0, shared_basis_dim=None, n_directions=None, delta_floats=None
):
    """Keyframe memory. Per keyframe: anchor (d), r directions (r*d), r variances, residual variance, label, rank and membership count.
    P-frame deltas are r numbers each; pass n_deltas=0 for the memory after deltas are dropped (what inference needs).
    With a shared PCA object space of dimension K, pass d=K and shared_basis_dim=K_full_dim * K for the basis once.
    When keyframes have different numbers of directions, pass the exact totals: n_directions (summed over keyframes)
    and delta_floats (coefficients summed over all compressed members); r is then ignored."""
    dirs = n_keyframes * r if n_directions is None else n_directions
    parts = {
        "anchors": Floats(n_keyframes * d),
        "directions": Floats(dirs * d),
        "variances": Floats(n_keyframes + dirs),
        "labels": Ints(n_keyframes, 1),
        "ranks": Ints(n_keyframes, 4),
        "members": Ints(n_keyframes, 8),
    }
    deltas = n_deltas * r if delta_floats is None else delta_floats
    if deltas:
        parts["deltas"] = Floats(deltas)
    if shared_basis_dim:
        parts["object_space_basis"] = Floats(shared_basis_dim)
        parts["off_space_variance"] = Floats(1)
    return parts
