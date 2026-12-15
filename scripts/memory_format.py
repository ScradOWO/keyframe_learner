"""Atharva Keskar, Romit Basak, Darshan Kedari · 2026-12-15 · CS 7170 Advanced Perception
Read and score the KFM1 checkpoints used by the local COCO studies.
Extracted from memory_format.py and coco_detect.py at f348956.
"""
import struct

import numpy as np

def read_patches(data):
    """Read validated anchors, axes, variances and class priors."""
    magic, count, dim = struct.unpack_from("<4sII", data)
    if magic not in (b"KFM1", b"KFH1", b"KFI1") or not count or not dim:
        raise ValueError("invalid keyframe memory header")
    offset = 12

    def array(n, dtype):
        """Advance the cursor by exactly one array."""
        nonlocal offset
        values = np.frombuffer(data, dtype, n, offset)
        offset += values.nbytes
        return values

    def vectors(n):
        """Decode the stored vector precision."""
        if magic == b"KFI1":
            scale = array(n, "<f4").reshape(n, 1)
            if np.any(scale <= 0):
                raise ValueError("invalid quantization scale")
            return array(n * dim, "i1").reshape(n, dim) * scale
        dtype = "<f4" if magic == b"KFM1" else "<f2"
        return array(n * dim, dtype).reshape(n, dim).astype(np.float32, copy=False)

    patches = []
    for _ in range(count):
        label, rank = map(int, array(2, "<u4"))
        if rank > dim:
            raise ValueError("keyframe rank exceeds feature dimension")
        s2, logdet, prior = array(3, "<f4")
        mu = vectors(1)[0]
        lam = array(rank, "<f4")
        u = vectors(rank)
        if s2 <= 0 or (lam <= 0).any() or not all(np.isfinite(v).all() for v in (mu, u, lam, s2, logdet, prior)):
            raise ValueError("invalid keyframe parameters")
        patches.append((label, s2, logdet, prior, mu, lam, u))
    if offset != len(data):
        raise ValueError("unexpected trailing keyframe data")
    return dim, patches
