"""Pack a Rust KFM1 inference export. Anchors and PCA directions dominate storage."""
import argparse
from pathlib import Path
import struct

import numpy as np


def read_patches(data):
    magic, count, dim = struct.unpack_from("<4sII", data)
    if magic not in (b"KFM1", b"KFH1", b"KFI1") or not count or not dim:
        raise ValueError("invalid keyframe memory header")
    offset = 12

    def array(n, dtype):
        nonlocal offset
        values = np.frombuffer(data, dtype, n, offset)
        offset += values.nbytes
        return values

    def vectors(n):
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


def budget_patches(patches, directions, preserve_background=False):
    """Allocate a shared budget of PCA vectors using the fitted Gaussian's expected loss.

    For variance ratio t=lambda/s2, leaving this dimension at the noise floor costs
    (t-1-log(t))/2 nats. Weight by patch share within class; every class gets equal weight.
    After selection, match the trace by spreading omitted variance over residual dimensions.
    """
    if directions < 0:
        raise ValueError("direction budget must be nonnegative")
    gains = []
    for j, (_, noise, _, prior, _, lam, _) in enumerate(patches):
        ratio = lam.astype(np.float64) / noise
        gain = np.exp2(-float(prior)) * (ratio - 1 - np.log(ratio))
        gains.extend((float(v), j, i) for i, v in enumerate(gain))
    if preserve_background and gains:
        # The detection decision compares the entire foreground bank against one multi-patch background class.
        bg = [g for g in gains if patches[g[1]][0] == 80]
        fg = [g for g in gains if patches[g[1]][0] != 80]
        bg_budget = round(min(directions, len(gains)) * len(bg) / len(gains))
        chosen = sorted(bg, reverse=True)[:bg_budget] + sorted(fg, reverse=True)[:directions-bg_budget]
    else:
        chosen = sorted(gains, reverse=True)[:directions]
    keep = {(j, i) for _, j, i in chosen}
    result = []
    for j, (label, noise, logdet, prior, mu, lam, u) in enumerate(patches):
        idx = np.array([(j, i) in keep for i in range(len(lam))], bool)
        if not idx.all():
            residual = len(mu) - int(idx.sum())
            noise = ((len(mu) - len(lam)) * float(noise) + lam[~idx].sum(dtype=np.float64)) / residual
            lam, u = lam[idx], u[idx]
            logdet = np.log(lam.astype(np.float64)).sum() + residual * np.log(noise)
        result.append((label, noise, logdet, prior, mu, lam, u))
    return result


def pack(data, precision, directions=None, preserve_background=False):
    if data[:4] != b"KFM1" or precision not in ("f16", "int8"):
        raise ValueError("pack expects a float32 KFM1 export and f16 or int8 precision")
    dim, patches = read_patches(data)
    if directions is not None:
        patches = budget_patches(patches, directions, preserve_background)
    out = bytearray(struct.pack("<4sII", b"KFH1" if precision == "f16" else b"KFI1", len(patches), dim))

    def vectors(x):
        if precision == "f16":
            half = x.astype("<f2")
            if not np.isfinite(half).all():
                raise ValueError("vector exceeds float16 range")
            out.extend(half.tobytes())
        elif x.size:
            scale = np.max(np.abs(x), axis=1, keepdims=True) / 127
            scale[scale == 0] = 1
            out.extend(scale.astype("<f4").tobytes())
            out.extend(np.rint(x / scale).clip(-127, 127).astype("i1").tobytes())

    for label, s2, logdet, prior, mu, lam, u in patches:
        out.extend(struct.pack("<IIfff", label, len(lam), s2, logdet, prior))
        vectors(mu[None, :])
        out.extend(lam.tobytes())
        vectors(u)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--precision", choices=("f16", "int8"), required=True)
    cli.add_argument("--directions", type=int, help="maximum total PCA vectors across the memory")
    cli.add_argument("--preserve-background", action="store_true", help="reserve background's proportional share of the direction budget")
    args = cli.parse_args()
    packed = pack(args.source.read_bytes(), args.precision, args.directions, args.preserve_background)
    with args.destination.open("xb") as output:
        output.write(packed)
    print(f"{args.source.stat().st_size:,} -> {len(packed):,} bytes")
