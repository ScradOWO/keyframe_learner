"""Random-access feature-episode archive (KFE1 / KFE2) on top of an optional frozen KFM1/KFH1/KFI1 keyframe dictionary.

Each row (RMS-normalized feature + label) becomes one independently decodable packet, the cheapest legal one: it keeps
||x - decoded||^2 / ||x||^2 <= ceiling, checked on the floats the decoder actually returns:
  0 anchor  <B mode><H patch>                       label = patch label, x ~ mu
  1 pca     <B mode><H patch><B k><k x f16 coeffs>  label = patch label, x ~ mu + c @ U[:k], 1 <= k <= 255
  2 raw16   <B mode><I label><D x f16>              escape (also used when the label has no patch)
  3 raw32   <B mode><I label><D x f32>
  4/5/6 sq1/sq2/sq4  <B mode><I label><ceil(D*b/8) bytes>   KFE2 only, dictionary-free: per-coordinate b-bit index into
        the fixed standard-normal Lloyd-Max centroids (CEN), element i in bits [i*b, i*b+b) of a little-endian stream,
        zero padding. Features are RMS 1, so no scale is stored.
Anchor/pca only use patches with the row's own label. Layout: header <4sIIf32s> (magic, rows, dim, ceiling, sha256 of the
exact dictionary file; all zeros = dictionary-free), (rows + 1) u32 payload offsets (row id = input order), packets,
crc32 of everything before. KFE1 (modes 0-3, dictionary required) stays readable and writable (encode(..., v1=True)).
The stored ceiling is the float32 at or below the requested one, so rounding never loosens the bound.

  encode(X, y, None, t) / Archive(data, None)   scalar-only, no dictionary      encode(X, y, dict_bytes, t)   hybrid

Pilot (calibration crops of train_gt only, first --rows of them; dictionary may be KFM1, KFH1 or KFI1):
  .venv/bin/python scripts/episode_codec.py [--feats datasets/coco/feats] [--memory memory.bin] [--rows 512] [--save OUT.kfe]
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import struct
import zlib

import numpy as np

from memory_format import read_patches

MAGIC1, MAGIC2 = b"KFE1", b"KFE2"
HEAD = struct.Struct("<4sIIf32s")
MODES = ("anchor", "pca", "raw16", "raw32", "sq1", "sq2", "sq4")
BITS = {4: 1, 5: 2, 6: 4}
CEILINGS = (.25, .5, .75)


# Part of the KFE2 wire format. Gaussian Lloyd–Max centroids, rounded to six decimals.
CEN = {1: np.array([-.797885, .797885]), 2: np.array([-1.510418, -.452780, .452780, 1.510418]),
       4: np.array([-2.732590, -2.069017, -1.618046, -1.256231, -.942340, -.656759, -.388048, -.128395,
                    .128395, .388048, .656759, .942340, 1.256231, 1.618046, 2.069017, 2.732590])}
MID = {b: (c[1:] + c[:-1]) / 2 for b, c in CEN.items()}


def _pack(codes, b):
    per = 8 // b
    codes = np.pad(np.asarray(codes, np.int64), (0, -len(codes) % per))
    return (codes.reshape(-1, per) << (b * np.arange(per))).sum(1).astype(np.uint8).tobytes()


def _unpack(buf, dim, b):
    per = 8 // b
    v = ((np.frombuffer(buf, np.uint8)[:, None].astype(np.int64) >> (b * np.arange(per))) & (2**b - 1)).reshape(-1)
    if v[dim:].any():
        raise ValueError("nonzero padding bits")
    return v[:dim]


def rel_err(x, y):
    x = np.asarray(x, np.float64)
    d = x - np.asarray(y, np.float64)
    return (d * d).sum(-1) / (x * x).sum(-1)


def _decode(pkt, dim, patches, nmodes=len(MODES)):
    """(label, float32 vector) of one packet; raises ValueError on any malformed packet."""
    if not pkt or pkt[0] >= nmodes:
        raise ValueError("unknown packet mode")
    mode, n = pkt[0], len(pkt)
    if mode >= 4:
        b = BITS[mode]
        if n != 5 + -(-dim * b // 8):
            raise ValueError("bad scalar packet length")
        return struct.unpack_from("<I", pkt, 1)[0], CEN[b][_unpack(pkt[5:], dim, b)].astype(np.float32)
    if mode < 2:
        if n < 3:
            raise ValueError("truncated packet")
        (j,) = struct.unpack_from("<H", pkt, 1)
        if j >= len(patches):
            raise ValueError("packet names a patch outside the dictionary")
        label, mu, u = patches[j][0], patches[j][4], patches[j][6]
        if mode == 0:
            if n != 3:
                raise ValueError("bad anchor packet length")
            return label, np.array(mu, np.float32)
        if n < 4 or not 1 <= pkt[3] <= len(u) or n != 4 + 2 * pkt[3]:
            raise ValueError("bad pca packet")
        c = np.frombuffer(pkt, "<f2", pkt[3], 4).astype(np.float32)
        if not np.isfinite(c).all():
            raise ValueError("non-finite pca coefficient")
        return label, (mu + c @ u[: len(c)]).astype(np.float32)
    width = 2 if mode == 2 else 4
    if n != 5 + width * dim:
        raise ValueError("bad raw packet length")
    v = np.frombuffer(pkt, "<f2" if width == 2 else "<f4", dim, 5).astype(np.float32)
    if not np.isfinite(v).all():
        raise ValueError("non-finite raw value")
    return struct.unpack_from("<I", pkt, 1)[0], v


def angular_limits(gallery, batch=256):
    """Offline per-row error bounds for self-retrieval by cosine. Duplicate directions can only be resolved up to ties."""
    unit = np.asarray(gallery, dtype=np.float64)
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    if not len(unit) or batch < 1 or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("angular bounds need nonzero finite vectors and a positive batch size")
    unit = unit / norms
    limits = np.empty(len(unit))
    for start in range(0, len(unit), batch):
        cosines = unit[start:start + batch] @ unit.T
        idx = np.arange(len(cosines))
        cosines[idx, start + idx] = -1
        # A relative squared error below sin(angle/2)^2 bounds directional change by angle/2.
        limits[start:start + len(idx)] = .499 * (1 - np.clip(cosines.max(axis=1), -1, 1))
    return limits


def encode(X, labels, dictionary, ceiling, v1=False, *, row_ceilings=None):
    """Archive bytes for rows X (N x D, RMS 1) with integer labels. dictionary=None: scalar-only KFE2, no dictionary.
    Otherwise bound to the exact `dictionary` file bytes: hybrid KFE2, or legacy KFE1 with v1=True."""
    X, labels = np.asarray(X), np.asarray(labels)
    if dictionary is None:
        if v1:
            raise ValueError("KFE1 needs a dictionary")
        dim, patches = (X.shape[1] if X.ndim == 2 else 0), []
    else:
        dim, patches = read_patches(dictionary)
    if len(patches) > 0xFFFF:
        raise ValueError("dictionary has more patches than a u16 id can address")
    if X.ndim != 2 or X.shape[1] != dim or not dim or not len(X) or len(X) >= 2**32 - 1:
        raise ValueError(f"expected rows of shape (N >= 1, {dim}), got {X.shape}")
    if not np.issubdtype(X.dtype, np.floating) or not np.isfinite(X).all():
        raise ValueError("features must be finite floats")
    if np.abs(np.sqrt((X.astype(np.float64) ** 2).mean(1)) - 1).max() > 1e-3:
        raise ValueError("features must be RMS-normalized (rms 1 per row)")
    if labels.shape != (len(X),) or not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() >= 2**32:
        raise ValueError("labels must be one u32 integer per row")
    if not np.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("ceiling must be a positive finite number")
    ceil = np.float32(ceiling)
    if float(ceil) > ceiling:  # float32 rounding must never loosen the requested tolerance
        ceil = np.nextafter(ceil, np.float32(0))
    if not np.isfinite(ceil) or ceil <= 0:
        raise ValueError("ceiling not representable as a positive float32")
    nmodes = 4 if v1 else len(MODES)
    by_label = {}
    for j, p in enumerate(patches):
        by_label.setdefault(p[0], []).append(j)

    limits = np.full(len(X), float(ceil))
    if row_ceilings is not None:
        bounds = np.asarray(row_ceilings, dtype=np.float64)
        if bounds.shape != limits.shape or not np.isfinite(bounds).all() or (bounds < 0).any():
            raise ValueError("expected one nonnegative finite distortion bound per row")
        limits = np.minimum(limits, bounds)
    packets = []
    for x, lab, limit in zip(X, labels.tolist(), limits):
        cands = [(5 + 2 * dim, lambda: struct.pack("<BI", 2, lab) + x.astype("<f2").tobytes()),
                 (5 + 4 * dim, lambda: struct.pack("<BI", 3, lab) + x.astype("<f4").tobytes())]
        if not v1:
            cands += [(5 + -(-dim * b // 8), lambda m=m, b=b: struct.pack("<BI", m, lab) + _pack(np.searchsorted(MID[b], x), b))
                      for m, b in BITS.items()]
        for j in by_label.get(lab, []):
            mu, u = patches[j][4], patches[j][6]
            c = ((x - mu) @ u.T).astype("<f2") if len(u) else None
            cands.append((3, lambda j=j: struct.pack("<BH", 0, j)))
            cands += [(4 + 2 * k, lambda j=j, k=k, c=c: struct.pack("<BHB", 1, j, k) + c[:k].tobytes()) for k in range(1, min(len(u), 255) + 1)]
        for _, make in sorted(cands, key=lambda t: t[0]):  # stable: cheapest size first, lower patch id on ties
            pkt = make()
            try:
                got, v = _decode(pkt, dim, patches, nmodes)
            except ValueError:  # e.g. f16 overflow
                continue
            if got == lab and rel_err(x, v) <= limit:
                packets.append(pkt)
                break
        else:
            raise ValueError("no packet meets the ceiling, not even raw32")
    offsets = np.cumsum([0] + [len(p) for p in packets])
    if offsets[-1] >= 2**32:
        raise ValueError("payload exceeds u32 offsets")
    digest = bytes(32) if dictionary is None else hashlib.sha256(dictionary).digest()
    body = HEAD.pack(MAGIC1 if v1 else MAGIC2, len(X), dim, ceil, digest) + offsets.astype("<u4").tobytes() + b"".join(packets)
    return body + struct.pack("<I", zlib.crc32(body))


class Archive:
    """Validated KFE1/KFE2 archive; row(i) decodes row i alone, without the original features.
    Dictionary-free KFE2 (zero digest) ignores `dictionary` and works with None; everything else requires the exact file."""

    def __init__(self, data, dictionary):
        data = bytes(data)
        if len(data) < HEAD.size + 8 or data[:4] not in (MAGIC1, MAGIC2):
            raise ValueError("not a KFE1/KFE2 archive")
        if zlib.crc32(data[:-4]) != struct.unpack("<I", data[-4:])[0]:
            raise ValueError("archive checksum mismatch")
        _, n, dim, self.ceiling, digest = HEAD.unpack_from(data)
        self.nmodes = 4 if data[:4] == MAGIC1 else len(MODES)
        if digest == bytes(32) and self.nmodes > 4:
            self.dim, self.patches, self.dict_bytes = dim, [], 0
        else:
            if dictionary is None:
                raise ValueError("archive needs its dictionary")
            if digest != hashlib.sha256(dictionary).digest():
                raise ValueError("archive is bound to a different dictionary file")
            self.dim, self.patches = read_patches(dictionary)
            self.dict_bytes = len(dictionary)
        end = HEAD.size + 4 * (n + 1)
        if dim != self.dim or not dim or not n or not np.isfinite(self.ceiling) or self.ceiling <= 0 or len(data) < end + 4:
            raise ValueError("invalid archive header")
        off = np.frombuffer(data, "<u4", n + 1, HEAD.size).astype(np.int64)
        if off[0] != 0 or (np.diff(off) < 3).any() or off[-1] != len(data) - end - 4:
            raise ValueError("corrupt offset index")
        self.off, self.payload = off, data[end:-4]

    def __len__(self):
        return len(self.off) - 1

    def row(self, i):
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)):
            raise TypeError("row id must be an integer")
        if not 0 <= i < len(self):
            raise IndexError(f"row id {i} outside 0..{len(self) - 1}")
        return _decode(self.payload[self.off[i] : self.off[i + 1]], self.dim, self.patches, self.nmodes)

    def decode_all(self):
        rows = [self.row(i) for i in range(len(self))]
        return np.array([r[0] for r in rows], np.int64), np.stack([r[1] for r in rows])

    def accounting(self):
        modes = np.frombuffer(self.payload, np.uint8)[self.off[:-1]]
        sizes = np.diff(self.off)
        return {"mix": {m: int((modes == k).sum()) for k, m in enumerate(MODES[: self.nmodes])}, "header": HEAD.size + 4,
                "offsets": 4 * len(self.off), "codes": int(sizes[modes < 2].sum()), "scalar": int(sizes[modes >= 4].sum()),
                "literals": int(sizes[(modes == 2) | (modes == 3)].sum())}


def save(path, data):
    with open(path, "xb") as f:  # refuse to overwrite
        f.write(data)


def load(path, dictionary_path=None):
    return Archive(Path(path).read_bytes(), None if dictionary_path is None else Path(dictionary_path).read_bytes())


def pilot(feats, memory, rows, out, scalar_out=None, self_margin=False):
    dictionary = memory.read_bytes()
    dim, _ = read_patches(dictionary)  # KFM1 (f32), KFH1 (f16) or KFI1 (int8) all work
    tsv = np.loadtxt(feats / "train_gt.tsv", delimiter="\t", ndmin=2)
    f32 = feats / "train_gt.f32"
    if f32.stat().st_size != len(tsv) * dim * 4:
        raise ValueError("train_gt .f32 and .tsv disagree")
    idx = np.flatnonzero(tsv[:, 0].astype(np.int64) % 10 == 1)[:rows]  # calibration images only
    X = np.asarray(np.memmap(f32, "<f4", "r", shape=(len(tsv), dim))[idx])
    X = X / (np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6) / dim**0.5)  # same as coco_detect.normalize
    labels = tsv[idx, 5].astype(np.int64)
    raw = len(X) * (2 * dim + 4)
    print(f"{len(X)} calibration train_gt rows, dim {dim}, {len(set(labels.tolist()))} labels | dictionary {memory.name} {len(dictionary):,} B | raw f16 + u32 labels {raw:,} B")

    def run(data, d):
        a = Archive(data, d)
        lab, Y = a.decode_all()
        assert (lab == labels).all(), "label mismatch after decode"
        err = rel_err(X, Y)
        assert err.max() <= a.ceiling
        return a, Y, f"{len(data):,} B err max {err.max():.4f} mean {err.mean():.4f}"

    bounds = angular_limits(X) if self_margin else None
    for t in CEILINGS:
        scalar = encode(X, labels, None, t, row_ceilings=bounds)
        s, _, ss = run(scalar, None)
        dv1 = encode(X, labels, dictionary, t, v1=True, row_ceilings=bounds)
        _, _, os_ = run(dv1, dictionary)
        data = encode(X, labels, dictionary, t, row_ceilings=bounds)
        h, Y, hs = run(data, dictionary)
        gain = (len(s.payload) - len(h.payload)) / len(X)  # packet bytes saved per row vs scalar-only (offsets differ only by packet sizes)
        even = f"{math.ceil(len(dictionary) / gain):,} rows" if gain > 0 else "never"
        print(f"ceiling {t}: scalar-only {ss} | keyframe+raw {os_} (+dict {len(dv1) + len(dictionary):,}) | hybrid {hs} mix {h.accounting()['mix']} "
              f"| hybrid+dict {len(data) + len(dictionary):,} B | dict amortized vs scalar after {even} (raw f16 {raw:,} B)")
        if out and t == .5:
            save(out, data)
            lab2, Y2 = load(out, memory).decode_all()
            assert (lab2 == labels).all() and np.array_equal(Y2, Y)
            print(f"saved hybrid ceiling-0.5 archive to {out} and reloaded it: identical decode")
        if scalar_out and t == .5:
            save(scalar_out, scalar)
            assert np.array_equal(load(scalar_out).decode_all()[0], labels)


if __name__ == "__main__":
    root = Path(os.environ.get("KF_DATA", Path(__file__).parent.parent / "datasets" / "coco"))
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--feats", type=Path, default=root / "feats")
    cli.add_argument("--memory", default="memory.bin", help="float32, float16 or int8 dictionary filename under --feats, or absolute path")
    cli.add_argument("--rows", type=int, default=512)
    cli.add_argument("--save", type=Path, help="write the ceiling-0.5 archive here (must not exist) and reload it")
    cli.add_argument("--save-scalar", type=Path, help="write the dictionary-free ceiling-0.5 archive here")
    cli.add_argument("--self-margin", action="store_true", help="also limit each row's distortion by its nearest gallery neighbor")
    args = cli.parse_args()
    pilot(args.feats, args.feats / args.memory, args.rows, args.save, args.save_scalar, args.self_margin)
