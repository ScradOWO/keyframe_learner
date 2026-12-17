"""Atharva Keskar, Romit Basak, Darshan Kedari · 2026-12-15 · CS 7170 Advanced Perception
Load COCO crop features and compute per-class costs in bits from the saved keyframes.
"""

import hashlib
import os

import numpy as np
import torch
from memory_format import read_patches

FEATS = os.environ.get("COCO_FEATS_OUT", "datasets/coco/feats")
BG = NC = 80
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def observed_classes(labels, eligible):
    """Exclude classes without training examples from the current task's classifiers."""
    return [c for c in sorted(eligible) if (labels == c).any()]


def load_memory(path=os.path.join(FEATS, "memory.bin"), device=None, expected_hash=None):
    """Load the local PPCA parameters and pad directions for batched scoring."""
    dev = device or DEV
    with open(path, "rb") as f:
        data = f.read()
    if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"{path}: memory differs from the calibrated dictionary")
    D, kfs = read_patches(data)
    K = len(kfs)
    R = max(k[5].shape[0] for k in kfs)
    U = np.zeros((K, R, D), np.float32)
    L = np.ones((K, R), np.float32)
    for i, k in enumerate(kfs):
        U[i, : len(k[5])] = k[6]
        L[i, : len(k[5])] = k[5]
    t = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
    m = dict(
        label=np.array([k[0] for k in kfs]),
        s2=t([k[1] for k in kfs]),
        logdet=t([k[2] for k in kfs]),
        prior=t([k[3] for k in kfs]),
        mu=t(np.stack([k[4] for k in kfs])),
        U=t(U),
        lam=t(L),
    )
    m["mu2"] = (m["mu"] ** 2).sum(1)
    m["umu"] = torch.einsum("krd,kd->kr", m["U"], m["mu"])
    m["obj"] = torch.tensor(m["label"] != BG, device=dev)
    return m


def normalize(x, device=None):
    """Feature preprocessing shared by training, eval and demo: rescale each row to RMS 1. Stays on a tensor's own device."""
    x = torch.as_tensor(x, device=device or (x.device if torch.is_tensor(x) else DEV), dtype=torch.float32)
    return x / (x.norm(dim=1, keepdim=True).clamp_min(1e-6) / x.shape[1] ** 0.5)  # same as coco_read in Rust


@torch.no_grad()
def bits(m, X, chunk=2048):
    """Code length of every row of X under every keyframe, in bits (N x K). Same formula as Kf::bits."""
    out = []
    for i in range(0, len(X), chunk):
        x = X[i : i + chunk]
        res = (x**2).sum(1, keepdim=True) - 2 * x @ m["mu"].T + m["mu2"]
        c = torch.einsum("nd,krd->nkr", x, m["U"]) - m["umu"]
        res = (res - (c**2).sum(2)).clamp_min(0)
        nll = 0.5 * ((c**2 / m["lam"]).sum(2) + res / m["s2"] + m["logdet"]) / np.log(2)
        out.append(nll + m["prior"])
    return torch.cat(out)


def class_bits(m, X, chunk=2048):
    """(N x 80 bits under each object class's cheapest keyframe, N bits under the cheapest background keyframe),
    reduced chunk by chunk so N x K never sits in memory at once."""
    if not len(X):
        return np.empty((0, NC), np.float32), np.empty(0, np.float32)
    dev = m["mu"].device
    lab = torch.as_tensor(np.asarray(m["label"]), device=dev)
    L, Bg = [], []
    for i in range(0, len(X), chunk):
        B = bits(m, X[i : i + chunk])
        per = torch.full((len(B), NC), float("inf"), device=dev)
        per.scatter_reduce_(1, lab[m["obj"]].expand(len(B), -1), B[:, m["obj"]], "amin")
        L.append(per.cpu())
        Bg.append(B[:, ~m["obj"]].min(1).values.cpu())
    return torch.cat(L).numpy(), torch.cat(Bg).numpy()


def read(name):
    """Load aligned feature vectors and box labels."""
    fpath = os.path.join(FEATS, name + ".f32")
    X = (
        np.memmap(fpath, "<f4", "c")
        if name.endswith("_sam") and os.path.getsize(fpath)
        else np.fromfile(fpath, "<f4")
    )
    path = os.path.join(FEATS, name + ".tsv")
    cols = 8 if name.endswith("_sam") else 6
    rows = np.loadtxt(path, delimiter="\t", ndmin=2) if os.path.getsize(path) else np.empty((0, cols))
    if X.size != len(rows) * 768:
        raise ValueError(f"{name}: .f32 and .tsv disagree")
    return X.reshape(len(rows), 768), rows


def is_cal(rows):
    """Reserve training images whose numeric ID ends in 1 for calibration."""
    return rows[:, 0].astype(int) % 10 == 1
