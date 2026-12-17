"""SAM proposals and frozen DINOv2 features for one queue of images, in resumable shards.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

    python pipeline/extract.py --queue q0_test [--worker 0 --workers 8] [--limit-shards N]

Per image: SAM ViT-B automatic masks -> boxes (masks kept as RLE); DINOv2 ViT-B/14 (frozen, fp16, standard sRGB crops)
-> 768-d CLS feature for every proposal box and every ground-truth box. Output layout: docs/cache_format.md.

Resumable: images are grouped into shards of --shard-size ids (sorted queue order). A shard is written to temporary
files and marked finished by a `.done` file written last, so a killed job loses at most the shard in progress and a
rerun skips every finished shard. Several workers share a queue by taking shards k with k % workers == worker.
With --dynamic, any number of workers on any GPUs share the queue instead: each one claims its next unfinished shard
with a `.claim` file just before starting it, so faster GPUs simply take more shards.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROW_COLS = ["image_id", "kind", "label", "difficult", "x1", "y1", "x2", "y2", "sam_iou", "area", "mask"]


def local_or_hub(name):
    """Weights folder under $KF_ROOT/weights if downloaded there (compute nodes may be offline), else the hub id."""
    p = os.path.join(C.WEIGHTS, name.split("/")[-1])
    return p if os.path.isdir(p) else name


def load_models(device, sam_fp16, points_per_batch=64):
    """SAM mask-generation pipeline and the frozen DINOv2 encoder (fp16)."""
    import torch
    from transformers import AutoModel, pipeline

    gen = pipeline(
        "mask-generation",
        model=local_or_hub(C.SAM_MODEL),
        device=device,
        points_per_batch=points_per_batch,
        dtype=torch.float16 if sam_fp16 else torch.float32,
    )
    dino = AutoModel.from_pretrained(local_or_hub(C.DINO_MODEL), dtype=torch.float16).to(device).eval()
    return gen, dino


def crop_u8(img, box):
    """Square crop around an x1 y1 x2 y2 box with 10% context, bicubic resize to 224 (sRGB, uint8 HWC)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx, cy, s = x1 + w / 2, y1 + h / 2, max(w, h) * (1 + 2 * C.CROP_CONTEXT)
    left, top = int(round(cx - s / 2)), int(round(cy - s / 2))
    side = max(1, int(round(s)))
    return np.asarray(
        img.crop((left, top, left + side, top + side)).resize((C.CROP_SIDE, C.CROP_SIDE), Image.BICUBIC),
        dtype=np.uint8,
    )


def embed(dino, device, crops):
    """DINOv2 CLS feature (post-layernorm pooler output) of uint8 crops, as float16 rows."""
    import torch

    mean = torch.tensor(C.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(C.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), 256):
            x = (
                torch.from_numpy(np.stack(crops[i : i + 256]))
                .to(device)
                .permute(0, 3, 1, 2)
                .float()
                .div_(255)
                .sub_(mean)
                .div_(std)
                .half()
            )
            out.append(dino(pixel_values=x).pooler_output.half().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, C.FEAT_DIM), np.float16)


def sam_proposals(gen, img):
    """SAM masks as a list of (box x1 y1 x2 y2, predicted IoU, area px, RLE counts string); small boxes dropped."""
    from pycocotools import mask as mask_util

    out = gen(
        img,
        points_per_side=C.SAM_POINTS_PER_SIDE,
        pred_iou_thresh=C.SAM_PRED_IOU_THRESH,
        stability_score_thresh=C.SAM_STABILITY_THRESH,
    )
    props = []
    for mk, sc in zip(out["masks"], out["scores"]):
        mk = np.asarray(mk, bool)
        ys, xs = np.nonzero(mk)
        if len(xs) == 0:
            continue
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        w, h = x2 - x1, y2 - y1
        if w * h < C.MIN_BOX_AREA or w <= C.MIN_BOX_SIDE or h <= C.MIN_BOX_SIDE:
            continue
        rle = mask_util.encode(np.asfortranarray(mk.astype(np.uint8)))
        props.append(((x1, y1, x2, y2), float(sc), int(mk.sum()), rle["counts"].decode()))
    return props


def process_shard(recs, gen, dino, device):
    """Rows, features and RLE lines for one shard of index records."""
    rows, feats, rle_lines, mismatch = [], [], [], []
    t_sam = t_dino = 0.0
    for rec in recs:
        with Image.open(os.path.join(C.RAW, rec["file"])) as im:
            img = im.convert("RGB")
        if img.size != (rec["w"], rec["h"]):
            mismatch.append(rec["id"])
        t0 = time.time()
        props = sam_proposals(gen, img)
        t_sam += time.time() - t0
        boxes = [p[0] for p in props] + [tuple(g["box"]) for g in rec["gt"]]
        t0 = time.time()
        feats.append(embed(dino, device, [crop_u8(img, b) for b in boxes]))
        t_dino += time.time() - t0
        for j, (b, sc, area, _) in enumerate(props):
            rows.append([rec["id"], "P", -1, 0, *b, round(sc, 4), area, j])
        for g in rec["gt"]:
            rows.append([rec["id"], "G", g["cls"], g["difficult"], *g["box"], -1, -1, -1])
        rle_lines.append(
            json.dumps({"id": rec["id"], "h": rec["h"], "w": rec["w"], "rle": [p[3] for p in props]})
        )
    F = np.concatenate(feats) if feats else np.zeros((0, C.FEAT_DIM), np.float16)
    return rows, F, rle_lines, mismatch, t_sam, t_dino


def write_shard(base, rows, F, rle_lines, info):
    """Write a shard's files under temporary names, rename them, and write `.done` last."""
    assert len(rows) == len(F)
    assert np.isfinite(F.astype(np.float32)).all(), "non-finite feature"
    tsv = "\n".join(
        "\t".join(
            f"{v:.2f}" if isinstance(v, float) and k in (4, 5, 6, 7) else str(v) for k, v in enumerate(r)
        )
        for r in rows
    )
    parts = {
        ".feat.f16": ("wb", np.ascontiguousarray(F, dtype="<f2").tobytes()),
        ".rows.tsv": ("w", tsv + ("\n" if rows else "")),
        ".rle.jsonl": ("w", "\n".join(rle_lines) + "\n"),
        ".done": ("w", json.dumps(info)),
    }  # last: its presence marks the shard finished
    for ext, (mode, payload) in parts.items():
        with open(base + ext + ".tmp", mode) as f:
            f.write(payload)
        os.replace(base + ext + ".tmp", base + ext)


def claim_shard(base, stale_sec, owner):
    """Try to take shard `base` for this worker. Returns False if it is finished or claimed by a live worker.

    The claim file is created with O_EXCL, so only one worker can hold it. A claim older than stale_sec belongs to a
    worker that was killed mid-shard; it is renamed away first (only one renamer can win) and then claimed again."""
    if os.path.exists(base + ".done"):
        return False
    path = base + ".claim"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            if time.time() - os.path.getmtime(path) < stale_sec:
                return False
            os.rename(path, f"{path}.stale.{owner}")
            os.remove(f"{path}.stale.{owner}")
        except FileNotFoundError:
            return False  # another worker finished it or took over the stale claim first
        return claim_shard(base, stale_sec, owner)
    with os.fdopen(fd, "w") as f:
        f.write(owner)
    if os.path.exists(base + ".done"):  # finished between the first check and the claim
        os.remove(path)
        return False
    return True


def check_config(qdir, shard_size):
    """Pin the extraction settings in the queue folder; refuse to mix settings in one cache."""
    cfg = {
        "sam": C.SAM_MODEL,
        "dino": C.DINO_MODEL,
        "points_per_side": C.SAM_POINTS_PER_SIDE,
        "pred_iou_thresh": C.SAM_PRED_IOU_THRESH,
        "stability_thresh": C.SAM_STABILITY_THRESH,
        "min_box_area": C.MIN_BOX_AREA,
        "min_box_side": C.MIN_BOX_SIDE,
        "crop_side": C.CROP_SIDE,
        "crop_context": C.CROP_CONTEXT,
        "shard_size": shard_size,
        "row_cols": ROW_COLS,
        "feat_dtype": "float16",
    }
    p = os.path.join(qdir, "config.json")
    if os.path.exists(p):
        with open(p) as f:
            old = json.load(f)
        if old != cfg:
            sys.exit(
                f"{p} differs from the current settings; use a new cache folder instead of mixing settings."
            )
    else:
        os.makedirs(qdir, exist_ok=True)
        with open(p, "w") as f:
            json.dump(cfg, f, indent=1)


def main():
    """Claim pending shards, encode their crops and mark completed writes."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--worker", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument(
        "--limit-shards", type=int, default=10**9, help="stop after this many shards by this worker"
    )
    ap.add_argument("--sam-fp16", action="store_true")
    ap.add_argument(
        "--points-per-batch",
        type=int,
        default=64,
        help="SAM prompt points per forward pass (speed vs memory)",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--cache-suffix", default="", help="write to cache/<queue><suffix> (timing and smoke tests)"
    )
    ap.add_argument(
        "--shard-list",
        default=None,
        help="file with one shard number per line: process only these (then split by --worker/--workers)",
    )
    ap.add_argument(
        "--dynamic",
        action="store_true",
        help="ignore --worker/--workers and claim unfinished shards one at a time (mixed GPUs, extra jobs)",
    )
    ap.add_argument(
        "--time-budget-min",
        type=float,
        default=None,
        help="do not start a shard that would likely end after this many minutes (set below the job's limit)",
    )
    ap.add_argument(
        "--stale-claim-min", type=float, default=30, help="a claim older than this is from a killed worker"
    )
    a = ap.parse_args()
    t_job = time.time()

    with open(os.path.join(C.INDEX, "queues", a.queue + ".txt")) as f:
        ids = [l.strip() for l in f if l.strip()]
    index = {}
    with open(os.path.join(C.INDEX, "images.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            index[r["id"]] = r
    qdir = os.path.join(C.CACHE, a.queue + a.cache_suffix)
    check_config(qdir, a.shard_size)
    shards = [ids[i : i + a.shard_size] for i in range(0, len(ids), a.shard_size)]
    if a.shard_list:
        # a teammate's bundle: a fixed list of shards, shared out among this list's workers by position
        with open(a.shard_list) as f:
            listed = sorted(int(l) for l in f if l.strip())
        assert all(0 <= k < len(shards) for k in listed), "shard list does not match this queue"
        mine = listed if a.dynamic else [k for i, k in enumerate(listed) if i % a.workers == a.worker]
    else:
        mine = (
            list(range(len(shards)))
            if a.dynamic
            else [k for k in range(len(shards)) if k % a.workers == a.worker]
        )
    todo = [k for k in mine if not os.path.exists(os.path.join(qdir, f"{k:06d}.done"))]
    who = "dynamic worker" if a.dynamic else f"worker {a.worker}/{a.workers}"
    print(
        f"{a.queue}: {len(ids)} images, {len(shards)} shards; {who} owns {len(mine)}, {len(todo)} left",
        flush=True,
    )
    if not todo:
        return
    gen, dino = load_models(a.device, a.sam_fp16, a.points_per_batch)
    t_start = time.time()
    owner = f"{os.uname().nodename}:{os.getpid()}:{os.environ.get('SLURM_JOB_ID', '-')}"
    n, slowest = 0, 0.0
    for k in todo:
        # section: pick the next shard, stopping at the shard limit or before running past the time budget
        if n >= a.limit_shards:
            break
        if a.time_budget_min and (time.time() - t_job + 1.2 * slowest) / 60 > a.time_budget_min:
            print(f"stopping: the next shard would likely run past {a.time_budget_min:.0f} min", flush=True)
            break
        base = os.path.join(qdir, f"{k:06d}")
        if a.dynamic and not claim_shard(base, a.stale_claim_min * 60, owner):
            continue
        n += 1
        t0 = time.time()
        rows, F, rle, mism, t_sam, t_dino = process_shard([index[i] for i in shards[k]], gen, dino, a.device)
        info = {
            "shard": k,
            "images": len(shards[k]),
            "rows": len(rows),
            "proposals": sum(r[1] == "P" for r in rows),
            "gt": sum(r[1] == "G" for r in rows),
            "sec": round(time.time() - t0, 1),
            "sec_sam": round(t_sam, 1),
            "sec_dino": round(t_dino, 1),
            "size_mismatch": mism,
            "host": os.uname().nodename,
            "gpu": __import__("torch").cuda.get_device_name(0) if a.device == "cuda" else "cpu",
        }
        write_shard(base, rows, F, rle, info)
        if a.dynamic:
            os.remove(base + ".claim")
        slowest = max(slowest, time.time() - t0)
        print(
            f"shard {k:06d} ({n}/{min(len(todo), a.limit_shards)}): {info['images']} img, {info['proposals']} props, "
            f"{info['sec'] / info['images']:.2f} s/img (sam {t_sam / info['images']:.2f}, dino {t_dino / info['images']:.2f})",
            flush=True,
        )
    print(f"worker done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
