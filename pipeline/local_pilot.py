"""Build a local subset of the published ORE lists in the shared cache format.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from PIL import Image
import build_index as index
import common as C

ROOT = Path(C.REPO) / "datasets"
PILOT = ROOT / "ore_pilot"


def selection():
    """Sample by ID alone. Reserve the entire validation and test lists first."""
    test = set(index.read_ids("all_task_test"))
    val = set(index.read_ids("all_task_val"))
    if test & val:
        raise ValueError("calibration and test overlap")
    roles = {}
    for role in ("val", "t1_train", "t2_train", "t3_train", "t4_train"):
        ids = set(index.read_ids(index.ROLE_FILES[role])) - test
        if role != "val":
            ids -= val
        voc = sorted(i for i in ids if C.image_source(i) == "voc07")
        coco = sorted(
            (i for i in ids if C.image_source(i) == "coco"), key=lambda i: hashlib.sha256(i.encode()).digest()
        )
        for i in voc + coco[: 1000 if role == "val" else 1500]:
            roles.setdefault(i, []).append(role)
    return roles, test


def fetch(i):
    """Resume downloads by image and only publish a verified JPEG."""
    path = ROOT / "coco" / "train2017" / (i + ".jpg")
    if path.exists() or (ROOT / "coco" / "val2017" / path.name).is_file():
        return
    tmp = path.with_suffix(".part")
    for attempt in range(4):
        try:
            with urlopen(
                "https://s3.amazonaws.com/images.cocodataset.org/train2017/" + path.name, timeout=25
            ) as f:
                tmp.write_bytes(f.read())
            with Image.open(tmp) as img:
                img.load()
            tmp.replace(path)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def download():
    """Fetch only the COCO training and calibration slice."""
    roles, _ = selection()
    ids = [i for i in roles if C.image_source(i) == "coco"]
    (ROOT / "coco" / "train2017").mkdir(exist_ok=True)
    print(f"{len(ids)} COCO images", flush=True)
    with ThreadPoolExecutor(10) as pool:
        for n, _ in enumerate(pool.map(fetch, ids), 1):
            if n % 250 == 0 or n == len(ids):
                print(n, flush=True)


def proposals(roles, test):
    """Recover original image IDs, checking each cached feature against its mask."""
    import numpy as np

    result = {}
    for ds in ("voc", "coco"):
        root = ROOT / ds
        images = json.loads((root / "annotations/instances_val2017.json").read_text())["images"]
        lookup = {im["id"]: im.get("voc_id", f"{im['id']:012d}") for im in images}
        for split in ("cal", "test"):
            base = root / "feats" / (split + "_sam")
            feat = np.memmap(base.with_suffix(".f32"), mode="r", dtype="<f4").reshape(-1, C.FEAT_DIM)
            start = 0
            with base.with_suffix(".tsv").open() as rows, (root / "sam" / (split + ".jsonl")).open() as masks:
                for line in masks:
                    rec = json.loads(line)
                    iid = lookup[rec["id"]]
                    end = start + len(rec["boxes"])
                    for j, box in enumerate(rec["boxes"]):
                        row = next(rows).split()
                        if int(row[0]) != rec["id"] or int(row[-1]) != j or list(map(float, row[1:5])) != box:
                            raise ValueError(f"misaligned proposal {ds}/{iid}/{j}")
                    if iid in test or iid in roles:
                        if iid in result:
                            raise ValueError(f"duplicate image {iid}")
                        result[iid] = rec, feat[start:end]
                        if iid in test:
                            roles[iid] = ["test"]
                    start = end
                if start != len(feat) or next(rows, None):
                    raise ValueError(f"incomplete feature file {base}")
    return result


def build(device):
    """Use the published image roles and ORE XML, and encode ground truth once per image."""
    import numpy as np
    import torch
    from transformers import AutoModel
    import extract

    C.RAW = str(ROOT)
    roles, test = selection()
    props = proposals(roles, test)
    out = PILOT / "data/index"
    ann = out / "eval/Annotations"
    ann.mkdir(parents=True, exist_ok=True)
    info, gt = index.load_coco({i for i in roles if C.image_source(i) == "coco"})
    C.RAW = str(ROOT / "voc")
    # Resolve each image once and keep its split role in the index.
    queues = {q: [] for q in ("q2_t1", "q1_val", "q0_test", "q3_coco")}
    with (out / "images.jsonl").open("w") as f:
        for i, r in sorted(roles.items()):
            if i in info:
                file, w, h = info[i]
                boxes = gt.get(i, [])
            else:
                file, w, h, boxes, _ = index.voc_record(i)
                file = "voc/" + file
            if "test" in r or "val" in r:
                index.write_coco_xml(ann / (i + ".xml"), i, w, h, boxes)
                q = "q0_test" if "test" in r else "q1_val"
            else:
                q = "q2_t1" if "t1_train" in r else "q3_coco"
                boxes = [g for g in boxes if f"t{1 + g['cls'] // 20}_train" in r]
            rec = dict(id=i, roles=r, w=w, h=h, source=C.image_source(i), file=file)
            print(json.dumps(rec), file=f)
            queues[q].append((rec, boxes))
    print("images", {k: len(v) for k, v in queues.items()}, flush=True)
    # Reuse cached proposals and encode the additional labeled crops.
    model = (
        AutoModel.from_pretrained(C.DINO_MODEL, local_files_only=True, dtype=torch.float16).to(device).eval()
    )
    for q, records in queues.items():
        path = PILOT / "cache" / q
        extract.check_config(str(path), 50)
        for j in range(0, len(records), 50):
            chunk = records[j : j + 50]
            ids = [r["id"] for r, _ in chunk]
            base = str(path / f"{j // 50:06d}")
            if Path(base + ".done").exists():
                if json.loads(Path(base + ".done").read_text())["ids"] != ids:
                    raise ValueError("pilot selection changed, use a fresh cache")
                continue
            rows, crops, masks, parts = [], [], [], []
            for rec, boxes in chunk:
                i = rec["id"]
                with Image.open(ROOT / rec["file"]) as im:
                    img = im.convert("RGB")
                if img.size != (rec["w"], rec["h"]):
                    raise ValueError(f"image {i} size disagrees with metadata")
                for g in boxes:
                    rows.append([i, "G", g["cls"], g["difficult"], *g["box"], -1, -1, -1])
                    crops.append(extract.crop_u8(img, g["box"]))
            parts.append(extract.embed(model, device, crops))
            for i in ids:
                if i not in props:
                    continue
                p, features = props[i]
                parts.append(features)
                masks.append(json.dumps(dict(id=i, rle=p["rle"])))
                for k, (x, y, w, h) in enumerate(p["boxes"]):
                    rows.append([i, "P", -1, 0, x, y, x + w, y + h, p["score"][k], p["area"][k], k])
            extract.write_shard(base, rows, np.concatenate(parts), masks, {"ids": ids, "pilot": True})
            if j % 500 == 0:
                print(q, j, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("download", "build"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.step == "download":
        download()
    else:
        build(args.device)
