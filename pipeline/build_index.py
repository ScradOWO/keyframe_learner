"""Build the image index, processing queues and VOC-style evaluation annotations from the M-OWODB split files.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

Run (after datasets are extracted under $KF_ROOT/data/raw):
    python pipeline/build_index.py

Writes under $KF_ROOT/data/index/:
  images.jsonl        one line per unique image: id, source, file, w, h, roles, gt boxes (all classes, ORE index)
  queues/{name}.txt   image ids in processing order (q0_test, q1_val, q2_t1, q3_coco); each image is in exactly one queue
  eval/Annotations/   VOC-style XML for every test and val image (what the ORE evaluator reads)
  eval/ImageSets/Main/{name}.txt   the published split lists, unchanged
  index_summary.json  counts, and the data problems found while indexing

Boxes in images.jsonl are x1 y1 x2 y2 in 0-based continuous pixels (VOC 1-based inclusive boxes are converted).
GT of every class is stored; which classes a task may learn from is decided when the memory reads the cache.
"""

import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

# Role name -> split file (unchanged ORE files). Order is the processing priority: test, then calibration, then train.
ROLE_FILES = {
    "test": "all_task_test",
    "val": "all_task_val",
    "t1_train": "t1_train",
    "t2_train": "t2_train",
    "t3_train": "t3_train",
    "t4_train": "t4_train",
    "t2_ft": "t2_ft",
    "t3_ft": "t3_ft",
    "t4_ft": "t4_ft",
}


def read_ids(name):
    """Ids from a split file, in file order, duplicates kept (the published test file has duplicate lines)."""
    with open(os.path.join(C.SPLITS, name + ".txt")) as f:
        return [l.strip() for l in f if l.strip()]


def voc_record(image_id):
    """Parse one VOC XML into (file, w, h, gt) with 0-based continuous x1 y1 x2 y2 boxes."""
    src = C.image_source(image_id)
    year = "VOC2007" if src == "voc07" else "VOC2012"
    xml_path = os.path.join(C.RAW, "VOCdevkit", year, "Annotations", image_id + ".xml")
    root = ET.parse(xml_path).getroot()
    w, h = int(root.find("size/width").text), int(root.find("size/height").text)
    gt = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        gt.append(
            {
                "box": [x1 - 1.0, y1 - 1.0, x2, y2],
                "cls": C.CLASS_INDEX[name],
                "difficult": int(obj.find("difficult").text) if obj.find("difficult") is not None else 0,
            }
        )
    return os.path.join("VOCdevkit", year, "JPEGImages", image_id + ".jpg"), w, h, gt, xml_path


def load_coco(needed, splits=("train2017", "val2017")):
    """Images and annotations for the needed COCO ids, from instances_{train,val}2017.json."""
    info, anns = {}, {}
    for split in splits:
        js = json.load(open(os.path.join(C.RAW, "coco", "annotations", f"instances_{split}.json")))
        names = {c["id"]: c["name"] for c in js["categories"]}
        for im in js["images"]:
            iid = f"{im['id']:012d}"
            if iid in needed:
                info[iid] = (os.path.join("coco", split, im["file_name"]), im["width"], im["height"])
        for a in js["annotations"]:
            iid = f"{a['image_id']:012d}"
            if iid in needed:
                x, y, w, h = a["bbox"]
                name = C.COCO_TO_ORE.get(names[a["category_id"]], names[a["category_id"]])
                anns.setdefault(iid, []).append(
                    {
                        "box": [x, y, x + w, y + h],
                        "cls": C.CLASS_INDEX[name],
                        "difficult": int(a.get("iscrowd", 0)),
                    }
                )
        del js
    return info, anns


def write_coco_xml(path, image_id, w, h, gt):
    """VOC-style XML for a COCO image. Class names are COCO spellings (the ORE evaluator maps them back); crowd = difficult."""
    rows = [
        f"<annotation><filename>{image_id}.jpg</filename><size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
    ]
    for g in gt:
        name = C.ORE_TO_COCO.get(C.CLASSES[g["cls"]], C.CLASSES[g["cls"]])
        x1, y1, x2, y2 = g["box"]
        rows.append(
            f"<object><name>{name}</name><difficult>{g['difficult']}</difficult><bndbox>"
            f"<xmin>{int(math.floor(x1)) + 1}</xmin><ymin>{int(math.floor(y1)) + 1}</ymin>"
            f"<xmax>{int(math.ceil(x2))}</xmax><ymax>{int(math.ceil(y2))}</ymax></bndbox></object>"
        )
    rows.append("</annotation>")
    open(path, "w").write("".join(rows))


def main():
    """Resolve the published lists into image records, evaluation XML and disjoint queues."""
    os.makedirs(os.path.join(C.INDEX, "queues"), exist_ok=True)
    ann_dir = os.path.join(C.INDEX, "eval", "Annotations")
    sets_dir = os.path.join(C.INDEX, "eval", "ImageSets", "Main")
    os.makedirs(ann_dir, exist_ok=True)
    os.makedirs(sets_dir, exist_ok=True)

    # Roles per image. Order of first appearance in ROLE_FILES decides the queue.
    roles, order, lists, problems = {}, [], {}, []
    for role, fname in ROLE_FILES.items():
        ids = read_ids(fname)
        lists[role] = ids
        shutil.copy(os.path.join(C.SPLITS, fname + ".txt"), os.path.join(sets_dir, fname + ".txt"))
        for i in ids:
            if i not in roles:
                roles[i] = []
                order.append(i)
            if role not in roles[i]:
                roles[i].append(role)
    for fname in ("t1_known_test", "coco_t2_test", "coco_t3_test", "coco_t4_test"):
        shutil.copy(os.path.join(C.SPLITS, fname + ".txt"), os.path.join(sets_dir, fname + ".txt"))
    dup = {r: len(v) - len(set(v)) for r, v in lists.items() if len(v) != len(set(v))}
    if dup:
        problems.append(f"duplicate lines in published split files (kept as published): {dup}")

    coco_ids = {i for i in order if C.image_source(i) == "coco"}
    coco_info, coco_gt = load_coco(coco_ids)

    records, missing = [], []
    for i in order:
        src = C.image_source(i)
        if src == "coco":
            if i not in coco_info:
                missing.append(i)
                continue
            f, w, h = coco_info[i]
            gt, xml_src = coco_gt.get(i, []), None
        else:
            try:
                f, w, h, gt, xml_src = voc_record(i)
            except FileNotFoundError:
                missing.append(i)
                continue
        records.append({"id": i, "source": src, "file": f, "w": w, "h": h, "roles": roles[i], "gt": gt})
        if "test" in roles[i] or "val" in roles[i]:
            dst = os.path.join(ann_dir, i + ".xml")
            if xml_src:
                shutil.copy(xml_src, dst)
            else:
                write_coco_xml(dst, i, w, h, gt)
    if missing:
        problems.append(
            f"{len(missing)} ids in the split files have no image or annotation (first: {missing[:5]})"
        )

    with open(os.path.join(C.INDEX, "images.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    # Queues: priority test > val > VOC train > COCO train; each unique image appears once.
    def queue(r):
        """Prioritize test and calibration images before assigning training queues."""
        if "test" in r["roles"]:
            return "q0_test"
        if "val" in r["roles"]:
            return "q1_val"
        return "q2_t1" if r["source"] != "coco" else "q3_coco"

    qs = {}
    for r in records:
        qs.setdefault(queue(r), []).append(r["id"])
    for name, ids in qs.items():
        open(os.path.join(C.INDEX, "queues", name + ".txt"), "w").write("\n".join(sorted(ids)) + "\n")

    summary = {
        "images": len(records),
        "queues": {k: len(v) for k, v in sorted(qs.items())},
        "roles": dict(Counter(r for rec in records for r in rec["roles"])),
        "gt_boxes": sum(len(r["gt"]) for r in records),
        "problems": problems,
        "ore_commit": open(os.path.join(C.SPLITS, "SOURCE_COMMIT.txt")).read().strip(),
    }
    json.dump(summary, open(os.path.join(C.INDEX, "index_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
