"""M-OWODB (ORE's open-world split of PASCAL VOC 07+12 and COCO) in the COCO layout the other scripts read.

Provenance: the class names, the 4 x 20 task order and the COCO-to-VOC name aliases below follow ORE
(Joseph et al., CVPR 2021, github.com/JosephKJ/OWOD, detectron2/data/datasets/pascal_voc.py).
The list names follow detectron2/data/datasets/builtin.py.

Input: the official merged dataset in VOC layout, ROOT/{Annotations/*.xml, JPEGImages/*.jpg, ImageSets/Main/*.txt}
with t1_train, t2_train, t2_ft, t3_train, t3_ft, t4_train, t4_ft and all_task_test. Nothing is downloaded: a missing
list, XML or JPEG stops the run and names the file.

Run: python3 scripts/owod.py ROOT t1_train [--test all_task_test] [--out DIR]
then KF_DATA=DIR COCO_SPLITS=train .venv/bin/python scripts/coco_feats.py and
cargo run --release -- manifold owod OUTPUT_DIR T1_FEATS [T2_FEATS ...].
DIR (default datasets/owod/<train list>) holds one training list only; preparing another list there is refused.

What the training crops see (ORE's loader rules; the hidden objects are simply absent from the training images in the
JSON, so every crop kind in coco_feats.py, background and proposals included, is chosen without them):
  tK_train  task K's 20 classes (earlier and later classes removed)
  tK_ft     every class known by task K (ORE's balanced fine-tuning set)
Test images keep every object under its real class; owod_eval.py turns classes after task K into "unknown".

Ids (adapter): official ids are strings (VOC 2008_000123, COCO 000000000139), so images get new integer ids that carry
the split the scripts read: test list -> 5, 10, 15, ...; training list -> the other ids, of which id % 10 == 1 (1 in 8)
is the project's calibration split. A stable hash of the official id determines membership across tasks and list order.
Each image keeps its official id as "voc_id".
Labels: category_id = 1 + position in CLASSES, so coco_feats.py labels 0..79 are in task order
(task K = labels 20(K-1) .. 20K-1) and background stays 80. Boxes: VOC 1-based inclusive -> x = xmin - 1,
w = xmax - xmin + 1 (as voc_to_coco.py). "difficult" -> iscrowd = 1.
"""
import argparse, itertools, json, os, re, zlib
from pathlib import Path
import xml.etree.ElementTree as ET

VOC = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
       "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
T2 = ["truck", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "elephant", "bear", "zebra", "giraffe",
      "backpack", "umbrella", "handbag", "tie", "suitcase", "microwave", "oven", "toaster", "sink", "refrigerator"]
T3 = ["frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
      "tennis racket", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"]
T4 = ["bed", "toilet", "laptop", "mouse", "remote", "keyboard", "cell phone", "book", "clock", "vase", "scissors", "teddy bear",
      "hair drier", "toothbrush", "wine glass", "cup", "fork", "knife", "spoon", "bowl"]
CLASSES = VOC + T2 + T3 + T4
TASKS = {1: VOC, 2: T2, 3: T3, 4: T4}
# COCO names of the 6 VOC classes that COCO spells differently (the COCO-derived XMLs use them)
ALIASES = {"airplane": "aeroplane", "dining table": "diningtable", "motorcycle": "motorbike", "potted plant": "pottedplant",
           "couch": "sofa", "tv": "tvmonitor"}
UNKNOWN_ID = len(CLASSES) + 1  # category_id of "unknown" boxes in detection files for owod_eval.py


def known(task):
    return CLASSES[: 20 * task]


def train_task(name):
    """(task, classes visible in its training images) for an official training list name."""
    m = re.fullmatch(r"t([1-4])_(train|ft)", name)
    if not m:
        raise ValueError(f"{name!r} is not an M-OWODB training list (t1_train, t2_train, t2_ft, ..., t4_ft)")
    k = int(m[1])
    return k, TASKS[k] if m[2] == "train" else known(k)


def read_list(root, name):
    path = os.path.join(root, "ImageSets", "Main", f"{name}.txt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing split file {path} (the official ORE M-OWODB lists; nothing is downloaded)")
    return list(dict.fromkeys(Path(path).read_text().split()))


def read_xml(path):
    """(width, height, [(class, [x, y, w, h], difficult)]) of one VOC XML, class names through ALIASES."""
    try:
        r = ET.parse(path).getroot()
        W, H = (int(float(r.find("size").find(k).text)) for k in ("width", "height"))
        objs = []
        for o in r.findall("object"):
            name = o.find("name").text.strip()
            name = ALIASES.get(name, name)
            if name not in CLASSES:
                raise ValueError(f"class {name!r} is not an M-OWODB class")
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            d = o.find("difficult")
            objs.append((name, [x1 - 1, y1 - 1, x2 - x1 + 1, y2 - y1 + 1], d is not None and d.text.strip() == "1"))
    except (AttributeError, TypeError, ValueError, ET.ParseError) as e:
        raise ValueError(f"{path}: {e}") from e
    return W, H, objs


def test_gt(root, test_list="all_task_test"):
    """{official id: objects} of a test list, for owod_eval.py."""
    ids = read_list(root, test_list)
    xml = [os.path.join(root, "Annotations", f"{i}.xml") for i in ids]
    missing = [p for p in xml if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} annotation files missing, e.g. {missing[:3]}")
    return {i: read_xml(p)[2] for i, p in zip(ids, xml)}


def prepare(root, train_list, test_list="all_task_test", out=None):
    task, visible = train_task(train_list)
    out = out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets", "owod", train_list)
    train, test = read_list(root, train_list), read_list(root, test_list)
    both = set(train) & set(test)
    if both:
        raise ValueError(f"{train_list} and {test_list} share {len(both)} images, e.g. {sorted(both)[:3]}")
    missing = [p for i in train + test for p in (os.path.join(root, "Annotations", f"{i}.xml"), os.path.join(root, "JPEGImages", f"{i}.jpg"))
               if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing, e.g. {missing[:3]}")
    owod = {"task": task, "train_list": train_list, "test_list": test_list, "root": os.path.abspath(root),
            "known": known(task), "visible_train": visible, "visible_train_ids": [CLASSES.index(c) + 1 for c in visible]}
    path = os.path.join(out, "annotations", "instances_val2017.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f).get("owod") or {}
        if any(old.get(k) != owod[k] for k in ("task", "train_list", "test_list", "root")):
            raise ValueError(f"{out} already holds other data ({old.get('train_list')} / {old.get('test_list')}); use another --out")
    ids = dict(zip(test, itertools.count(5, 5)))
    cal_ids = itertools.count(1, 10)
    learn_ids = (i for i in itertools.count(2) if i % 5 and i % 10 != 1)
    for name in train:
        ids[name] = next(cal_ids if zlib.crc32(name.encode()) % 8 == 0 else learn_ids)
    vis, images, anns = set(visible), [], []
    for name, iid in sorted(ids.items(), key=lambda t: t[1]):
        W, H, objs = read_xml(os.path.join(root, "Annotations", f"{name}.xml"))
        images.append({"id": iid, "file_name": f"{name}.jpg", "width": W, "height": H, "voc_id": name})
        for c, (x, y, w, h), diff in objs:
            if iid % 5 == 0 or c in vis:  # training images: hidden classes are dropped here, before any crop is chosen
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": CLASSES.index(c) + 1, "bbox": [x, y, w, h], "area": w * h,
                             "iscrowd": int(diff), "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    link = os.path.join(out, "val2017")
    if os.path.lexists(link) and os.path.realpath(link) != os.path.realpath(os.path.join(root, "JPEGImages")):
        raise ValueError(f"{link} points at another image collection")
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(os.path.join(root, "JPEGImages")), link)
    with open(path, "w") as f:
        json.dump({"images": images, "annotations": anns, "categories": cats, "owod": owod}, f)
    print(f"{out}: task {task}, {train_list} {len(train)} images ({sum(i % 10 == 1 for i in ids.values())} calibration), "
          f"{test_list} {len(test)} images | {len(anns)} objects | training sees {len(visible)} classes")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root", help="official merged dataset in VOC layout")
    p.add_argument("train_list", help="t1_train, t2_train, t2_ft, ...")
    p.add_argument("--test", default="all_task_test")
    p.add_argument("--out")
    a = p.parse_args()
    prepare(a.root, a.train_list, a.test, a.out)
