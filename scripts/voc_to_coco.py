"""PASCAL VOC 2007 in the COCO layout the scripts read, for the VOC pilot (the project plan's first milestone).

Writes datasets/voc/annotations/instances_val2017.json and links datasets/voc/val2017 -> VOCdevkit/VOC2007/JPEGImages,
so coco_feats.py, sam_props.py, coco_detect.py and the Rust memory run unchanged with KF_DATA=datasets/voc
(and KF_FEATS=datasets/voc/feats for the Rust side).

Image ids carry the split the scripts read from them:
  VOC 2007 test     -> ids 5, 10, 15, ...      (id % 5 == 0 = test)
  VOC 2007 trainval -> ids not divisible by 5  (id % 10 == 1 = calibration, about 1 in 8; the rest = train)
Classes: the 20 VOC classes, category ids 1..20 in the standard VOC order (= labels 0..19; background stays 80).
"difficult" objects become iscrowd=1, so COCOeval ignores them as VOC's own evaluation does, and no background crop
is taken over them.

Run: python3 scripts/voc_to_coco.py   (after extracting VOCtrainval_06-Nov-2007.tar and VOCtest_06-Nov-2007.tar
into datasets/voc/)
"""
import json, os
import xml.etree.ElementTree as ET

ROOT = os.path.join(os.path.dirname(__file__), "..", "datasets", "voc")
VOC = os.path.join(ROOT, "VOCdevkit", "VOC2007")
CLASSES = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
           "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]


def ids(name):
    return open(os.path.join(VOC, "ImageSets", "Main", f"{name}.txt")).read().split()


def train_ids():
    i = 0
    while True:
        i += 1
        if i % 5:
            yield i


def main():
    images, anns = [], []
    new = dict(zip(ids("test"), range(5, 10**9, 5)))
    new.update(zip(ids("trainval"), train_ids()))
    for name, iid in sorted(new.items(), key=lambda t: t[1]):
        root = ET.parse(os.path.join(VOC, "Annotations", f"{name}.xml")).getroot()
        size = root.find("size")
        images.append({"id": iid, "file_name": f"{name}.jpg", "width": int(size.find("width").text), "height": int(size.find("height").text), "voc_id": name})
        for o in root.findall("object"):
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            x, y, w, h = x1 - 1, y1 - 1, x2 - x1 + 1, y2 - y1 + 1  # VOC boxes are 1-based, inclusive
            difficult = o.find("difficult") is not None and o.find("difficult").text == "1"
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": CLASSES.index(o.find("name").text) + 1, "bbox": [x, y, w, h],
                         "area": w * h, "iscrowd": int(difficult), "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]})
    os.makedirs(os.path.join(ROOT, "annotations"), exist_ok=True)
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    json.dump({"images": images, "annotations": anns, "categories": cats}, open(os.path.join(ROOT, "annotations", "instances_val2017.json"), "w"))
    link = os.path.join(ROOT, "val2017")
    if not os.path.exists(link):
        os.symlink(os.path.join("VOCdevkit", "VOC2007", "JPEGImages"), link)
    test = sum(im["id"] % 5 == 0 for im in images)
    cal = sum(im["id"] % 10 == 1 for im in images)
    assert test == len(ids("test")) and len(images) == len(new) == len(ids("test")) + len(ids("trainval"))  # splits disjoint, none lost
    print(f"{len(images)} images: test {test}, calibration {cal}, train {len(images) - test - cal} | {len(anns)} objects ({sum(a['iscrowd'] for a in anns)} difficult)")


if __name__ == "__main__":
    main()
