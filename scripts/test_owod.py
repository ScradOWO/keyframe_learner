"""Tests for owod.py (adapter) and owod_eval.py (metrics) on tiny hand-made data. Run: python3 scripts/test_owod.py
(the coco_feats.visible test runs only where torch / cv2 / transformers import, e.g. .venv/bin/python)."""
from pathlib import Path
import json, os, shutil, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import owod
from owod_eval import evaluate, load_dets


def xml(objs, w=100, h=80):
    o = "".join(f"<object><name>{n}</name><difficult>{int(d)}</difficult><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin>"
                f"<xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>" for n, b, d in objs)
    return f"<annotation><size><width>{w}</width><height>{h}</height><depth>3</depth></size>{o}</annotation>"


# official ids: a VOC image, a COCO-derived image (COCO class names), a test image
FIXTURE = {
    "000005": [("dog", (1, 1, 10, 20), False), ("person", (30, 30, 39, 39), True)],
    "000000000139": [("airplane", (1, 1, 50, 40), False), ("tv", (60, 1, 90, 30), False), ("truck", (51, 41, 70, 70), False)],
    "000000000285": [("couch", (11, 11, 40, 30), False), ("bed", (41, 31, 90, 70), False)],
}
LISTS = {"t1_train": ["000005", "000000000139"], "t2_train": ["000000000139"], "all_task_test": ["000000000285"]}


def make_root(d, fixture=FIXTURE):
    for sub in ("Annotations", "JPEGImages", os.path.join("ImageSets", "Main")):
        os.makedirs(os.path.join(d, sub))
    for i, objs in fixture.items():
        Path(d, "Annotations", f"{i}.xml").write_text(xml(objs))
        open(os.path.join(d, "JPEGImages", f"{i}.jpg"), "wb").close()
    for n, ids in LISTS.items():
        Path(d, "ImageSets", "Main", f"{n}.txt").write_text("\n".join(ids) + "\n")
    return d


def load(out):
    return json.loads(Path(out, "annotations", "instances_val2017.json").read_text())


class Adapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = make_root(os.path.join(self.tmp, "root"))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_constants_pinned(self):
        self.assertEqual(len(owod.CLASSES), 80)
        self.assertEqual(len(set(owod.CLASSES)), 80)
        self.assertEqual([owod.CLASSES[i] for i in (0, 19, 20, 40, 60, 79)], ["aeroplane", "tvmonitor", "truck", "frisbee", "bed", "bowl"])
        self.assertTrue(set(owod.ALIASES.values()) <= set(owod.VOC))
        self.assertEqual(owod.UNKNOWN_ID, 81)

    def test_alias_coords_splits(self):
        d = load(owod.prepare(self.root, "t1_train", out=os.path.join(self.tmp, "t1")))
        ids = {im["voc_id"]: im["id"] for im in d["images"]}
        self.assertEqual([n for n, i in ids.items() if i % 5 == 0], ["000000000285"])
        by = lambda i: sorted((a["category_id"], a["bbox"], a["iscrowd"]) for a in d["annotations"] if a["image_id"] == ids[i])
        # 1-based inclusive corners -> [x, y, w, h]; dog = 12, person = 15 (difficult -> iscrowd)
        self.assertEqual(by("000005"), [(12, [0.0, 0.0, 10.0, 20.0], 0), (15, [29.0, 29.0, 10.0, 10.0], 1)])
        # airplane -> aeroplane (1), tv -> tvmonitor (20), truck (21) hidden at task 1
        self.assertEqual([c for c, _, _ in by("000000000139")], [1, 20])
        # test keeps every object under its real class: couch -> sofa (18), bed (61)
        self.assertEqual([c for c, _, _ in by("000000000285")], [18, 61])
        self.assertEqual([a["area"] for a in d["annotations"] if a["category_id"] == 12], [200.0])
        self.assertEqual(d["owod"]["visible_train_ids"], list(range(1, 21)))
        d2 = load(owod.prepare(self.root, "t2_train", out=os.path.join(self.tmp, "t2")))
        again = next(im["id"] for im in d2["images"] if im["voc_id"] == "000000000139")
        self.assertEqual(again % 10 == 1, ids["000000000139"] % 10 == 1)
        self.assertEqual(sorted(a["category_id"] for a in d2["annotations"] if a["image_id"] % 5), [21])  # only task 2 classes

    def test_hidden_annotations_invariance(self):
        other = dict(FIXTURE, **{"000000000139": FIXTURE["000000000139"][:2]})  # same image without the hidden truck
        a = load(owod.prepare(self.root, "t1_train", out=os.path.join(self.tmp, "a")))
        b = load(owod.prepare(make_root(os.path.join(self.tmp, "root2"), other), "t1_train", out=os.path.join(self.tmp, "b")))
        train = lambda d: ([im for im in d["images"] if im["id"] % 5], [x for x in d["annotations"] if x["image_id"] % 5])
        self.assertEqual(train(a), train(b))

    def test_isolated_outputs(self):
        out = owod.prepare(self.root, "t1_train", out=os.path.join(self.tmp, "t1"))
        owod.prepare(self.root, "t1_train", out=out)  # same data again is fine
        with self.assertRaisesRegex(ValueError, "already holds"):
            owod.prepare(self.root, "t2_train", out=out)

    def test_missing_files_fail_clearly(self):
        with self.assertRaisesRegex(FileNotFoundError, "t3_train.txt"):
            owod.prepare(self.root, "t3_train", out=os.path.join(self.tmp, "x"))
        os.remove(os.path.join(self.root, "JPEGImages", "000005.jpg"))
        with self.assertRaisesRegex(FileNotFoundError, "000005.jpg"):
            owod.prepare(self.root, "t1_train", out=os.path.join(self.tmp, "y"))
        with self.assertRaisesRegex(ValueError, "training list"):
            owod.train_task("all_task_test")

    def test_unknown_class_name_fails(self):
        Path(self.root, "Annotations", "000005.xml").write_text(xml([("unicorn", (1, 1, 5, 5), False)]))
        with self.assertRaisesRegex(ValueError, "unicorn"):
            owod.prepare(self.root, "t1_train", out=os.path.join(self.tmp, "z"))

    def test_eval_end_to_end_with_id_mapping(self):
        out = owod.prepare(self.root, "t1_train", out=os.path.join(self.tmp, "t1"))
        p = os.path.join(self.tmp, "dets.json")
        Path(p).write_text(json.dumps([{"image_id": 5, "category_id": 18, "bbox": [10, 10, 30, 20], "score": 0.9},
                                       {"image_id": 5, "category_id": owod.UNKNOWN_ID, "bbox": [40, 30, 50, 40], "score": 0.5}]))
        r = evaluate(owod.test_gt(self.root), load_dets(p, out), 1)
        self.assertAlmostEqual(r["AP"]["sofa"], 100.0)
        self.assertEqual(r["U-recall"], 100.0)
        self.assertEqual(r["A-OSE"], 0)


A, B = "imgA", "imgB"
GT = {A: [("dog", [0, 0, 10, 10], False), ("cat", [20, 0, 10, 10], True), ("truck", [40, 0, 10, 10], False)],
      B: [("dog", [0, 0, 10, 10], False), ("person", [50, 50, 10, 10], False), ("bed", [80, 80, 10, 10], False)]}
DETS = [(A, "dog", 0.9, [0, 0, 10, 10]),       # TP
        (A, "dog", 0.8, [0, 0, 10, 10]),       # duplicate -> FP
        (A, "dog", 0.75, [40, 0, 10, 10]),     # FP on the truck: unknown at task 1 -> open-set error
        (B, "dog", 0.7, [1, 0, 10, 10]),       # IoU 90 / 110 = 0.82 -> TP
        (A, "cat", 0.5, [20, 0, 10, 10]),      # on a difficult cat -> ignored; cat has no other ground truth
        (A, "unknown", 0.4, [40, 0, 10, 10])]  # finds the truck; the bed is missed


class Metrics(unittest.TestCase):
    """Hand-worked: dog TP, FP, FP, TP of 2 -> recall .5 .5 .5 1, precision 1 .5 .33 .5.
    11-point AP = (6 x 1 + 5 x .5) / 11 = 77.27; all-point = .5 x 1 + .5 x .5 = 75."""

    def test_task1(self):
        r = evaluate(GT, DETS, 1)
        self.assertAlmostEqual(r["AP"]["dog"], 100 * 8.5 / 11)
        self.assertEqual(r["AP"]["person"], 0.0)  # ground truth, no detections
        self.assertIsNone(r["AP"]["cat"])  # only difficult ground truth: no AP, out of the means
        self.assertIsNone(r["AP"]["sheep"])  # empty class
        self.assertAlmostEqual(r["known mAP"], 100 * 8.5 / 11 / 2)
        self.assertIsNone(r["prev mAP"])
        self.assertAlmostEqual(r["cur mAP"], r["known mAP"])
        self.assertEqual(r["U-recall"], 50.0)  # truck found, bed missed
        self.assertEqual(r["A-OSE"], 1)
        self.assertAlmostEqual(r["WI"], 1 / 4)  # dog: recall closest to 0.8 is 1.0 at the 4th detection, 1 open-set error by then
        self.assertAlmostEqual(evaluate(GT, DETS, 1, use_07=False)["AP"]["dog"], 75.0)

    def test_task2_previous_current(self):
        r = evaluate(GT, DETS, 2)  # truck is now known: its box is no longer an unknown, bed still is
        self.assertEqual(r["AP"]["truck"], 0.0)
        self.assertAlmostEqual(r["prev mAP"], 100 * 8.5 / 11 / 2)
        self.assertEqual(r["cur mAP"], 0.0)
        self.assertAlmostEqual(r["known mAP"], 100 * 8.5 / 11 / 3)
        self.assertEqual(r["U-recall"], 0.0)
        self.assertEqual((r["A-OSE"], r["WI"]), (0, 0.0))

    def test_no_detections_and_bad_input(self):
        r = evaluate(GT, [], 1)
        self.assertEqual((r["known mAP"], r["U-recall"], r["A-OSE"], r["WI"]), (0.0, 0.0, 0, 0.0))
        with self.assertRaisesRegex(ValueError, "not known"):
            evaluate(GT, [(A, "truck", 1.0, [40, 0, 10, 10])], 1)
        with self.assertRaisesRegex(ValueError, "not in the evaluated"):
            evaluate(GT, [("imgZ", "dog", 1.0, [0, 0, 1, 1])], 1)


class CocoFeatsVisible(unittest.TestCase):
    def test_all_training_crops_independent_of_hidden_boxes(self):
        from unittest.mock import patch
        from PIL import Image
        import numpy as np
        import coco_feats as cf
        im = {"id": 2, "width": 160, "height": 120, "file_name": "a.jpg"}
        boxes = [(0, 0, 40, 40), (80, 0, 40, 40), (8, 8, 22, 22)]
        anns = [dict(category_id=c, bbox=b, area=b[2]*b[3], iscrowd=0) for c, b in zip((1, 21), boxes)]
        with tempfile.TemporaryDirectory() as root, patch.object(cf, "ROOT", root), patch.object(cf, "proposals", return_value=boxes):
            os.mkdir(os.path.join(root, "val2017"))
            Image.new("RGB", (160, 120)).save(os.path.join(root, "val2017", "a.jpg"))
            def crops(objects):
                visible = cf.visible(objects, "train", {"visible_train_ids": [1]})
                return cf.image_job((im, visible, "train", {1: 0}, cf.KINDS))
            _, before, x = crops(anns[:1])
            _, after, y = crops(anns)
            self.assertEqual({r[0] for r in before}, {"gt", "pos", "bg", "hneg", "part"})
            self.assertEqual(before, after)
            np.testing.assert_array_equal(x, y)

    def test_filter(self):
        try:
            from coco_feats import visible
        except ImportError as e:
            self.skipTest(f"coco_feats needs torch / cv2 / transformers: {e}")
        anns = [{"category_id": 1}, {"category_id": 21}]
        ow = {"visible_train_ids": list(range(1, 21))}
        self.assertEqual(visible(anns, "train", ow), [{"category_id": 1}])
        self.assertEqual(visible(anns, "test", ow), anns)
        self.assertEqual(visible(anns, "train", None), anns)  # legacy COCO / VOC data unchanged


if __name__ == "__main__":
    unittest.main()
