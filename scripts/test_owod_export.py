"""open_world.export -> owod_eval on a hand-made 3-image M-OWODB test set, and the tune fold fix.
Run: .venv/bin/python scripts/test_owod_export.py   (needs torch, pycocotools; the pipeline pieces that need a real memory /
SAM files are replaced by tiny fixed ones, everything else is the real exporter, shared pipeline and evaluator)."""
from pathlib import Path
import json, os, shutil, sys, tempfile, types, unittest
from unittest import mock
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import torch
    from pycocotools import mask as mask_util
    import open_world as ow
except ImportError as e:
    raise unittest.SkipTest(f"needs the .venv: {e}")
import owod
from owod_eval import evaluate, load_dets
from test_owod import xml

W, H = 100, 80
TEST = {  # official ids in list order -> ids 5, 10, 15
    "t_a": [("dog", (1, 1, 40, 40), False), ("truck", (51, 1, 90, 40), False)],  # truck is unknown at task 1
    "t_b": [("cat", (1, 1, 30, 30), False), ("bed", (51, 41, 90, 80), False)],  # no SAM masks at all
    "t_c": [("couch", (11, 11, 40, 40), False)],
}


def rle(x, y, w, h):
    m = np.zeros((H, W), np.uint8)
    m[y:y + h, x:x + w] = 1
    return mask_util.encode(np.asfortranarray(m))["counts"].decode()


def rec(i, boxes):
    return {"id": i, "boxes": boxes, "score": [0.9] * len(boxes), "area": [w * h for _, _, w, h in boxes], "rle": [rle(*b) for b in boxes]}


# SAM masks per image id, and per mask (dog / unknown / sofa) the label, cheapest known bits and bits saved over background
RECS = {5: rec(5, [[0, 0, 40, 40], [50, 0, 40, 40]]), 10: rec(10, []), 15: rec(15, [[10, 10, 30, 30]])}
SCORES = {5: [(11, 10.0, 50.0), (0, 500.0, -20.0)], 10: [], 15: [(17, 5.0, 40.0)]}  # t_nov = 100: only the 500-bit mask is novel


def patched_sam_load(recs, feats=None):  # feats: the records the feature rows were made from, if not `recs`
    def load(split):
        assert split == "test"
        rows = [(i, *map(float, b), -1, 0.9, j) for i, r in sorted((feats or recs).items()) for j, b in enumerate(r["boxes"])]
        return np.ones((len(rows), 3), np.float32), np.array(rows, float).reshape(-1, 8), dict(recs)
    return load


def patched_score(order):
    def score(m, Xn):
        s = np.array([t for i in order for t in SCORES[i]])
        return s[:, 0].astype(int), s[:, 1], s[:, 2]
    return score


class Export(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        root = os.path.join(self.tmp, "root")
        for sub in ("Annotations", "JPEGImages", os.path.join("ImageSets", "Main")):
            os.makedirs(os.path.join(root, sub))
        for n, objs in {"t_tr": [("dog", (1, 1, 5, 5), False)], **TEST}.items():
            Path(root, "Annotations", f"{n}.xml").write_text(xml(objs, W, H))
            open(os.path.join(root, "JPEGImages", f"{n}.jpg"), "wb").close()
        for n, ids in {"t1_train": ["t_tr"], "all_task_test": list(TEST)}.items():
            Path(root, "ImageSets", "Main", f"{n}.txt").write_text("\n".join(ids) + "\n")
        self.data = owod.prepare(root, "t1_train", out=os.path.join(self.tmp, "t1"))
        self.root = root
        self.cal = os.path.join(self.tmp, "cal.json")
        self.art(known=20)
        self.out = os.path.join(self.tmp, "dets.json")
        self.memory = {"label": np.r_[np.arange(20), 80], "mu": torch.zeros(21, 3)}
        self.recs, self.feats = RECS, None
        for p in (mock.patch.object(ow.cf, "ROOT", self.data), mock.patch.object(ow.cd, "FEATS", self.tmp),
                  mock.patch.object(ow, "_load", lambda what: {"META": {"cats": list(range(1, 81))}}[what]),
                  mock.patch.object(ow, "memory_for", lambda mem, n, expected_hash=None: self.memory),
                  mock.patch.object(ow.cd, "sam_load", lambda s: patched_sam_load(self.recs, self.feats)(s)),
                  mock.patch.object(ow.cd, "score_proposals", lambda m, Xn: patched_score(sorted(self.recs))(m, Xn))):
            p.start(), self.addCleanup(p.stop)
        self.addCleanup(shutil.rmtree, self.tmp)

    def art(self, **over):
        a = {**ow.cd.make_calibration("memory_t1.bin", 20, 100.0, 90, 1.0, "sam", 10), **over}
        Path(self.cal).write_text(json.dumps(a))

    def test_exporter_to_evaluator(self):
        dets = ow.export(self.cal, self.out)
        # dog (cat id 12) and sofa (18) as knowns; the 500-bit whole mask is the one unknown, ranked by SAM IoU 0.9; none for the empty image
        self.assertEqual(sorted((d["image_id"], d["category_id"], d["bbox"]) for d in dets),
                         [(5, 12, [0.0, 0.0, 40.0, 40.0]), (5, 81, [50.0, 0.0, 40.0, 40.0]), (15, 18, [10.0, 10.0, 30.0, 30.0])])
        self.assertEqual([d["score"] for d in dets if d["category_id"] == 81], [0.9])
        r = evaluate(owod.test_gt(self.root), load_dets(self.out, self.data), 1)
        # dog, sofa AP 100; cat (only on the empty image) 0 -> 200 / 3; truck found, bed missed -> U-recall 50; no known box on an unknown
        self.assertAlmostEqual(r["known mAP"], 200 / 3)
        self.assertEqual((r["U-recall"], r["A-OSE"], r["WI"]), (50.0, 0, 0.0))

    def test_pilot_must_be_explicit_and_exact(self):
        self.recs = {i: RECS[i] for i in (5, 10)}
        with self.assertRaisesRegex(ValueError, "expected all 3"):
            ow.export(self.cal, self.out)  # partial data, no pilot asked
        self.assertFalse(os.path.exists(self.out))
        ow.export(self.cal, self.out, images=2)  # first 2 official images, empty one included
        with self.assertRaisesRegex(ValueError, "first 1 of 3"):
            ow.export(self.cal, os.path.join(self.tmp, "o2.json"), images=1)  # data covers 2 images, pilot says 1
        with self.assertRaisesRegex(ValueError, "images must be"):
            ow.export(self.cal, os.path.join(self.tmp, "o3.json"), images=4)

    def test_fail_clearly_and_write_nothing(self):
        def fails(msg, **kw):
            o = os.path.join(self.tmp, "bad.json")
            with self.assertRaisesRegex(ValueError, msg):
                ow.export(self.cal, o, **kw)
            self.assertFalse(os.path.exists(o))
        self.art(known=40)
        fails("task 1 of the data has 20")
        self.art(known=20)
        self.memory = {"label": np.array([80]), "mu": torch.zeros(1, 3)}
        fails("at least one known keyframe")
        self.memory = {"label": np.r_[np.arange(20), 80], "mu": torch.zeros(21, 3)}
        self.feats = {**RECS, 5: dict(RECS[5], boxes=[[1, 1, 40, 40], [50, 0, 40, 40]])}  # features made for other boxes
        fails("disagree")
        self.feats = None
        p = os.path.join(self.data, "annotations", "instances_val2017.json")
        d = json.loads(Path(p).read_text())
        d["images"][-1]["voc_id"] = "other"
        Path(p).write_text(json.dumps(d))
        fails("official")
        del d["owod"]
        Path(p).write_text(json.dumps(d))
        fails("not M-OWODB")
        open(self.out, "w").close()
        with self.assertRaises(FileExistsError):
            ow.export(self.cal, self.out)


class TuneFolds(unittest.TestCase):
    def test_pooled_cutoff_for_unseen_classes(self):
        from novelty_ablation import cutoffs
        v = np.array([1., 3., 4., 10.])
        lab = np.array([0, 0, 0, 1])
        p, offsets = cutoffs(v, lab, np.ones(4, dtype=bool))
        self.assertEqual(p, np.percentile(v, 80))
        self.assertLess(offsets[0], 0)
        self.assertGreater(offsets[1], 0)
        self.assertEqual(offsets[2], 0)

    def cal(self, classes):
        return types.SimpleNamespace(objs={1: (None, np.array(classes))})

    def test_only_current_classes_observed(self):
        # task 2 calibration shows classes 20..39 only: folds partition those, never 0..19 (nothing to find there)
        folds = ow.hide_folds(self.cal(list(range(20, 40)) * 2), 40)
        self.assertEqual(folds, [list(range(20 + 5 * k, 25 + 5 * k)) for k in range(4)])
        # all classes observed: the original split of 0..n_known-1
        self.assertEqual(ow.hide_folds(self.cal(list(range(20))), 20), [list(range(5 * k, 5 * k + 5)) for k in range(4)])

    def test_insufficient(self):
        self.assertEqual(ow.hide_folds(self.cal([1, 2, 3, 3, 30]), 20), [[1], [2], [3]])
        with self.assertRaisesRegex(ValueError, "at least two"):
            ow.hide_folds(self.cal([1, 30]), 20)
        c = types.SimpleNamespace(best_iou=np.full(5, 0.9), best_lab=np.arange(5))
        self.assertEqual(ow.novelty_threshold(c, np.arange(5.0), [0, 1], 90), .9)
        with self.assertRaisesRegex(ValueError, "no calibration SAM boxes"):
            ow.novelty_threshold(c, np.arange(5.0), [8], 90)


if __name__ == "__main__":
    unittest.main()
