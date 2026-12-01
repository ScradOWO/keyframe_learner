"""owod_ncm: class growth / exclusions of the streamed means, and the NCM through the real open_world.export + owod_eval
(hand-made 3-image test set from test_owod_export, one image with no SAM masks). No GPU, no real data.
Run: .venv/bin/python scripts/test_owod_ncm.py"""
from pathlib import Path
import json, os, shutil, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import test_owod_export as T
    import owod_ncm as ncm
except ImportError as e:
    raise unittest.SkipTest(f"needs the .venv: {e}")
import owod
from owod_eval import evaluate, load_dets


def axis(a):
    return [2.0 * (k == a) for k in range(4)]  # RMS-normalized unit axis vector of an 4-d space


def write(d, name, rows):  # rows: (image id, label, point)
    os.makedirs(d, exist_ok=True)
    np.array([p for _, _, p in rows], "<f4").reshape(-1, 4).tofile(os.path.join(d, name + ".f32"))
    Path(d, name + ".tsv").write_text("".join(f"{i}\t0\t0\t1\t1\t{c}\n" for i, c, _ in rows))


def task(root, n, gt, bg=()):
    d = os.path.join(root, n)
    for k, rows in {"train_gt": gt, "train_bg": bg, "train_pos": [], "train_hneg": []}.items():
        write(d, k, rows)
    return d


class Train(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.t1 = task(self.tmp, "t1", [(2, 0, axis(0)), (3, 0, axis(0)), (4, 0, [4, 0, 0, 0]), (11, 1, axis(1)), (21, 1, axis(1))],
                       [(2, 80, axis(2)), (3, 80, axis(2))])  # label 1 only on calibration images: never learned
        self.t2 = task(self.tmp, "t2", [(2, 20, axis(1)), (3, 20, axis(1))])

    def test_growth_and_exclusions(self):
        out = os.path.join(self.tmp, "out")
        s = ncm.train(out, [self.t1, self.t2])
        self.assertEqual({c: v[1] for c, v in s.items()}, {0: 3, 20: 2, 80: 2})  # class 1 missing is fine, calibration rows skipped
        np.testing.assert_allclose(s[0][0], axis(0))  # running mean of the normalized rows (4,0,0,0 -> 2,0,0,0 too)
        M1, M2 = (ncm.load(os.path.join(out, f"ncm_inc{i}.bin")) for i in (1, 2))
        self.assertEqual((M1["label"].tolist(), M2["label"].tolist()), ([0, 80], [0, 20, 80]))  # old labels stay, new appear
        self.assertEqual(M2["n"].tolist(), [3, 2, 2])
        # serialized bytes: 3 means x 4 dims x 4 B, 3 counts x 8 B
        self.assertEqual(ncm.save(s, os.path.join(self.tmp, "x.bin")), (48, 24))
        self.assertEqual(os.path.getsize(os.path.join(self.tmp, "x.bin")), 12 + 3 * (4 + 8 + 16))
        with self.assertRaises(FileExistsError):
            ncm.train(out, [self.t1])
        with self.assertRaises(FileExistsError):
            ncm.save(s, os.path.join(self.tmp, "x.bin"))

    def test_rejections(self):
        def bad(msg, *dirs):
            o = os.path.join(self.tmp, f"o{len(os.listdir(self.tmp))}")
            with self.assertRaisesRegex(ValueError, msg):
                ncm.train(o, list(dirs))
        bad("not a new class", task(self.tmp, "a", [(2, 0, axis(0)), (3, 20, axis(1))], [(2, 80, axis(2))]))  # future class
        bad("not a new class", task(self.tmp, "b", [(2, 0, axis(0)), (11, 20, axis(1))], [(2, 80, axis(2))]))  # ... also on calibration rows
        bad("test image 5", task(self.tmp, "c", [(2, 0, axis(0)), (5, 0, axis(0))], [(2, 80, axis(2))]))
        bad("no background", task(self.tmp, "d", [(2, 0, axis(0))]))
        bad("not a new class", self.t1, self.t1)  # old class again at task 2
        bad("no foreground", self.t1, task(self.tmp, "e", [(11, 20, axis(1))]))  # task 2 only has a calibration row

    def test_scoring(self):
        M = ncm.load(os.path.join(self.tmp, "out", "ncm_inc1.bin")) if ncm.train(os.path.join(self.tmp, "out"), [self.t1]) else None
        M["scale"] = 10.0
        lab, bo, saved = ncm.bits(M, np.array([axis(0), axis(2)], np.float32))
        self.assertEqual(lab.tolist(), [0, 0])
        self.assertLess(bo[0], 1e-5)
        self.assertGreater(saved[0], 0)  # on the class mean: saves bits over background
        self.assertLess(saved[1], 0)  # on the background mean
        self.assertEqual(ncm.bits(M, np.zeros((0, 4), np.float32))[0].shape, (0,))


class NcmExport(T.Export):
    test_exporter_to_evaluator = test_pilot_must_be_explicit_and_exact = test_fail_clearly_and_write_nothing = None  # not ours

    def run_export(self, t_nov):
        state = {11: [np.ones(3), 5], 80: [-np.ones(3), 5]}  # every proposal feature is [1, 1, 1]: on the dog (label 11) mean
        mem = os.path.join(self.tmp, "ncm.bin")
        ncm.save(state, mem)
        import hashlib
        self.art(memory=mem, t_nov=t_nov, memory_sha256=hashlib.sha256(Path(mem).read_bytes()).hexdigest(), ncm_scale=10.0)
        return ncm.export(self.cal, self.out)

    def test_known_ids_and_boxes(self):
        dets = self.run_export(100.0)
        self.assertEqual(sorted((d["image_id"], d["category_id"], d["bbox"]) for d in dets),
                         [(5, 12, [0.0, 0.0, 40.0, 40.0]), (5, 12, [50.0, 0.0, 40.0, 40.0]), (15, 12, [10.0, 10.0, 30.0, 30.0])])
        evaluate(owod.test_gt(self.root), load_dets(self.out, self.data), 1)  # valid ids for the evaluator

    def test_unknown_81_and_empty_image(self):
        dets = self.run_export(-1.0)  # d_obj = 0 > -1: every whole mask is unknown
        self.assertEqual(sorted((d["image_id"], d["category_id"]) for d in dets), [(5, 81), (5, 81), (15, 81)])  # none for empty image 10
        r = evaluate(owod.test_gt(self.root), load_dets(self.out, self.data), 1)
        self.assertEqual(r["U-recall"], 50.0)  # truck found, bed (empty image) missed


if __name__ == "__main__":
    unittest.main()
