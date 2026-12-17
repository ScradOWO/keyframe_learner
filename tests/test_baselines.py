"""Tests for the baselines: cache reading, what a task may learn from, the learners, and the detection rule.
Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-24. CS 7170 Advanced Perception."""

import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for sub in ("baselines", "eval", "pipeline"):
    sys.path.insert(0, os.path.join(REPO, sub))
import data  # noqa: E402
import detect  # noqa: E402
import methods as M  # noqa: E402
import bytes as B  # noqa: E402
import keyframe as KF  # noqa: E402

try:
    KF.binary()
    HAVE_KFMEM = True
except FileNotFoundError:
    HAVE_KFMEM = False

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def gt_rows(ids, labels, difficult=None, d=768, seed=0):
    """Ground-truth rows in the shape data.read_queue returns."""
    n = len(ids)
    return {
        "image_id": np.array(ids),
        "kind": np.array(["G"] * n),
        "label": np.array(labels),
        "difficult": np.zeros(n, int) if difficult is None else np.array(difficult),
        "box": np.zeros((n, 4), np.float32),
        "feat": np.random.default_rng(seed).standard_normal((n, d)).astype(np.float16),
    }


def blobs(classes, per=40, d=768, sep=6.0, seed=0):
    """Well-separated Gaussian clusters, one per class, already prepped."""
    rng = np.random.default_rng(seed)
    centers = {c: rng.standard_normal(d) * sep for c in classes}
    X = np.concatenate([centers[c] + rng.standard_normal((per, d)) for c in classes])
    y = np.repeat(classes, per)
    return data.prep(X), y


class CacheReader(unittest.TestCase):
    def test_reads_finished_shards_only(self):
        """Ignore partial shards until their completion marker appears."""
        sys.path.insert(0, os.path.join(REPO, "pipeline"))
        import extract

        with tempfile.TemporaryDirectory() as root:
            q = os.path.join(root, "q")
            os.makedirs(q)
            F = np.random.randn(3, 768).astype(np.float16)
            rows = [
                ["a", "P", -1, 0, 1, 2, 30, 40, 0.9, 500, 0],
                ["a", "G", 14, 1, 1.0, 2.0, 30.0, 40.0, -1, -1, -1],
                ["b", "P", -1, 0, 5, 6, 70, 80, 0.8, 900, 0],
            ]
            extract.write_shard(os.path.join(q, "000000"), rows, F, ["{}"], {})
            extract.write_shard(os.path.join(q, "000001"), rows, F, ["{}"], {})
            os.remove(os.path.join(q, "000001.done"))  # an unfinished shard must be ignored
            P = data.read_queue("q", "P", root=root)
            G = data.read_queue("q", "G", root=root)
            self.assertEqual(list(P["image_id"]), ["a", "b"])
            self.assertTrue((P["feat"] == F[[0, 2]]).all())
            self.assertEqual((G["label"][0], G["difficult"][0]), (14, 1))
            np.testing.assert_allclose(P["box"][1], [5, 6, 70, 80])

    def test_prep_rms_one(self):
        """Check unit root-mean-square feature scaling."""
        X = data.prep(np.random.randn(5, 768) * 7)
        np.testing.assert_allclose(np.sqrt((X**2).mean(1)), 1, rtol=1e-5)


class LearningSet(unittest.TestCase):
    """Learning task t never reads labels of classes from later tasks."""

    def test_only_current_task_classes_and_images(self):
        """Keep only labels and images authorized for the current task."""
        roles = {
            "i1": ["t1_train"],
            "i2": ["t2_train"],
            "i3": ["t1_train", "val"],
            "i4": ["t1_train", "test"],
            "i5": ["t1_train", "t2_train"],
        }
        gt = gt_rows(
            ["i1", "i1", "i1", "i2", "i3", "i4", "i5", "i5", "i1"],
            [3, 25, 70, 25, 3, 3, 4, 30, 5],
            difficult=[0, 0, 0, 0, 0, 0, 0, 0, 1],
        )
        X, y = data.learning_set(gt, roles, 0)
        self.assertEqual(
            sorted(y.tolist()), [3, 4]
        )  # not 25/70/30 (later classes), not val/test images, not difficult
        X, y = data.learning_set(gt, roles, 1)
        self.assertEqual(sorted(y.tolist()), [25, 30])  # task-2 classes in task-2 images only
        self.assertEqual(len(X), 2)

    def test_task_classes(self):
        """Check the class boundaries of each incremental task."""
        self.assertEqual(data.task_classes(2), list(range(40, 60)))


class Learners(unittest.TestCase):
    def check_classifies(self, m):
        """Verify that each class wins on its own synthetic examples."""
        X1, y1 = blobs(list(range(0, 5)), seed=1)
        X2, y2 = blobs(list(range(20, 25)), seed=2)
        m.learn(0, X1, y1)
        S = m.scores(X1)
        self.assertTrue(np.isinf(S[:, 20:]).all() and (S[:, 20:] < 0).all(), "unseen classes must be -inf")
        self.assertGreater((S.argmax(1) == y1).mean(), 0.95)
        m.learn(1, X2, y2)
        S = m.scores(np.concatenate([X1, X2]))
        self.assertTrue(np.isfinite(S[:, m.seen]).all())
        return (S.argmax(1) == np.concatenate([y1, y2])).mean()

    def test_ncm(self):
        """Check class means on separated clusters."""
        m = M.NCM()
        self.assertGreater(self.check_classifies(m), 0.95)
        self.assertEqual(B.count_bytes(m.parts()), 10 * 768 * 2 + 10 * 4)

    def test_slda_streaming_matches_batch(self):
        """Compare accumulated covariance scores with a single batch fit."""
        X1, y1 = blobs([0, 1, 2], seed=3)
        X2, y2 = blobs([20, 21], seed=4)
        a, b = M.SLDA(eps=0.1), M.SLDA(eps=0.1)
        a.learn(0, X1, y1)
        a.learn(1, X2, y2)
        b.learn(0, np.concatenate([X1, X2]), np.concatenate([y1, y2]))
        Q = np.concatenate([X1, X2])
        np.testing.assert_allclose(a.scores(Q)[:, a.seen], b.scores(Q)[:, b.seen], rtol=1e-4, atol=1e-3)
        self.assertGreater(self.check_classifies(M.SLDA()), 0.95)

    def test_slda_tune_picks_from_grid(self):
        """Require a shrinkage value from the calibration grid."""
        m = M.SLDA()
        X, y = blobs([0, 1, 2], seed=5)
        m.learn(0, X, y)
        m.tune(X, y)
        self.assertIn(m.eps, M.SLDA.EPS_GRID)

    @unittest.skipUnless(HAVE_TORCH, "torch not installed")
    def test_knn_exact(self):
        """Compare the chunked search with direct nearest-neighbor distances."""
        m = M.OneNN(device="cpu")
        X = data.prep(np.random.default_rng(0).standard_normal((50, 768)))
        y = np.array([0] * 25 + [1] * 25)
        m.learn(0, X, y)
        S = m.scores(X)
        self.assertTrue((S.argmax(1) == y).all())  # every example is its own nearest neighbour
        np.testing.assert_allclose(S.max(1), 0, atol=0.05)
        d = np.sqrt(((X[:1, None] - X[None, y == 1]) ** 2).sum(-1)).min()
        self.assertAlmostEqual(float(-S[0, 1]), float(d), delta=0.05)
        self.assertEqual(B.count_bytes(m.parts()), 50 * 768 * 2 + 50)
        self.assertGreater(self.check_classifies(M.OneNN(device="cpu")), 0.95)

    @unittest.skipUnless(HAVE_TORCH, "torch not installed")
    def test_linear_modes_and_bytes(self):
        """Check example retention and byte accounting for each training mode."""
        for mode in ("joint", "ft", "replay"):
            m = M.LinearHead(mode, budget_bytes=2 * 10**6, epochs=5, device="cpu")
            acc = self.check_classifies(m)
            if mode != "ft":
                self.assertGreater(acc, 0.9, mode)
        m = M.LinearHead("replay", budget_bytes=200_000, epochs=2, device="cpu")
        X, y = blobs(list(range(0, 5)), per=100)
        m.learn(0, X, y)
        self.assertLessEqual(B.count_bytes(m.parts()), 200_000)
        quota = m.capacity() // 5
        self.assertTrue(all(len(b[1]) == min(quota, 100) for b in m.buf.values()))
        X2, y2 = blobs(list(range(20, 25)), per=100, seed=9)
        m.learn(1, X2, y2)
        self.assertLessEqual(B.count_bytes(m.parts()), 200_000)
        self.assertEqual(sorted(m.buf), list(range(5)) + list(range(20, 25)))

    @unittest.skipUnless(HAVE_TORCH, "torch not installed")
    def test_linear_deterministic(self):
        """Repeat linear training with the same seed and compare predictions."""
        X, y = blobs([0, 1, 2], seed=7)
        a, b = (M.LinearHead("joint", epochs=3, device="cpu") for _ in range(2))
        a.learn(0, X, y)
        b.learn(0, X, y)
        np.testing.assert_array_equal(a.scores(X), b.scores(X))


class Detection(unittest.TestCase):
    def test_threshold_accepts_share(self):
        """Verify the calibration acceptance fraction."""
        best = np.arange(100, dtype=float)
        tau, scale = detect.choose_threshold(best, accept=0.9)
        self.assertAlmostEqual((best >= tau).mean(), 0.9, places=2)
        self.assertGreater(scale, 0)

    def test_nms(self):
        """Check suppression of overlapping detections."""
        boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
        keep = detect.nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
        self.assertEqual(sorted(keep.tolist()), [0, 2])

    def test_objectness_in_confidence(self):
        """Check that the shared ranker affects confidence."""
        S = np.full((2, 80), -np.inf, np.float32)
        S[:, 0] = [5.0, 3.0]  # both known; the first has the higher class score
        boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
        obj = np.array([0.1, 0.9])

        def conf_by_box(alpha):
            """Index confidence by box so the test can compare different detection orders."""
            b, c, l = detect.make_detections(["a", "a"], boxes, S, 2.0, 1.0, obj=obj, alpha=alpha)["a"]
            self.assertTrue((l == 0).all())  # labels never change
            return {
                int(x1): v for (x1, _, _, _), v in zip(b, c)
            }  # output is sorted by confidence, so key by box

        plain, mixed = conf_by_box(0.0), conf_by_box(0.75)
        self.assertGreater(plain[0], plain[50])  # alpha 0 ignores objectness
        self.assertLess(mixed[0], mixed[50])  # objectness reorders them
        self.assertTrue(all(0 < v <= 1 for v in mixed.values()))

    def test_known_unknown_split(self):
        """Check which side of the novelty threshold each crop occupies."""
        S = np.full((4, 80), -np.inf, np.float32)
        S[:, 0] = [5.0, 0.5, 6.0, -1.0]
        S[:, 1] = [1.0, 0.2, 7.0, -2.0]
        ids = ["a", "a", "b", "b"]
        boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
        dets = detect.make_detections(ids, boxes, S, tau=2.0, scale=1.0, nms_iou=0.5)
        self.assertEqual(sorted(dets["a"][2].tolist()), [0, 80])
        self.assertEqual(sorted(dets["b"][2].tolist()), [1, 80])
        conf = np.concatenate([dets[k][1] for k in dets])
        self.assertTrue(((conf > 0) & (conf < 1)).all())
        # a box far below the threshold is a more confident unknown than one just below it
        lab_b, conf_b = dets["b"][2], dets["b"][1]
        self.assertGreater(conf_b[lab_b == 80][0], dets["a"][1][dets["a"][2] == 80][0])


class KeyframeMemoryTests(unittest.TestCase):
    """The Python side of the keyframe memory (the memory's own invariants are tested in memory/src/tests.rs)."""

    def test_object_space_reads_only_task1_training_images(self):
        """Exclude calibration, test and later tasks from PCA training."""
        roles = {
            "a": ["t1_train"],
            "b": ["t1_train", "val"],
            "c": ["test"],
            "d": ["t2_train"],
            "e": ["t1_train", "test"],
        }
        P = {"image_id": np.array(["a", "b", "c", "d", "e", "a"])}
        self.assertEqual(KF.space_rows(P, roles).tolist(), [True, False, False, False, False, True])

    def test_projection_keeps_the_dropped_length(self):
        """Check that the discarded energy survives projection."""
        X, _ = blobs([0, 1, 2], per=30, seed=3)
        space = KF.fit_object_space(X, 8)
        Q = KF.project(X, space)
        self.assertEqual(Q.shape, (len(X), 9))
        Xc = X - space["mean"]
        np.testing.assert_allclose(
            Q[:, :8].astype(np.float64) ** 2 @ np.ones(8) + Q[:, 8],
            (Xc.astype(np.float64) ** 2).sum(1),
            rtol=1e-3,
        )
        self.assertGreater(space["s2_off"], 0)

    def test_full_dimension_space_is_the_identity(self):
        """Verify that full width preserves every centered coordinate."""
        X, _ = blobs([0, 1, 2], per=30, seed=3)
        space = KF.fit_object_space(X, X.shape[1])
        Q = KF.project(X, space)
        np.testing.assert_allclose(Q[:, :-1], X - space["mean"], atol=1e-6)
        self.assertTrue((Q[:, -1] == 0).all())
        self.assertEqual(space["d_off"], 0)

    @unittest.skipUnless(HAVE_KFMEM, "kfmem not built")
    def test_full_dimension_memory_stores_no_basis(self):
        """Avoid charging an implicit identity matrix to the memory."""
        X, y = blobs([0, 1, 2], per=40, seed=4)
        with tempfile.TemporaryDirectory() as tmp:
            m = KF.KeyframeMemory(KF.fit_object_space(X, X.shape[1]), tmp, r=2, pool=10)
            m.learn(0, X, y)
            self.assertEqual(m.parts()["object_space_basis"].n, X.shape[1])  # the mean only, no D x D basis
            self.assertGreater((m.scores(X).argmax(1) == y).mean(), 0.95)

    @unittest.skipUnless(HAVE_KFMEM, "kfmem not built")
    def test_memory_classifies_and_counts_bytes(self):
        """Test Rust predictions and the corresponding storage budget."""
        Xa, _ = blobs(list(range(0, 5)) + list(range(20, 25)), seed=1)
        space = KF.fit_object_space(Xa, 16)
        with tempfile.TemporaryDirectory() as tmp:
            m = KF.KeyframeMemory(space, tmp, r=4, pool=10)
            acc = Learners().check_classifies(m)
            self.assertGreater(acc, 0.95)
            self.assertEqual(len(m.steps), 2)
            without, with_d = B.count_bytes(m.parts()), B.count_bytes(m.parts_with_deltas())
            self.assertEqual(with_d - without, m.info["delta_floats"] * 2)
            self.assertGreater(without, (768 * 16 + 768) * 2)  # at least the shared basis

    @unittest.skipUnless(HAVE_KFMEM, "kfmem not built")
    def test_task_with_a_later_class_is_refused(self):
        """Reject future labels before running a learning step."""
        X, y = blobs([0, 1, 25], seed=2)  # class 25 belongs to task 2
        space = KF.fit_object_space(X, 8)
        with tempfile.TemporaryDirectory() as tmp:
            m = KF.KeyframeMemory(space, tmp, r=2, pool=10)
            with self.assertRaises(RuntimeError):
                m.learn(0, X, y)


class HeldoutThreshold(unittest.TestCase):
    def test_folds_hide_a_quarter_of_each_task(self):
        """Check that folds hide a quarter of each task."""
        f = detect.heldout_folds(seed=0)
        for t in range(4):
            self.assertEqual(np.bincount(f[20 * t : 20 * (t + 1)], minlength=4).tolist(), [5, 5, 5, 5])
        np.testing.assert_array_equal(f, detect.heldout_folds(seed=0))

    def test_share_separates_known_from_hidden(self):
        """Check the threshold against hidden and visible classes."""
        rng = np.random.default_rng(0)
        best = np.concatenate([rng.normal(5, 1, 900), rng.normal(0, 1, 100)])
        hidden = np.arange(1000) >= 900
        s = detect.heldout_share(best, hidden)
        self.assertTrue(0.8 < s < 1.0)
        self.assertEqual(s, detect.heldout_share(best, hidden))
        self.assertAlmostEqual(detect.choose_accept_heldout([0.9, None, 0.8]), 0.85)


if __name__ == "__main__":
    unittest.main()
