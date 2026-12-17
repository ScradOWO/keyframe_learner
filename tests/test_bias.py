"""Tests for the keyframe memory's per-class offsets (--kf-bias pseudo and --kf-bias cal).
Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-30. CS 7170 Advanced Perception."""

import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
for sub in ("baselines", "eval", "pipeline"):
    sys.path.insert(0, os.path.join(REPO, sub))
import bytes as B  # noqa: E402
import keyframe as KF  # noqa: E402
import methods as M  # noqa: E402
from test_baselines import HAVE_KFMEM, blobs  # noqa: E402


class Offsets(unittest.TestCase):
    def test_offsets_undo_a_class_that_wins_too_often(self):
        """Check that offsets undo a class that wins too often."""
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1, 2], 300)
        S = np.full((len(y), M.N_CLASSES), M.NEG, np.float32)
        S[:, :3] = -50 - rng.random((len(y), 3)) * 4
        S[np.arange(len(y)), y] += 3
        S[:, 2] += 6  # class 2 is cheap for everything, like a new keyframe taking over old regions
        before = (S.argmax(1) == y).mean()
        b = KF.fit_offsets(S, y, [0, 1, 2])
        after = ((S + b).argmax(1) == y).mean()
        self.assertGreater(after, before + 0.2)
        self.assertLess(b[2], b[0])
        self.assertAlmostEqual(float(b[[0, 1, 2]].mean()), 0.0, places=6)
        self.assertTrue((b[3:] == 0).all())

    def test_offsets_stay_bounded_when_a_class_never_wins_or_has_few_rows(self):
        """Check that offsets stay bounded when a class never wins or has few rows."""
        rng = np.random.default_rng(1)
        y = np.concatenate([np.repeat([0, 1, 2], 200), [3] * 3])
        S = np.full((len(y), M.N_CLASSES), M.NEG, np.float32)
        S[:, :4] = -50 - rng.random((len(y), 4)) * 4
        S[np.arange(len(y)), y] += 3
        S[:, 2] -= 5000  # class 2 is far too costly for any row, as with a class barely learned
        b = KF.fit_offsets(S, y, [0, 1, 2, 3])
        self.assertTrue(np.isfinite(b).all())
        self.assertLess(float(np.abs(b).max()), 5100)
        self.assertEqual(b[3], 0.0)  # 3 rows: not fitted
        self.assertAlmostEqual(float(b[[0, 1, 2]].mean()), 0.0, places=6)


@unittest.skipUnless(HAVE_KFMEM, "kfmem not built")
class MemoryBias(unittest.TestCase):
    def test_memory_with_offsets(self):
        """Verify that applying learned offsets changes the intended class scores."""
        X1, y1 = blobs(list(range(0, 5)), per=60, seed=6)
        X2, y2 = blobs(list(range(20, 25)), per=60, seed=7)
        space = KF.fit_object_space(np.concatenate([X1, X2]), 16)
        with tempfile.TemporaryDirectory() as tmp:
            plain = KF.KeyframeMemory(space, os.path.join(tmp, "a"), r=4, pool=10)
            biased = KF.KeyframeMemory(
                space, os.path.join(tmp, "b"), r=4, pool=10, bias=True, bias_per_class=50
            )
            for m in (plain, biased):
                m.learn(0, X1, y1)
                m.learn(1, X2, y2)
            self.assertTrue(biased.name.endswith("_bias"))
            # same keyframes, scores differ only by the per-class offsets
            seen = plain.seen
            diff = biased.scores(X1)[:, seen] - plain.scores(X1)[:, seen]
            np.testing.assert_allclose(diff, np.broadcast_to(biased.offsets[seen], diff.shape), atol=1e-3)
            self.assertGreaterEqual(
                biased.bias_info["pseudo_acc_after"], biased.bias_info["pseudo_acc_before"] - 0.01
            )
            self.assertEqual(B.count_bytes(biased.parts()) - B.count_bytes(plain.parts()), 10 * B.FLOAT_BYTES)

    def test_calibration_offsets_are_set_in_tune_only(self):
        """Fit offsets on the calibration set during tuning only."""
        A1, b1 = blobs(list(range(0, 5)), per=80, seed=6)
        A2, b2 = blobs(list(range(20, 25)), per=80, seed=7)
        fit = np.arange(len(b1)) % 80 < 60  # per class: 60 rows to learn, 20 held back as calibration boxes
        X1, y1, X2, y2 = A1[fit], b1[fit], A2[fit], b2[fit]
        Xv, yv = np.concatenate([A1[~fit], A2[~fit]]), np.concatenate([b1[~fit], b2[~fit]])
        space = KF.fit_object_space(np.concatenate([X1, X2]), 16)
        with tempfile.TemporaryDirectory() as tmp:
            plain = KF.KeyframeMemory(space, os.path.join(tmp, "a"), r=4, pool=10)
            cal = KF.KeyframeMemory(space, os.path.join(tmp, "b"), r=4, pool=10, bias="cal")
            self.assertTrue(cal.name.endswith("_calbias"))
            for m in (plain, cal):
                m.learn(0, X1, y1)
                m.learn(1, X2, y2)
            self.assertTrue((cal.offsets == 0).all())  # learning alone never fits calibration offsets
            cal.tune(Xv, yv)
            seen = plain.seen
            self.assertAlmostEqual(float(cal.offsets[seen].mean()), 0.0, places=6)
            diff = cal.scores(Xv)[:, seen] - plain.scores(Xv)[:, seen]
            np.testing.assert_allclose(diff, np.broadcast_to(cal.offsets[seen], diff.shape), atol=1e-3)
            i = cal.bias_info
            self.assertEqual(i["cal_rows"], len(yv))
            self.assertGreaterEqual(i["cal_acc_after"], i["cal_acc_before"] - 0.01)
            for k in ("cal_old_acc_before", "cal_new_acc_before"):
                self.assertTrue(0 <= i[k] <= 1, k)
            self.assertEqual(B.count_bytes(cal.parts()) - B.count_bytes(plain.parts()), 10 * B.FLOAT_BYTES)
        with self.assertRaises(ValueError):
            KF.KeyframeMemory(space, tmp, bias="other")

    def test_threshold_rules_see_the_offsets(self):
        """Check that threshold rules see the offsets."""
        A, b = blobs(list(range(0, 4)), per=80, seed=6)
        fit = np.arange(len(b)) % 80 < 60
        space = KF.fit_object_space(A[fit], 16)
        with tempfile.TemporaryDirectory() as tmp:
            m = KF.KeyframeMemory(space, tmp, r=4, pool=10, bias="cal", null=True)
            m.learn(0, A[fit], b[fit])
            m.tune(A[~fit], b[~fit])
            np.testing.assert_allclose(m.scores_ext(A[~fit])["S"], m.scores(A[~fit]))


if __name__ == "__main__":
    unittest.main()
