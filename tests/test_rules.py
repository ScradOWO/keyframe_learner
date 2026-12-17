"""Tests for the unknown-threshold rules (baselines/rules.py) and the novelty-margin detections.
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
import detect  # noqa: E402
import keyframe as KF  # noqa: E402
import methods as M  # noqa: E402
import rules as R  # noqa: E402
from test_baselines import HAVE_KFMEM, blobs  # noqa: E402


def scores(n_per, scales, seed=0):
    """Score matrix of calibration-like boxes for classes 0..len(scales)-1 whose own-class scores sit on different
    scales (class c's scores are scaled by scales[c]), plus their labels. Unseen classes are -inf."""
    rng = np.random.default_rng(seed)
    k = len(scales)
    y = np.repeat(np.arange(k), n_per)
    S = np.full((len(y), M.N_CLASSES), M.NEG, np.float32)
    S[:, :k] = -1000 - rng.random((len(y), k)) * 5  # other classes far below every own-class score
    S[np.arange(len(y)), y] = -np.array(scales)[y] * (1 + rng.random(len(y)))
    return S, y


def ncm_folds(X, y, Xv, yv, folds=4, seed=0):
    """Fold copies of nearest class mean, each never shown one fold of the classes (as run_baselines builds them)."""
    fold_of = detect.heldout_folds(n_tasks=1, folds=folds, seed=seed)
    out = []
    for f in range(folds):
        fm = M.NCM()
        vis = fold_of[y] != f
        fm.learn(0, X[vis], y[vis])
        hid = fold_of[yv] == f
        out.append(({"S": fm.scores(Xv)}, hid, list(fm.seen), fm))
    return out


class Rules(unittest.TestCase):
    def test_raw_share_rule_matches_the_old_threshold(self):
        """Compare raw score calibration with the original acceptance rule."""
        S, y = scores(50, [1, 1, 1])
        fr = R.choose("raw:s95", {"S": S}, y, [0, 1, 2], [])
        tau, scale = detect.choose_threshold(S.max(1), 0.95)
        self.assertAlmostEqual(fr["tau"], tau, places=5)
        lab, nv = R.apply(fr, {"S": S}, [0, 1, 2])
        np.testing.assert_array_equal(nv >= 0, S.max(1) >= tau)
        np.testing.assert_array_equal(lab, S.argmax(1))

    def test_detections_from_margins_match_the_old_ones(self):
        """Verify equivalent detections from score margins."""
        S, _ = scores(30, [1, 2])
        ids = np.repeat(np.arange(6), 10).astype(str)
        boxes = np.random.default_rng(1).random((60, 4)).astype(np.float32) * 100
        boxes[:, 2:] += boxes[:, :2]
        a = detect.make_detections(ids, boxes, S, -12.0, 3.0)
        b = detect.make_detections_nv(ids, boxes, S.argmax(1), S.max(1) + 12.0, 3.0)
        for k in a:
            for x, z in zip(a[k], b[k]):
                np.testing.assert_allclose(x, z)

    def test_normalisation_evens_out_classes_on_different_scales(self):
        """Check normalization across classes with different score scales."""
        S, y = scores(200, [1, 10])
        raw = R.choose("raw:s95", {"S": S}, y, [0, 1], [])
        norm = R.choose("norm:s95", {"S": S}, y, [0, 1], [])
        kept = lambda fr: [float((R.apply(fr, {"S": S}, [0, 1])[1][y == c] >= 0).mean()) for c in (0, 1)]
        kr, kn = kept(raw), kept(norm)
        self.assertGreater(abs(kr[0] - kr[1]), 0.05)  # one shared raw cut favours the cheap class
        self.assertLess(abs(kn[0] - kn[1]), abs(kr[0] - kr[1]))

    def test_per_class_cut_keeps_about_the_share_of_every_class(self):
        """Check the acceptance rate separately for each class."""
        S, y = scores(400, [1, 5, 20], seed=2)
        fr = R.choose("perclass:zero", {"S": S}, y, [0, 1, 2], [])
        _, nv = R.apply(fr, {"S": S}, [0, 1, 2])
        for c in range(3):
            self.assertGreaterEqual(float((nv[y == c] >= 0).mean()), 0.94)

    def test_margin_and_energy_read_only_seen_classes(self):
        """Check that margin and energy read only seen classes."""
        S, y = scores(20, [1, 1])
        S2 = S.copy()
        S2[:, 50] = 100.0  # a large score in a class the method never learned must change nothing
        for nov in ("margin", "energy"):
            a = R.novelty(nov, {"S": S}, {}, [0, 1])[1]
            b = R.novelty(nov, {"S": S2}, {}, [0, 1])[1]
            np.testing.assert_allclose(a, b)

    def test_heldout_cuts_and_fold_proxy(self):
        """Use hidden classes to check the calibration cutoff and fold scores."""
        X, y = blobs(list(range(20)), per=20, seed=4)
        Xv, yv = blobs(list(range(20)), per=10, seed=4)
        m = M.NCM()
        m.learn(0, X, y)
        folds = ncm_folds(X, y, Xv, yv)
        for rule in ("raw:hmean", "raw:hmedian", "norm:hmean", "margin:hmean", "energy:s95"):
            fr = R.choose(rule, {"S": m.scores(Xv)}, yv, list(m.seen), folds)
            self.assertTrue(0 < fr["share"] <= 1, rule)
            self.assertTrue(0 <= fr["fold_ba"] <= 1, rule)
            again = R.choose(rule, {"S": m.scores(Xv)}, yv, list(m.seen), folds)
            self.assertEqual(fr["tau"], again["tau"], rule)

    def test_rule_ids_and_memory_only_rules(self):
        """Check accepted rule names and memory-specific restrictions."""
        self.assertEqual(len(R.rules_for(R.ALL_RULES, True)), len(R.ALL_RULES))
        self.assertTrue(all(not r.startswith(("gate", "null")) for r in R.rules_for(R.ALL_RULES, False)))
        for bad in ("raw:zero", "perclass:s95", "foo:s95"):
            with self.assertRaises(ValueError):
                R.parse(bad)


@unittest.skipUnless(HAVE_KFMEM, "kfmem not built")
class MemoryRules(unittest.TestCase):
    def test_gate_and_null_rules_run_on_the_memory(self):
        """Check that gate and null rules run on the memory."""
        X, y = blobs(list(range(4)), per=60, seed=5)
        Xv, yv = blobs(list(range(4)), per=20, seed=5)
        Xu, _ = blobs([40], per=20, seed=9, sep=20.0)  # far from every learned class
        space = KF.fit_object_space(X, 16)
        with tempfile.TemporaryDirectory() as tmp:
            m = KF.KeyframeMemory(space, tmp, r=4, pool=10, null=True)
            m.learn(0, X, y)
            ext = m.scores_ext(Xv)
            np.testing.assert_allclose(ext["S"], m.scores(Xv))
            self.assertTrue(np.isfinite(ext["Z"][np.arange(len(yv)), yv]).all())
            self.assertEqual(ext["N"].shape, (len(yv),))
            for rule in ("gate:s95", "null:s95"):
                fr = R.choose(rule, ext, yv, list(m.seen), [], m)
                _, nv_u = R.apply(fr, m.scores_ext(Xu), list(m.seen))
                _, nv_k = R.apply(fr, ext, list(m.seen))
                self.assertGreater(float((nv_k >= 0).mean()), float((nv_u >= 0).mean()), rule)
            self.assertGreater(R.extra_floats("gate:s95", 4, m.info["keyframes"]), 0)

    def test_gate_without_a_dropped_part_uses_the_in_space_z(self):
        """Use only the in-space z-score when no dimensions were discarded."""
        X, y = blobs(list(range(4)), per=60, seed=5)
        Xv, yv = blobs(list(range(4)), per=20, seed=6)
        with tempfile.TemporaryDirectory() as tmp:
            m = KF.KeyframeMemory(KF.fit_object_space(X, X.shape[1]), tmp, r=4, pool=10)
            m.learn(0, X, y)
            ext = m.scores_ext(Xv)
            fr = R.choose("gate:s95", ext, yv, list(m.seen), [], m)
            lab, v = R.novelty("gate", ext, fr["params"], list(m.seen))
            np.testing.assert_allclose(v, ext["Z"][np.arange(len(yv)), lab])
            self.assertGreater(len(np.unique(v)), len(v) // 2)  # not clipped to one value


if __name__ == "__main__":
    unittest.main()
