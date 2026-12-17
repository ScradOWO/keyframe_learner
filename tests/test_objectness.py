"""Tests for the class-agnostic objectness filter. Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-24.
CS 7170 Advanced Perception."""

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for sub in ("baselines", "eval", "pipeline"):
    sys.path.insert(0, os.path.join(REPO, sub))
import data  # noqa: E402
import objectness as O  # noqa: E402


def props(ids, boxes, sam_iou=None, area=None, feat=None):
    """Proposal rows in the shape data.read_queue returns."""
    boxes = np.array(boxes, np.float32)
    n = len(ids)
    a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return {
        "image_id": np.array(ids),
        "kind": np.array(["P"] * n),
        "label": np.full(n, -1),
        "difficult": np.zeros(n, int),
        "box": boxes,
        "sam_iou": np.full(n, 0.9, np.float32) if sam_iou is None else np.array(sam_iou, np.float32),
        "area": a if area is None else np.array(area, float),
        "feat": np.zeros((n, 768), np.float16) if feat is None else feat,
    }


class Geometry(unittest.TestCase):
    def test_features(self):
        """Check geometric descriptors on boxes with known coordinates."""
        P = props(
            ["a", "a", "b"], [[0, 0, 100, 100], [10, 10, 30, 30], [40, 40, 60, 80]], area=[5000, 400, 400]
        )
        F = O.geom_features(P, {"a": (100, 100), "b": (200, 200)})
        col = {n: F[:, i] for i, n in enumerate(O.GEOM_NAMES)}
        np.testing.assert_allclose(col["fill"], [0.5, 1.0, 0.5], rtol=1e-6)
        np.testing.assert_allclose(col["border"], [1.0, 0.0, 0.0])  # first box touches all four sides
        np.testing.assert_allclose(col["contained"], [0.0, 1.0, 0.0])  # small box lies inside the big one
        np.testing.assert_allclose(col["log_rel_area"][0], 0.0, atol=1e-6)  # covers the whole image
        np.testing.assert_allclose(col["elongation"][2], np.log(2), rtol=1e-5)

    def test_best_overlaps_split_seen_and_later(self):
        """Distinguish proposals overlapping known objects from those on later classes."""
        P = props(["a", "a", "a"], [[0, 0, 10, 10], [50, 50, 60, 60], [80, 80, 90, 90]])
        G = {
            "image_id": np.array(["a", "a", "a"]),
            "label": np.array([3, 45, 7]),
            "difficult": np.array([0, 0, 1]),
            "box": np.array([[0, 0, 10, 10], [50, 50, 60, 60], [80, 80, 90, 90]], np.float32),
        }
        seen, later = O.best_overlaps(P, G, 20)
        np.testing.assert_allclose(seen, [1, 0, 0])  # the difficult box does not count
        np.testing.assert_allclose(later, [0, 1, 0])


class Scoring(unittest.TestCase):
    def test_auc_and_ap(self):
        """Check ranking metrics on a small ordered example."""
        self.assertAlmostEqual(O.auc(np.array([1, 2, 3, 4.0]), np.array([0, 0, 1, 1])), 1.0)
        self.assertAlmostEqual(O.auc(np.array([1, 1, 1, 1.0]), np.array([0, 1, 0, 1])), 0.5)
        self.assertAlmostEqual(
            O.average_precision(np.array([4, 3, 2, 1.0]), np.array([1, 0, 1, 0])), (1 + 2 / 3) / 2
        )

    def test_logistic_separates(self):
        """Fit a binary objectness model to separable inputs."""
        rng = np.random.default_rng(0)
        X = np.concatenate([rng.normal(1, 1, (300, 5)), rng.normal(-1, 1, (900, 5))])
        y = np.r_[np.ones(300), np.zeros(900)]
        s = O.Logistic().fit(X, y).score(X)
        self.assertGreater(O.auc(s, y), 0.95)

    def test_keep_threshold(self):
        """Check proposal retention at the selected cutoff."""
        s = np.arange(100, dtype=float)
        obj = np.zeros(100, bool)
        obj[50:] = True
        thr = O.keep_threshold(s, obj, 0.9)
        self.assertAlmostEqual((s[obj] >= thr).mean(), 0.9, places=2)

    def test_feature_model_runs(self):
        """Exercise the feature ranker on synthetic proposals."""
        rng = np.random.default_rng(1)
        feat = rng.standard_normal((40, 768)).astype(np.float16)
        feat[:20] += 2
        P = props(["a"] * 20 + ["b"] * 20, [[0, 0, 10 + i, 10 + i] for i in range(40)], feat=feat)
        y = np.r_[np.ones(20, bool), np.zeros(20, bool)]
        for kind in O.KINDS:
            s = (
                O.Objectness(kind)
                .fit(P, y, {"a": (100, 100), "b": (100, 100)}, data.prep)
                .score(P, {"a": (100, 100), "b": (100, 100)}, data.prep)
            )
            self.assertEqual(s.shape, (40,))
            self.assertTrue(np.isfinite(s).all())


if __name__ == "__main__":
    unittest.main()
