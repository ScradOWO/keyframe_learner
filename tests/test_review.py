"""Tests for the simulated label review.
Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-15. CS 7170 Advanced Perception."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (HERE, os.path.join(REPO, "scripts")):
    sys.path.insert(0, p)
import noise_feats as NF  # noqa: E402
import review_feats as RV  # noqa: E402
import screen_report as SR  # noqa: E402
from test_noise_feats import build_src  # noqa: E402
from test_screen_report import write_flags  # noqa: E402


class Review(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = build_src(self.tmp.name)
        NF.write_split(self.src, "train_hneg", np.zeros((0, NF.D)), [])
        self.noisy = os.path.join(self.tmp.name, "noisy")
        NF.noisy_copy(self.src, self.noisy, 0.2, "uniform", 1)
        self.clean, self.nz, _ = SR.train_rows(self.src, self.noisy)
        self.truth = self.clean != self.nz
        n = len(self.clean)
        # every row compared; wrong rows save more bits than right ones, so the top of the ranking is mostly wrong
        rng = np.random.default_rng(0)
        saved = np.where(self.truth, 50.0, 5.0) + rng.random(n)
        write_flags(self.noisy, np.arange(n), self.nz, self.clean, saved, saved > 0)
        self.saved = saved

    def tearDown(self):
        self.tmp.cleanup()

    def labels(self, path):
        return SR.train_rows(self.src, path)[1]

    def test_top_n_rows_get_their_true_label_and_the_rest_do_not(self):
        n_bad = int(self.truth.sum())
        dst = os.path.join(self.tmp.name, "d")
        info = RV.review_copy(self.src, self.noisy, dst, 5)
        got = self.labels(dst)
        top = np.argsort(-self.saved)[:5]
        self.assertTrue((got[top] == self.clean[top]).all())
        others = np.setdiff1d(np.arange(len(got)), top)
        self.assertTrue((got[others] == self.nz[others]).all())
        self.assertEqual(info["reviewed"], 5)
        self.assertEqual(info["fixed"], int(self.truth[top].sum()))
        self.assertEqual(info["wrong_checked"], n_bad)

    def test_reviewing_everything_flagged_restores_all_labels(self):
        dst = os.path.join(self.tmp.name, "d")
        info = RV.review_copy(self.src, self.noisy, dst, 10 ** 9)
        self.assertTrue((self.labels(dst) == self.clean).all())
        self.assertEqual(info["fixed"], int(self.truth.sum()))

    def test_zero_budget_changes_nothing(self):
        dst = os.path.join(self.tmp.name, "d")
        info = RV.review_copy(self.src, self.noisy, dst, 0)
        self.assertTrue((self.labels(dst) == self.nz).all())
        self.assertEqual(info["fixed"], 0)

    def test_stale_files_are_not_carried_and_review_is_recorded(self):
        dst = os.path.join(self.tmp.name, "d")
        RV.review_copy(self.src, self.noisy, dst, 3)
        names = os.listdir(dst)
        self.assertNotIn("screen_flags.tsv", names)
        self.assertNotIn("memory_inc1.bin", names)
        self.assertEqual(json.load(open(os.path.join(dst, "review.json")))["top_n"], 3)


if __name__ == "__main__":
    unittest.main()
