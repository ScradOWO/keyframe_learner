"""Tests for the label-screen report.
Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception."""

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
import screen_report as SR  # noqa: E402
from test_noise_feats import build_src  # noqa: E402


def write_flags(path, rows, claimed, other, saved, flagged):
    """Write an old-format screen_flags.tsv (row, claimed, other, saved_bits, flagged).

    Args:
        path: feature folder to write into.
        rows: row numbers compared.
        claimed: claimed label of each row.
        other: suggested label of each row.
        saved: bits saved by the suggestion.
        flagged: bool per row.

    Returns:
        None.
    """
    with open(os.path.join(path, "screen_flags.tsv"), "w") as f:
        f.write("row\tclaimed\tother\tsaved_bits\tflagged\n")
        for r, c, o, s, fl in zip(rows, claimed, other, saved, flagged):
            f.write(f"{r}\t{c}\t{o}\t{s:.3f}\t{int(fl)}\n")


def write_flags_z(path, rows, claimed, other, saved, z, flagged):
    """Write a new-format screen_flags.tsv (with own_bits and own_z columns).

    Args:
        path: feature folder to write into.
        rows: row numbers compared.
        claimed: claimed label of each row.
        other: suggested label of each row.
        saved: bits saved by the suggestion.
        z: own-label z-score of each row.
        flagged: bool per row.

    Returns:
        None.
    """
    with open(os.path.join(path, "screen_flags.tsv"), "w") as f:
        f.write("row\tclaimed\tother\tsaved_bits\town_bits\town_z\tflagged\n")
        for r, c, o, s, zz, fl in zip(rows, claimed, other, saved, z, flagged):
            f.write(f"{r}\t{c}\t{o}\t{s:.3f}\t0.000\t{zz:.3f}\t{int(fl)}\n")


class ScreenReport(unittest.TestCase):
    def setUp(self):
        """Create temporary study inputs."""
        self.tmp = tempfile.TemporaryDirectory()
        self.src = build_src(self.tmp.name)
        NF.write_split(
            self.src, "train_hneg", np.zeros((0, NF.D)), []
        )  # the real folders have this split; here it is empty
        self.dst = os.path.join(self.tmp.name, "dst")
        NF.noisy_copy(self.src, self.dst, 0.2, "uniform", 1)
        self.clean, self.noisy, _ = SR.train_rows(self.src, self.dst)
        self.truth = self.clean != self.noisy

    def tearDown(self):
        """Release the temporary test directory."""
        self.tmp.cleanup()

    def test_train_rows_leave_out_calibration_images(self):
        """Check train rows leave out calibration images."""
        ids = NF.fields(NF.read_split(self.src, "train_gt")[1])[0]
        n_gt = sum(int(i) % 10 != 1 for i in ids)
        n_pos = sum(int(i) % 10 != 1 for i in NF.fields(NF.read_split(self.src, "train_pos")[1])[0])
        n_bg = sum(int(i) % 10 != 1 for i in NF.fields(NF.read_split(self.src, "train_bg")[1])[0])
        self.assertEqual(len(self.clean), n_gt + n_bg + n_pos)

    def test_a_perfect_screen_has_perfect_scores(self):
        """Check a perfect screen has perfect scores."""
        rows = np.arange(len(self.clean))
        saved = np.where(self.truth, 10.0, -10.0)
        write_flags(self.dst, rows, self.noisy, self.clean, saved, saved > 0)  # `other` = the clean label
        r = SR.report(self.src, self.dst)
        rec = r["recorded"]
        self.assertEqual(rec["precision"], 1.0)
        self.assertEqual(rec["recall_checked"], 1.0)
        self.assertEqual(rec["recall_all"], 1.0)
        self.assertEqual(rec["suggestion_right"], 1.0)
        self.assertEqual(r["mislabelled"], int(self.truth.sum()))
        self.assertGreater(r["mislabelled"], 0)

    def test_partial_screen_counts(self):
        """Check partial screen counts."""
        bad = np.flatnonzero(self.truth)
        good = np.flatnonzero(~self.truth)
        checked = np.concatenate(
            [bad[: len(bad) // 2], good[:3]]
        )  # half the mislabelled rows, and 3 clean ones
        flagged = np.concatenate(
            [np.ones(len(bad) // 2, bool), np.ones(1, bool), np.zeros(2, bool)]
        )  # 1 false alarm
        write_flags(
            self.dst, checked, self.noisy[checked], self.clean[checked], np.where(flagged, 5.0, -5.0), flagged
        )
        rec = SR.report(self.src, self.dst)["recorded"]
        n = len(bad) // 2
        self.assertEqual(rec["flagged"], n + 1)
        self.assertEqual(rec["true_positives"], n)
        self.assertAlmostEqual(rec["precision"], n / (n + 1))
        self.assertAlmostEqual(rec["recall_checked"], 1.0)  # every checked mislabelled row was caught
        self.assertAlmostEqual(rec["recall_all"], n / len(bad))  # but half of them were never checked

    def test_own_outlier_column_gives_a_grid_that_removes_false_alarms(self):
        """Check own outlier column gives a grid that removes false alarms."""
        rows = np.arange(len(self.clean))
        saved = np.full(len(rows), 5.0)  # the margin alone flags every row
        z = np.where(self.truth, 4.0, -1.0)  # but only the mislabelled ones are outliers for their label
        write_flags_z(self.dst, rows, self.noisy, self.clean, saved, z, np.ones(len(rows), bool))
        r = SR.report(self.src, self.dst)
        self.assertLess(r["recorded"]["precision"], 1.0)
        self.assertTrue(r["grid"])
        for g in r["grid"]:
            if g["own_z"] >= 0 and g["margin"] < 5.0:
                self.assertEqual(g["precision"], 1.0)
        self.assertIn("own-label outlier", SR.markdown(r))

    def test_sweep_trades_precision_for_recall(self):
        """Check sweep trades precision for recall."""
        rng = np.random.default_rng(0)
        rows = np.arange(len(self.clean))
        saved = np.where(self.truth, 5.0, -5.0) + rng.normal(0, 4, len(rows))  # noisy but informative
        write_flags(self.dst, rows, self.noisy, self.clean, saved, saved > 0)
        sweep = SR.report(self.src, self.dst)["sweep"]
        self.assertGreater(len(sweep), 3)
        flagged = [s["flagged"] for s in sweep]
        self.assertEqual(flagged, sorted(flagged, reverse=True))  # a higher margin never flags more rows
        precisions = [s["precision"] for s in sweep if s["precision"] is not None]
        self.assertGreater(precisions[-1], precisions[0])

    def test_markdown_renders(self):
        """Check markdown renders."""
        rows = np.arange(len(self.clean))
        write_flags(self.dst, rows, self.noisy, self.clean, np.where(self.truth, 3.0, -3.0), self.truth)
        md = SR.markdown(SR.report(self.src, self.dst))
        self.assertIn("Margin sweep", md)
        self.assertIn("precision 100.0%", md)

    def test_refuses_a_missing_copy_and_a_wrong_folder(self):
        """Reject missing or misaligned feature copies."""
        gone = os.path.join(self.tmp.name, "gone")
        NF.noisy_copy(self.src, gone, 0.2, "missing", 1)
        with self.assertRaises(ValueError):
            SR.train_rows(self.src, gone)
        rows = np.arange(len(self.clean))
        write_flags(
            self.dst, rows, self.clean, self.clean, np.zeros(len(rows)), np.zeros(len(rows), bool)
        )  # claimed != noisy
        with self.assertRaises(ValueError):
            SR.report(self.src, self.dst)


if __name__ == "__main__":
    unittest.main()
