"""Tests for the label-noise injector and the sweep summary.
Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception."""

import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for sub in ("baselines", "experiments"):
    sys.path.insert(0, os.path.join(REPO, sub))
import noise  # noqa: E402
import summarize_noise as SN  # noqa: E402

CLASSES = [0, 1, 2, 3]


def rows(n_per=50, d=16, seed=0):
    """Build synthetic rows: four well-separated clusters, one per class, class c along axis c.

    Args:
        n_per: int, rows per class.
        d: int, feature dimension.
        seed: int, seed of the noise around each centre.

    Returns:
        (X, y): float32 array (4 * n_per x d) and int label array.
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in CLASSES:
        center = np.zeros(d)
        center[c] = 10.0
        X.append(center + 0.1 * rng.standard_normal((n_per, d)))
        y += [c] * n_per
    return np.concatenate(X).astype(np.float32), np.array(y)


class LabelNoise(unittest.TestCase):
    def test_zero_share_changes_nothing(self):
        """Check zero share changes nothing."""
        X, y = rows()
        X2, y2, info = noise.corrupt_labels(X, y, CLASSES, 0.0, "uniform", 0)
        np.testing.assert_array_equal(y2, y)
        np.testing.assert_array_equal(X2, X)
        self.assertEqual(info["corrupted"], 0)

    def test_exact_count_and_every_chosen_row_changes(self):
        """Check exact count and every chosen row changes."""
        X, y = rows()
        for kind in ("uniform", "nearest"):
            _, y2, info = noise.corrupt_labels(X, y, CLASSES, 0.10, kind, 1)
            self.assertEqual(info["corrupted"], 20)
            self.assertEqual(int((y2 != y).sum()), 20)
            self.assertTrue((y2[info["index"]] != y[info["index"]]).all())
            self.assertEqual(int(sum(info["confusion"].values())), 20)

    def test_labels_stay_inside_the_task(self):
        """Check labels stay inside the task."""
        X, y = rows()
        for kind in ("uniform", "nearest"):
            _, y2, _ = noise.corrupt_labels(X, y, CLASSES, 0.5, kind, 2)
            self.assertTrue(np.isin(y2, CLASSES).all())

    def test_inputs_untouched(self):
        """Check inputs untouched."""
        X, y = rows()
        X0, y0 = X.copy(), y.copy()
        noise.corrupt_labels(X, y, CLASSES, 0.3, "uniform", 3)
        np.testing.assert_array_equal(X, X0)
        np.testing.assert_array_equal(y, y0)

    def test_same_seed_same_noise_different_seed_different_noise(self):
        """Verify repeatability and sensitivity to the noise seed."""
        X, y = rows()
        a = noise.corrupt_labels(X, y, CLASSES, 0.2, "uniform", 5)[1]
        b = noise.corrupt_labels(X, y, CLASSES, 0.2, "uniform", 5)[1]
        c = noise.corrupt_labels(X, y, CLASSES, 0.2, "uniform", 6)[1]
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_uniform_reaches_every_other_class(self):
        """Check uniform reaches every other class."""
        X, y = rows(n_per=400)
        _, y2, info = noise.corrupt_labels(X, y, CLASSES, 0.5, "uniform", 7)
        seen = {k for k in info["confusion"]}
        self.assertEqual(seen, {f"{a}->{b}" for a in CLASSES for b in CLASSES if a != b})

    def test_nearest_picks_the_closest_other_class(self):
        """Check nearest picks the closest other class."""
        d = 16
        X, y = rows(d=d)
        # class 1 is pulled close to class 0, so every flipped class-0 row must go to class 1, and class-1 rows to class 0
        X[y == 1] = X[y == 1] - np.eye(d)[1] * 10 + np.eye(d)[0] * 7
        _, y2, info = noise.corrupt_labels(X, y, CLASSES, 0.5, "nearest", 8)
        for k in info["confusion"]:
            a, b = k.split("->")
            if a == "0":
                self.assertEqual(b, "1")
            if a == "1":
                self.assertEqual(b, "0")

    def test_missing_drops_rows_and_keeps_the_rest_aligned(self):
        """Check missing drops rows and keeps the rest aligned."""
        X, y = rows()
        X2, y2, info = noise.corrupt_labels(X, y, CLASSES, 0.25, "missing", 9)
        self.assertEqual(len(y2), 150)
        self.assertEqual(len(X2), 150)
        self.assertEqual(info["kept"], 150)
        keep = np.ones(len(y), bool)
        keep[info["index"]] = False
        np.testing.assert_array_equal(y2, y[keep])
        np.testing.assert_array_equal(X2, X[keep])

    def test_bad_arguments(self):
        """Check bad arguments."""
        X, y = rows()
        with self.assertRaises(ValueError):
            noise.corrupt_labels(X, y, CLASSES, 1.0, "uniform", 0)
        with self.assertRaises(ValueError):
            noise.corrupt_labels(X, y, CLASSES, 0.1, "bogus", 0)
        with self.assertRaises(ValueError):
            noise.corrupt_labels(X, y, [0, 1], 0.1, "uniform", 0)  # labels 2 and 3 are outside the task
        with self.assertRaises(ValueError):
            noise.corrupt_labels(X[y == 0], y[y == 0], [0], 0.1, "uniform", 0)  # nothing to flip to


def write_run(root, name, rows_):
    """Write a fake run folder holding a metrics.csv.

    Args:
        root: folder to create the run in.
        name: run folder name.
        rows_: list of dicts (one per metrics row; the first fixes the column order).

    Returns:
        None.
    """
    d = os.path.join(root, name)
    os.makedirs(d)
    cols = list(rows_[0])
    with open(os.path.join(d, "metrics.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows_:
            f.write(",".join(str(r[c]) for c in cols) + "\n")


def metric_row(method, task, cal, known, **kw):
    """Build one metrics row like the ones run_baselines.py writes.

    Args:
        method: method name.
        task: task number.
        cal: calibration known mAP50.
        known: known mAP50.
        **kw: any column to override or add.

    Returns:
        dict of metrics columns.
    """
    return {
        "method": method,
        "task": task,
        "cal_known_map50": cal,
        "known_map50": known,
        "prev_map50": known - 1,
        "u_recall": 10.0,
        "gt_acc_seen": 70.0,
        "bytes": 30800,
        "n_keyframes": 5,
        **kw,
    }


class Summary(unittest.TestCase):
    def test_table_from_synthetic_runs(self):
        """Check table from synthetic runs."""
        with tempfile.TemporaryDirectory() as root:
            for seed, (clean, noisy) in enumerate([(14.0, 12.0), (16.0, 10.0)]):
                write_run(
                    root,
                    f"20261213-10000{seed}_noise_base_clean_s{seed}",
                    [metric_row("ncm", 1, 1.0, clean), metric_row("ncm", 2, 1.0, clean)],
                )
                # two alphas: the one with the better calibration mAP (second) is the one reported
                write_run(
                    root,
                    f"20261213-10010{seed}_noise_base_uniform_p10_s{seed}",
                    [metric_row("ncm", 2, 0.5, 99.0), metric_row("ncm", 2, 0.9, noisy)],
                )
            # a folder from an older submission of the same condition and seed is ignored
            write_run(root, "20261212-090000_noise_base_uniform_p10_s0", [metric_row("ncm", 2, 0.9, 50.0)])
            newest = SN.find_runs(root)
            self.assertEqual(len(newest), 4)
            data, used = SN.collect(newest)
            self.assertEqual(data[("uniform", 10)]["ncm"]["known_map50"], [12.0, 10.0])
            md = SN.tables(data, used)
            self.assertIn("15.00 ± 1.41 (n=2)", md)  # clean: mean and sample sd of 14 and 16
            self.assertIn("11.00 ± 1.41 (n=2)", md)  # noisy: 12 and 10
            self.assertNotIn("99.00", md)  # the worse-calibrated alpha is not reported

    def test_single_seed_is_marked(self):
        """Check single seed is marked."""
        self.assertEqual(SN.mean_sd([12.0]), "12.00 (n=1)")
        self.assertEqual(SN.mean_sd([]), "")


if __name__ == "__main__":
    unittest.main()
