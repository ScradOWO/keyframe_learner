"""Tests for the one-class cost table and the local accuracy-against-bytes plot.
Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception."""
import csv
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (HERE, os.path.join(REPO, "scripts"), os.path.join(REPO, "experiments")):
    sys.path.insert(0, p)
import add_class_cost_local as AC  # noqa: E402
import plot_bytes_local as PB  # noqa: E402
from test_noise_feats import build_src  # noqa: E402
from test_noise_feats import table_line  # noqa: E402

DIM, RANK = 8, 2


def write_memory(path, labels_with_patches):
    """Write a minimal KFM1 memory export.

    Args:
        path: file to write.
        labels_with_patches: list of (label, number of patches) pairs; each patch has rank RANK.

    Returns:
        None.
    """
    rng = np.random.default_rng(0)
    patches = [lab for lab, n in labels_with_patches for _ in range(n)]
    out = bytearray(struct.pack("<4sII", b"KFM1", len(patches), DIM))
    for lab in patches:
        out += struct.pack("<II", lab, RANK) + struct.pack("<fff", 0.5, 1.0, 0.25)
        out += rng.standard_normal(DIM).astype("<f4").tobytes() + np.array([2.0, 1.0], "<f4").tobytes()
        out += rng.standard_normal((RANK, DIM)).astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(out)


def patch_plan(t):
    """Plan the patches of the export made after task t.

    Args:
        t: task number (1-4).

    Returns:
        list of (label, patch count): classes 0..20t-1 with 1 + c % 3 patches each, plus background with 3.
    """
    return [(c, 1 + c % 3) for c in range(20 * t)] + [(80, 3)]


class OneClassCost(unittest.TestCase):
    def setUp(self):
        """Create temporary study inputs."""
        self.tmp = tempfile.TemporaryDirectory()
        self.src = build_src(self.tmp.name)
        for t in range(1, 5):
            write_memory(os.path.join(self.src, f"memory_inc{t}.bin"), patch_plan(t))

    def tearDown(self):
        """Release the temporary test directory."""
        self.tmp.cleanup()

    def test_floats_per_class(self):
        """Check floats per class."""
        dim, by = AC.floats_by_label(os.path.join(self.src, "memory_inc1.bin"))
        self.assertEqual(dim, DIM)
        per_patch = DIM * (1 + RANK) + RANK + 3
        self.assertEqual(by[0], (1, per_patch))
        self.assertEqual(by[2], (3, 3 * per_patch))
        self.assertEqual(by[80], (3, 3 * per_patch))

    def test_table_and_summary(self):
        """Check table and summary."""
        rows, summary = AC.cost_table(self.src)
        self.assertEqual([s["task"] for s in summary], [1, 2, 3, 4])
        self.assertTrue(all(s["old_classes_unchanged"] for s in summary))
        self.assertEqual(sum(1 for r in rows if r["task"] == 2), 20)              # no background row after task 1
        self.assertEqual(sum(1 for r in rows if r["task"] == 1), 21)              # 20 classes and the background
        r0 = next(r for r in rows if r["class"] == 0)
        self.assertEqual(r0["memory_bytes"], (DIM * (1 + RANK) + RANK + 3) * 2)
        self.assertEqual(r0["ncm_bytes"], DIM * 2)
        self.assertEqual(r0["linear_bytes"], (DIM + 1) * 2)
        self.assertEqual(r0["knn_bytes"], r0["train_rows"] * DIM * 2)
        self.assertGreater(r0["train_rows"], 0)
        increases = [s["memory_increase_bytes"] for s in summary]
        self.assertEqual(sum(increases), summary[-1]["memory_total_bytes"])

    def test_a_changed_old_class_is_reported(self):
        """Check a changed old class is reported."""
        plan = patch_plan(2)
        plan[0] = (0, 3)                                                         # class 0 grows after task 2
        write_memory(os.path.join(self.src, "memory_inc2.bin"), plan)
        _, summary = AC.cost_table(self.src)
        self.assertTrue(summary[0]["old_classes_unchanged"])
        self.assertFalse(summary[1]["old_classes_unchanged"])

    def test_stops_at_the_last_export(self):
        """Check stops at the last export."""
        os.remove(os.path.join(self.src, "memory_inc4.bin"))
        _, summary = AC.cost_table(self.src)
        self.assertEqual(len(summary), 3)


class BytesPlot(unittest.TestCase):
    TABLE = "\n".join([
        "train 100 crops | test 50 boxes (40 objects) | tasks: 20 classes each, background in task 1",
        table_line("keyframe memory", 5.16, [80, 78, 76, 74], [80, 70, 65, 60], 55, 90),
        table_line("NCM (class means)", 0.12, [70, 60, 55, 50], [70, 60, 55, 50], 45, 80),
        table_line("1-NN (keeps every crop)", 150.0, [75, 70, 68, 66], [75, 70, 68, 66], 60, 85),
        table_line("linear, task by task, no replay", 0.12, [70, 40, 30, 25], [70, 40, 30, 25], 20, 90)])

    def test_points(self):
        """Check points."""
        pts = PB.points(self.TABLE)
        by = {p[0]: p for p in pts}
        self.assertEqual(set(by), {"memory", "NCM", "1-NN", "linear fine-tuned"})
        self.assertTrue(by["memory"][1] and not by["NCM"][1])
        self.assertAlmostEqual(by["memory"][2], 5.16e6)
        self.assertEqual((by["memory"][4], by["memory"][5]), (74.0, 60.0))
        self.assertEqual([p[2] for p in pts], sorted(p[2] for p in pts))          # sorted by bytes

    def test_figure_and_csv(self):
        """Render the chart and verify the output files."""
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib is not installed")
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "bytes")
            PB.draw(PB.points(self.TABLE), out, "test")
            self.assertGreater(os.path.getsize(out + ".png"), 1000)
            self.assertGreater(os.path.getsize(out + ".pdf"), 1000)


if __name__ == "__main__":
    unittest.main()
