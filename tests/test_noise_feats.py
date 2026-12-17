"""Tests for the noisy copy of a COCO feature folder and the summary of the local sweep.
Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for sub in ("scripts", "experiments"):
    sys.path.insert(0, os.path.join(REPO, sub))
import noise_feats as NF  # noqa: E402
import summarize_noise_local as SL  # noqa: E402

PER_CLASS = 6
IMAGES = 12  # image ids 1..12; id % 10 == 1 (ids 1 and 11) is the calibration split


def build_src(root, noise=0.1):
    """Write a small synthetic feature folder: 4 tasks x 20 classes, PER_CLASS objects per class and one positive per object.

    Args:
        root: folder to create `src` in.
        noise: float, spread of the features around each class's centre.

    Returns:
        str, path of the folder written (with stale memory and calibration files to check they are not copied).
    """
    rng = np.random.default_rng(0)
    gt, pos, rows_gt, rows_pos = [], [], [], []
    k = 0
    for c in range(80):
        for j in range(PER_CLASS):
            img = 1 + (k % IMAGES)
            box = (10 * j, 20 * j, 50, 60)
            center = np.zeros(NF.D)
            center[c] = 5.0  # class c sits along its own axis, so "nearest" has a meaning
            gt.append(center + noise * rng.standard_normal(NF.D))
            rows_gt.append(f"{img}\t{box[0]}\t{box[1]}\t{box[2]}\t{box[3]}\t{c}")
            pos.append(center + noise * rng.standard_normal(NF.D))
            rows_pos.append(
                f"{img}\t{box[0] + 2}\t{box[1] + 2}\t{box[2]}\t{box[3]}\t{c}"
            )  # IoU well above 0.5
            k += 1
    src = os.path.join(root, "src")
    os.makedirs(src)
    NF.write_split(src, "train_gt", np.array(gt), rows_gt)
    NF.write_split(src, "train_pos", np.array(pos), rows_pos)
    bg = [f"{1 + i}\t0\t0\t30\t30\t80" for i in range(5)]
    NF.write_split(src, "train_bg", rng.standard_normal((5, NF.D)), bg)
    NF.write_split(src, "test_gt", rng.standard_normal((3, NF.D)), [f"5\t0\t0\t9\t9\t{c}" for c in range(3)])
    for stale in (
        "memory_inc1.bin",
        "memory.bin",
        "ow_calibration.json",
        "screen_flags.tsv",
        "promotion.json",
    ):
        Path(src, stale).write_text("stale")
    Path(src, "meta.json").write_text("{}")
    return src


def labels(path, name):
    """Read the labels of one split.

    Args:
        path: feature folder.
        name: split name.

    Returns:
        int array of the split's labels.
    """
    return NF.fields(NF.read_split(path, name)[1])[2]


class NoisyCopy(unittest.TestCase):
    def setUp(self):
        """Create temporary study inputs."""
        self.tmp = tempfile.TemporaryDirectory()
        self.src = build_src(self.tmp.name)
        self.dst = os.path.join(self.tmp.name, "dst")

    def tearDown(self):
        """Release the temporary test directory."""
        self.tmp.cleanup()

    def test_zero_noise_is_identical(self):
        """Check zero noise is identical."""
        NF.noisy_copy(self.src, self.dst, 0.0, "uniform", 0)
        for name in ("train_gt", "train_pos"):
            np.testing.assert_array_equal(NF.read_split(self.dst, name)[0], NF.read_split(self.src, name)[0])
            self.assertEqual(NF.read_split(self.dst, name)[1], NF.read_split(self.src, name)[1])

    def test_relabel_counts_task_membership_and_calibration(self):
        """Check relabel counts, task boundaries and held-out rows."""
        s = NF.noisy_copy(self.src, self.dst, 0.25, "uniform", 3)
        old, new = labels(self.src, "train_gt"), labels(self.dst, "train_gt")
        ids = NF.fields(NF.read_split(self.src, "train_gt")[1])[0]
        cal = np.array([int(i) % 10 == 1 for i in ids])
        self.assertEqual(len(new), len(old))
        self.assertTrue((new[cal] == old[cal]).all())  # calibration images stay clean
        self.assertTrue(((new // 20) == (old // 20)).all())  # every label stays inside its task
        for t in range(4):
            in_task = (old // 20 == t) & ~cal
            self.assertEqual(int((new[in_task] != old[in_task]).sum()), int(round(0.25 * in_task.sum())))
        self.assertEqual(s["gt_corrupted"], int((new != old).sum()))
        np.testing.assert_array_equal(
            NF.read_split(self.dst, "train_gt")[0], NF.read_split(self.src, "train_gt")[0]
        )

    def test_positives_follow_their_object(self):
        """Check positives follow their object."""
        NF.noisy_copy(self.src, self.dst, 0.3, "nearest", 4)
        g_new = labels(self.dst, "train_gt")
        p_new = labels(self.dst, "train_pos")
        p_old = labels(self.src, "train_pos")
        ids = NF.fields(NF.read_split(self.src, "train_pos")[1])[0]
        cal = np.array([int(i) % 10 == 1 for i in ids])
        # here positive i was cut from object i, so its label must equal that object's new label (calibration excepted)
        np.testing.assert_array_equal(p_new[~cal], g_new[~cal])
        np.testing.assert_array_equal(p_new[cal], p_old[cal])

    def test_missing_drops_aligned_rows(self):
        """Check missing drops aligned rows."""
        NF.noisy_copy(self.src, self.dst, 0.2, "missing", 5)
        for name in ("train_gt", "train_pos"):
            X, lines = NF.read_split(self.dst, name)  # raises if .f32 and .tsv disagree
            self.assertLess(len(lines), 480)
            self.assertTrue(all(len(l.split("\t")) == 6 for l in lines))
        self.assertEqual(len(labels(self.dst, "train_gt")), len(labels(self.dst, "train_pos")))

    def test_what_is_copied_and_what_is_not(self):
        """Check what is copied and what is not."""
        NF.noisy_copy(self.src, self.dst, 0.1, "uniform", 6)
        names = set(os.listdir(self.dst))
        self.assertFalse(
            {"memory_inc1.bin", "memory.bin", "ow_calibration.json", "screen_flags.tsv", "promotion.json"}
            & names
        )  # fitted on other labels
        self.assertTrue(
            {"train_bg.f32", "test_gt.tsv", "meta.json", "label_noise.json", "label_noise.npz"} <= names
        )
        self.assertTrue(os.path.islink(os.path.join(self.dst, "test_gt.f32")))
        self.assertFalse(os.path.islink(os.path.join(self.dst, "train_gt.f32")))

    def test_refuses_same_or_nonempty_destination(self):
        """Protect the source and existing output files."""
        with self.assertRaises(ValueError):
            NF.noisy_copy(self.src, self.src, 0.1, "uniform", 0)
        NF.noisy_copy(self.src, self.dst, 0.1, "uniform", 0)
        with self.assertRaises(ValueError):
            NF.noisy_copy(self.src, self.dst, 0.1, "uniform", 0)

    def test_same_seed_same_copy(self):
        """Verify repeatability with a fixed seed."""
        a, b = os.path.join(self.tmp.name, "a"), os.path.join(self.tmp.name, "b")
        NF.noisy_copy(self.src, a, 0.2, "uniform", 7)
        NF.noisy_copy(self.src, b, 0.2, "uniform", 7)
        np.testing.assert_array_equal(labels(a, "train_gt"), labels(b, "train_gt"))


def table_line(name, mb, t1, allseen, o81, bg):
    """Format one results row exactly as scripts/cil_baselines.py prints it.

    Args:
        name: method name.
        mb: stored size in MB.
        t1: four task-1 accuracies after tasks 1..4.
        allseen: four all-seen accuracies after tasks 1..4.
        o81: accuracy on objects with background competing.
        bg: accuracy on background.

    Returns:
        str, one table line.
    """
    return (
        f"{name:<40}{mb:7.2f} | "
        + " ".join(f"{v:5.1f}" for v in t1)
        + " | "
        + " ".join(f"{v:5.1f}" for v in allseen)
        + f" | {o81:5.1f} {bg:5.1f} {(o81 + bg) / 2:5.1f}"
    )


def table(scale):
    """Build a small fake results table in the cil_baselines.py format.

    Args:
        scale: float, multiplies the task-1 accuracy after task 4 (to make runs differ).

    Returns:
        str, the table.
    """
    return "\n".join(
        [
            "train 100 crops | test 50 boxes (40 objects) | tasks: 20 classes each, background in task 1",
            f"{'method':<40}{'MB f16':>7} | task-1 after T1..T4     | all seen after T1..T4   | objects  bg  mean",
            table_line("keyframe memory", 5.16, [80, 78, 76, 74 * scale], [80, 70, 65, 60], 55, 90),
            table_line(
                "SLDA (shared covariance, eps=0.01)", 1.1, [70, 66, 64, 63 * scale], [70, 60, 55, 50], 45, 80
            ),
            table_line(
                "linear + replay, same MB (1234 examples)",
                5.0,
                [70, 55, 48, 43 * scale],
                [70, 52, 45, 40],
                35,
                70,
            ),
            table_line(
                "linear, joint (keeps all data, wd=0.0001)",
                153.41,
                [80, 79, 78, 77 * scale],
                [80, 75, 70, 66],
                40,
                95,
            ),
        ]
    )  # name longer than the column


class LocalSummary(unittest.TestCase):
    def test_parse_table(self):
        """Recover all task metrics from a printed table."""
        t = SL.parse_table(table(1.0))
        self.assertEqual(set(t), {"keyframe memory", "SLDA", "linear + replay, same MB", "linear, joint"})
        self.assertEqual(t["linear, joint"]["mb"], 153.41)
        self.assertEqual(t["keyframe memory"]["t1_after_T4"], 74.0)
        self.assertEqual(t["keyframe memory"]["background"], 90.0)
        self.assertEqual(t["keyframe memory"]["mb"], 5.16)

    def test_aggregate_over_seeds(self):
        """Check aggregate over seeds."""
        with tempfile.TemporaryDirectory() as d:
            for name, scale in (
                ("clean_s0", 1.0),
                ("uniform_p10_s0", 0.9),
                ("uniform_p10_s1", 0.8),
                ("nearest_p10_s0", 0.7),
            ):
                Path(d, name + ".txt").write_text(table(scale))
            Path(d, "notes.txt").write_text("ignored")
            data, files = SL.collect(d)
            self.assertEqual(len(data[("uniform", 10)]["keyframe memory"]["t1_after_T4"]), 2)
            md = SL.tables(data, files)
            self.assertIn("74.0 (n=1)", md)  # clean
            self.assertIn("62.9 ± 5.2 (n=2)", md)  # mean and sample sd of 66.6 and 59.2
            self.assertNotIn("notes.txt", md)


if __name__ == "__main__":
    unittest.main()
