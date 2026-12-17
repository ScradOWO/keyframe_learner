"""Tests for the unknown -> labeled promotion copy.
Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception."""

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
import promote_feats as PF  # noqa: E402
from test_noise_feats import build_src, labels  # noqa: E402


class Clustering(unittest.TestCase):
    def test_kmeans_separates_blobs(self):
        """Verify k-means separates the synthetic groups."""
        rng = np.random.default_rng(0)
        X = np.concatenate(
            [
                c + 0.05 * rng.standard_normal((40, 6))
                for c in (np.eye(6)[0] * 5, np.eye(6)[1] * 5, np.eye(6)[2] * 5)
            ]
        )
        a = PF.kmeans(X, 3, seed=1)
        for i in range(3):
            self.assertEqual(len(set(a[i * 40 : (i + 1) * 40].tolist())), 1)
        self.assertEqual(len(set(a.tolist())), 3)

    def test_purity_and_nmi(self):
        """Verify cluster purity and normalized mutual information."""
        truth = np.array([0, 0, 0, 1, 1, 1])
        self.assertEqual(PF.purity_and_nmi(np.array([5, 5, 5, 9, 9, 9]), truth), (1.0, 1.0))
        purity, nmi = PF.purity_and_nmi(np.zeros(6, int), truth)  # one cluster for two classes
        self.assertEqual(purity, 0.5)
        self.assertAlmostEqual(nmi, 0.0, places=6)

    def test_teacher_names_the_majority_of_what_it_sees(self):
        """Check teacher names the majority of what it sees."""
        rng = np.random.default_rng(0)
        self.assertEqual(PF.name_cluster(np.array([3, 3, 3, 7]), 0, rng), 3)
        self.assertEqual(
            PF.name_cluster(np.array([3, 3, 3, 7]), 100, rng), 3
        )  # budget above the size = all members
        self.assertEqual(PF.name_cluster(np.array([4]), 1, rng), 4)


class PromotedCopy(unittest.TestCase):
    def setUp(self):
        """Create temporary study inputs."""
        self.tmp = tempfile.TemporaryDirectory()
        self.src = build_src(self.tmp.name, noise=0.01)  # tight classes, so clusters can match them
        self.dst = os.path.join(self.tmp.name, "dst")

    def tearDown(self):
        """Release the temporary test directory."""
        self.tmp.cleanup()

    def test_one_cluster_per_class_recovers_every_label(self):
        """Check one cluster per class recovers every label."""
        s = PF.promote(self.src, self.dst, tasks=(2, 3, 4), k=20, budget=0, seed=1)
        old, new = labels(self.src, "train_gt"), labels(self.dst, "train_gt")
        np.testing.assert_array_equal(new, old)
        self.assertEqual(s["label_accuracy"], 1.0)
        self.assertEqual([t["classes_recovered"] for t in s["per_task"]], [20, 20, 20])
        self.assertTrue(all(t["purity"] == 1.0 for t in s["per_task"]))
        self.assertTrue(os.path.exists(os.path.join(self.dst, "promotion.json")))

    def test_too_few_clusters_merge_classes_and_add_label_noise(self):
        """Check too few clusters merge classes and add label noise."""
        s = PF.promote(self.src, self.dst, tasks=(2,), k=5, budget=0, seed=1)
        old, new = labels(self.src, "train_gt"), labels(self.dst, "train_gt")
        task1 = old < 20
        np.testing.assert_array_equal(new[task1], old[task1])  # task 1 stays ground truth
        np.testing.assert_array_equal(
            new[old >= 40], old[old >= 40]
        )  # so do the tasks that were not promoted
        t2 = (old >= 20) & (old < 40)
        self.assertTrue(((new[t2] >= 20) & (new[t2] < 40)).all())  # names stay inside the task
        self.assertLess(s["label_accuracy"], 1.0)
        self.assertLess(s["per_task"][0]["purity"], 1.0)
        self.assertLessEqual(s["per_task"][0]["classes_recovered"], 5)

    def test_only_the_biggest_clusters_are_named(self):
        """Check only the biggest clusters are named."""
        s = PF.promote(self.src, self.dst, tasks=(2,), k=20, budget=0, label_clusters=5, seed=1)
        self.assertEqual(s["per_task"][0]["named"], 5)
        self.assertGreater(s["gt_dropped"], 0)
        # train_gt and train_pos keep matching rows (a dropped object takes its positives with it)
        self.assertLess(len(labels(self.dst, "train_gt")), len(labels(self.src, "train_gt")))
        NF.read_split(self.dst, "train_gt"), NF.read_split(self.dst, "train_pos")

    def test_calibration_and_test_files_untouched_and_positives_follow(self):
        """Verify unchanged calibration and test rows and aligned positive labels."""
        PF.promote(self.src, self.dst, tasks=(2, 3, 4), k=5, budget=1, seed=2)
        g_new, p_new = labels(self.dst, "train_gt"), labels(self.dst, "train_pos")
        ids = NF.fields(NF.read_split(self.src, "train_gt")[1])[0]
        cal = np.array([int(i) % 10 == 1 for i in ids])
        np.testing.assert_array_equal(g_new[cal], labels(self.src, "train_gt")[cal])
        np.testing.assert_array_equal(p_new[~cal], g_new[~cal])  # positive i was cut from object i
        self.assertTrue(os.path.islink(os.path.join(self.dst, "test_gt.f32")))
        self.assertFalse(os.path.exists(os.path.join(self.dst, "memory_inc1.bin")))
        with open(os.path.join(self.dst, "promotion.json")) as f:
            self.assertEqual(json.load(f)["budget"], 1)

    def test_same_seed_same_copy(self):
        """Verify repeatability with a fixed seed."""
        a, b = os.path.join(self.tmp.name, "a"), os.path.join(self.tmp.name, "b")
        PF.promote(self.src, a, k=8, budget=2, seed=3)
        PF.promote(self.src, b, k=8, budget=2, seed=3)
        np.testing.assert_array_equal(labels(a, "train_gt"), labels(b, "train_gt"))


class PromoteSummary(unittest.TestCase):
    def test_only_observed_classes_compete(self):
        """An unnamed class has no mean, and a later class is still ineligible."""
        from coco_scores import observed_classes

        labels = np.array([3, 5, 5, 42, 80])
        self.assertEqual(observed_classes(labels, [3, 4, 5, 80]), [3, 5, 80])

    def test_tables_from_synthetic_runs(self):
        """Check tables from synthetic runs."""
        sys.path.insert(0, os.path.join(REPO, "experiments"))
        import summarize_promote_local as SP
        from test_noise_feats import table_line

        def table(scale):
            """Format the fixture as a local comparison table."""
            return "\n".join(
                [
                    "header",
                    table_line(
                        "keyframe memory", 5.0, [80, 78, 76, 74 * scale], [80, 70, 65, 60 * scale], 55, 90
                    ),
                    table_line(
                        "NCM (class means)", 0.1, [70, 60, 55, 50 * scale], [70, 60, 55, 50 * scale], 45, 80
                    ),
                ]
            )

        with tempfile.TemporaryDirectory() as d:
            for name, scale in (("clean_s0", 1.0), ("promote_k20_b5_s0", 0.9), ("promote_k20_b5_s1", 0.8)):
                with open(os.path.join(d, name + ".txt"), "w") as f:
                    f.write(table(scale))
            for seed, acc in ((0, 0.9), (1, 0.8)):
                run = os.path.join(d, "feats", f"promote_k20_b5_s{seed}")
                os.makedirs(run)
                with open(os.path.join(run, "promotion.json"), "w") as f:
                    json.dump(
                        {
                            "label_accuracy": acc,
                            "gt_dropped": 0,
                            "per_task": [{"purity": 0.9, "classes_recovered": 18, "classes": 20}],
                        },
                        f,
                    )
            data, teacher, files = SP.collect(d)
            md = SP.tables(data, teacher, files)
            self.assertIn("ground truth", md)
            self.assertIn("k=20, budget 5", md)
            self.assertIn("85.0 ± 7.1 (n=2)%", md)  # teacher accuracy: 90 and 80
            self.assertIn("90.0 ± 0.0 (n=2)%", md)  # purity across both seeds
            self.assertIn("18.0 of 20", md)
            self.assertIn("62.9 ± 5.2 (n=2)", md)  # task-1 accuracy after T4 under promotion: 66.6 and 59.2
            self.assertIn("74.0 (n=1)", md)  # ground truth


if __name__ == "__main__":
    unittest.main()
