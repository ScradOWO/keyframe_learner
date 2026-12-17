"""Offline checks for the submitted results and inference checkpoints.
Atharva Keskar, Romit Basak, Darshan Kedari · 2026-12-14 · CS 7170 Advanced Perception
"""

import csv
import json
import statistics
import struct
import sys
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from common import CLASSES, VOC_CLASSES

TABLES = ROOT / "docs/results"
DEMO = ROOT / "demo/reference"


def read(path):
    """Read a results table with the field names retained."""
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Submission(unittest.TestCase):
    def test_coverage_and_budgets(self):
        """Check the ORE list, run inventory, training coverage and matched replay caps."""
        ids = (ROOT / "eval/splits/ore_m_owodb/all_task_test.txt").read_text().split()
        (coverage,) = read(TABLES / "coverage.csv")
        self.assertEqual(len(ids), int(coverage["evaluated_lines"]))
        self.assertEqual(len(set(ids)), int(coverage["evaluated_unique"]))
        rows = read(TABLES / "all_full_runs.csv")
        settings = json.loads((TABLES / "settings.json").read_text())["runs"]
        self.assertEqual({r["run"] for r in rows}, set(settings))
        study = {r["run"] for r in read(TABLES / "runs.csv")}
        self.assertEqual(len(study), 9)
        caps, used = {}, {}
        for r in rows:
            t = int(r["task"])
            self.assertEqual(int(r["learn_boxes"]), [37594, 109847, 109291, 132689][t - 1])
            self.assertEqual(int(r["eval_images"]), int(coverage["evaluated_unique"]))
            if r["run"] in study and float(r["obj_alpha"]) == 0.5:
                self.assertEqual(int(r["proposals"]), 763155)
                key = int(r["seed"]), t
                if "_ref_" in r["run"]:
                    caps[key] = int(r["total_bytes"])
                if "_linear_replay_" in r["run"]:
                    used[key] = int(r["replay_budget"])
                    self.assertLessEqual(int(r["total_bytes"]), used[key])
        self.assertEqual(len(caps), 12)
        self.assertEqual(caps, used)

    def test_reported_comparisons(self):
        """Recompute every internal headline AP and retention loss from class-level detections."""
        # Recover a separate series for each run and classifier.
        scores = defaultdict(dict)
        for r in read(TABLES / "per_class.csv"):
            key = r["run"], r["method"], int(r["task"])
            self.assertNotIn(r["class"], scores[key])
            scores[key][r["class"]] = float(r["ap50"])
        main = [r for r in read(TABLES / "comparison.csv") if r["seeds"]]
        self.assertEqual(len(main), 11)
        raw = read(TABLES / "all_full_runs.csv")
        for row in main:
            sources = row["source_runs"].split(" | ")
            method = row["method_id"]
            self.assertEqual(len(sources), int(row["seeds"]))
            # Compare the same 20 original classes across all four tasks.
            for t in range(1, 5):
                tasks = [scores[source, method, t] for source in sources]
                for task in tasks:
                    self.assertEqual(set(task), set(CLASSES[: 20 * t]))
                mean_ap = statistics.mean(statistics.mean(v.values()) for v in tasks)
                self.assertAlmostEqual(mean_ap, float(row[f"T{t}_mAP50"]), places=5)
                subset = [
                    r
                    for r in raw
                    if r["run"] in sources
                    and r["method"] == method
                    and int(r["task"]) == t
                    and r["obj_alpha"] == "0.5"
                ]
                self.assertEqual(len(subset), len(sources))
                for field in ["total_bytes"] + (["u_recall", "a_ose", "wi"] if t < 4 else []):
                    self.assertAlmostEqual(
                        statistics.mean(float(r[field]) for r in subset), float(row[f"T{t}_{field}"])
                    )
                if t == 4:
                    retained = statistics.mean(v[c] for v in tasks for c in VOC_CLASSES)
                    self.assertAlmostEqual(
                        float(row["T1_mAP50"]) - retained, float(row["T1_AP_loss"]), places=5
                    )

    def test_demo_states(self):
        """Check the released KFM2 headers against the seed-zero run and its file sizes."""
        metrics = [r for r in read(DEMO / "metrics.csv") if float(r["obj_alpha"]) == 0.5]
        self.assertEqual([int(r["task"]) for r in metrics], [1, 2, 3, 4])
        for row in metrics:
            state = DEMO / "kf/main" / f"state{row['task']}.kfm"
            with state.open("rb") as f:
                self.assertEqual(struct.unpack("<4sIII", f.read(16)), (b"KFM2", 2, 256, 16))
            self.assertEqual(
                state.stat().st_size + (DEMO / "kf/object_space.npz").stat().st_size,
                int(row["checkpoint_bytes"]),
            )
