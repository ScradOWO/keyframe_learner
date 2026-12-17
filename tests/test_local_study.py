"""Regression checks for the local ORE pilot and reporting.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("baselines", "pipeline", "experiments")]
import local_pilot as pilot
import extend_test
import colab_test
import colab_worker
import modal_cache
import local_tables
import run_baselines as run
import summarize


class LocalStudy(unittest.TestCase):
    def test_explorer_coverage(self):
        """Reject pilot proposals and partial training even when test image IDs match."""
        cfg = dict(kf_K=768, kf_q=4, obj_train_shards=60, fixed_alpha=True)
        shards = {"q2_t1": list(range(312)), "q3_coco": list(range(1910))}
        rows = [
            dict(
                task=t,
                learn_boxes=n,
                obj_alpha=0.5,
                proposals=763155,
                method="keyframe_K768_r16_dl",
                threshold_rule="share",
                accept=0.95,
                objectness="geom+feat",
            )
            for t, n in enumerate((37594, 109847, 109291, 132689), 1)
        ]
        local_tables.check_explorer("fullwidth", cfg, shards, rows)
        with self.assertRaises(ValueError):
            local_tables.check_explorer("fullwidth", cfg, shards, rows[:-1])
        with self.assertRaises(ValueError):
            local_tables.check_explorer("fullwidth", cfg, dict(shards, q2_t1=list(range(95))), rows)
        rows[0]["proposals"] = 763146
        with self.assertRaises(ValueError):
            local_tables.check_explorer("fullwidth", cfg, shards, rows)

    def test_modal_snapshot(self):
        """Upload only the project index and complete shards, keeping the pending IDs stable."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            index = root / "data/index"
            index.mkdir(parents=True)
            (index / "images.jsonl").write_text("{}\n")
            (index / "private.json").write_text("{}")
            for q in ("q0_test", "q1_val", "q2_t1", "q3_coco"):
                colab_worker.extract.check_config(str(root / "cache" / q), 50)
            queue = root / "cache/q0_test"
            for suffix in colab_worker.PARTS:
                (queue / ("000000" + suffix)).touch()
            (queue / "000001.feat.f16").touch()
            pending = [(queue / "000001", {"id": "000015"})]
            with patch.multiple(modal_cache, TARGET=root, OUT=root):
                modal_cache.snapshot(pending)
                with self.assertRaises(SystemExit):
                    modal_cache.snapshot(pending)
            self.assertEqual(json.loads((root / "jobs.json").read_text()), [["000001", {"id": "000015"}]])
            with zipfile.ZipFile(root / "prior.zip") as z:
                self.assertEqual(len(z.namelist()), 9)
                self.assertIn("cache/q0_test/000000.done", z.namelist())
                self.assertNotIn("cache/q0_test/000001.feat.f16", z.namelist())
                self.assertNotIn("data/index/private.json", z.namelist())

    def test_colab_checkpoint_roundtrip(self):
        """An imported image must match the assigned ID, GT, dimensions and local cache format."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "source"
            key = "000045"
            rec = dict(id="000001", w=40, h=50, gt=[dict(cls=1, difficult=0, box=[0, 0, 30, 40])])
            colab_worker.extract.check_config(str(folder), 50)
            rows = [[rec["id"], "G", 1, 0, 0, 0, 30, 40, -1, -1, -1]]
            masks = [json.dumps(dict(id=rec["id"], w=40, h=50, rle=[]))]
            colab_worker.extract.write_shard(
                str(folder / key), rows, np.ones((1, 768)), masks, dict(ids=[rec["id"]], rows=1)
            )
            dest = Path(tmp) / key
            with zipfile.ZipFile(colab_worker.checkpoint(folder, [key])) as z:
                with self.assertRaises(ValueError):
                    colab_test.install(z, dest, dict(rec, id="000002"))
                self.assertFalse(dest.with_suffix(".done").exists())
                self.assertTrue(colab_test.install(z, dest, rec))
                self.assertFalse(colab_test.install(z, dest, rec))
                for ext in colab_worker.PARTS:
                    self.assertEqual(dest.with_suffix(ext).read_bytes(), (folder / (key + ext)).read_bytes())
            notebook = colab_test.notebook([(key, rec)])
            self.assertEqual(len(notebook["cells"]), 4)

    def test_full_test_reserves_training_and_calibration(self):
        """Expand only the published test IDs, without reusing non-test records."""
        records = [
            dict(id="a", roles=["test"]),
            dict(id="b", roles=["val"]),
            dict(id="c", roles=["t1_train"]),
        ]
        missing = extend_test.missing_test_ids
        self.assertEqual(missing({"a", "d"}, records, ["a"]), ["d"])
        for bad in ("b", "c"):
            with self.assertRaises(ValueError):
                missing({"a", bad}, records, ["a"])
        for wrong in ([], ["a", "a"], ["d"]):
            with self.assertRaises(ValueError):
                missing({"a", "d"}, records, wrong)

    def test_full_test_resume(self):
        """An interrupted image can restart. A mismatched or truncated completed image must fail."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "000045"
            self.assertFalse(extend_test.completed(base, "a"))
            feats = np.ones((1, pilot.C.FEAT_DIM), np.float16)
            extend_test.extract.write_shard(str(base), [["a", "P"]], feats, ["{}"], {"ids": ["a"], "rows": 1})
            self.assertTrue(extend_test.completed(base, "a"))
            with self.assertRaises(ValueError):
                extend_test.completed(base, "b")
            base.with_suffix(".feat.f16").write_bytes(b"")
            with self.assertRaises(ValueError):
                extend_test.completed(base, "a")

    def test_selection_excludes_published_test_and_validation(self):
        """Training roles may overlap each other but never evaluation or calibration."""
        roles, test = pilot.selection()
        val = set(pilot.index.read_ids("all_task_val"))
        self.assertFalse(roles.keys() & test)
        for iid, assigned in roles.items():
            if iid in val:
                self.assertEqual(assigned, ["val"])
        for t in range(1, 5):
            key = f"t{t}_train"
            actual = {i for i in roles if key in roles[i]}
            self.assertTrue(actual and actual <= set(pilot.index.read_ids(key)))

    def test_linear_search_cannot_see_future_classes(self):
        """Changing a future feature cannot change either input to the search."""
        X = np.eye(3, dtype=np.float32)
        val = dict(feat=X.copy(), label=np.array([3, 19, 20]), difficult=np.zeros(3))
        with patch.object(run.M, "pick_linear_hparams") as pick:
            for x in (1, 1000):
                val["feat"][2] = x
                run.tune_linear((X[:2], val["label"][:2]), val, 1, "cpu")
                for labels in pick.call_args.args[1::2]:
                    self.assertEqual(list(labels), [3, 19])
            with self.assertRaises(ValueError):
                run.tune_linear((X, val["label"]), val, 1, "cpu")

    def test_limits_and_mixed_seeds(self):
        """Charge the extra rule and preserve runs that share a method name."""
        with tempfile.TemporaryDirectory() as d:
            for seed in (0, 1):
                path = Path(d) / f"20261213-000000_ref_s{seed}"
                path.mkdir()
                csvfile = path / "metrics.csv"
                csvfile.write_text("method,task,bytes,rule_bytes\nkeyframe,1,50000,400\n")
                self.assertEqual(run.replay_limits(csvfile, 1), [50400])
                with self.assertRaises(ValueError):
                    run.replay_limits(csvfile, 2)
            with self.assertRaises(ValueError):
                summarize.latest(d, "ref")
            self.assertEqual(summarize.latest(d, "ref", 1), str(path))

    def test_roundtrip_projected_and_identity(self):
        """The saved K=768 equivalent must not materialize an identity basis."""
        X = np.random.default_rng(8).normal(size=(12, 5))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "space.npz"
            for k in (3, 5):
                before = run.KF.fit_object_space(X, k)
                run.KF.save_space(path, before)
                with np.load(path) as f:
                    self.assertEqual("basis" in f, k != 5)
                after = run.KF.load_space(path)
                np.testing.assert_array_equal(run.KF.project(X, before), run.KF.project(X, after))

    def test_decoupled_ranking(self):
        """With alpha=1 changing the novelty magnitude cannot reorder known boxes."""
        boxes = np.array([[1, 1, 4, 4], [1, 1, 4, 5]])
        for margins in ([1, 10], [10, 1]):
            out = run.detect.make_detections_nv(
                ["a", "a"], boxes, np.zeros(2), np.array(margins), 1, obj=np.array([0.9, 0.6]), alpha=1
            )
            np.testing.assert_array_equal(out["a"][0], boxes[:1])
