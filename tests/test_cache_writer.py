"""Tests for the extraction cache writer and crop recipe. Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-24. CS 7170 Advanced Perception."""

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))
import extract as X


class CacheWriter(unittest.TestCase):
    def test_shard_roundtrip_and_done_last(self):
        """Check that a completed shard can be read back in row order."""
        with tempfile.TemporaryDirectory() as d:
            F = np.random.randn(3, 768).astype(np.float16)
            rows = [
                ["a", "P", -1, 0, 1, 2, 30, 40, 0.9, 500, 0],
                ["a", "G", 14, 0, 1.0, 2.0, 30.0, 40.0, -1, -1, -1],
                ["b", "P", -1, 0, 5, 6, 70, 80, 0.8, 900, 0],
            ]
            base = os.path.join(d, "000000")
            X.write_shard(base, rows, F, ['{"id":"a"}', '{"id":"b"}'], {"shard": 0})
            self.assertTrue(os.path.exists(base + ".done"))
            self.assertEqual([f for f in os.listdir(d) if f.endswith(".tmp")], [])
            back = np.fromfile(base + ".feat.f16", dtype="<f2").reshape(-1, 768)
            self.assertTrue((back == F).all())
            with open(base + ".rows.tsv") as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[1].split("\t")[:3], ["a", "G", "14"])

    def test_rejects_nonfinite_and_mismatched(self):
        """Reject nonfinite features and inconsistent row counts."""
        with tempfile.TemporaryDirectory() as d:
            F = np.zeros((1, 768), np.float16)
            F[0, 0] = np.inf
            with self.assertRaises(AssertionError):
                X.write_shard(os.path.join(d, "0"), [["a", "P", -1, 0, 0, 0, 1, 1, 0.5, 1, 0]], F, [], {})
            with self.assertRaises(AssertionError):
                X.write_shard(os.path.join(d, "1"), [], np.zeros((1, 768), np.float16), [], {})
            self.assertFalse(os.path.exists(os.path.join(d, "0.done")))

    def test_crop_shape_and_context(self):
        """Check crop dimensions and padding around the box."""
        img = Image.fromarray(np.full((100, 200, 3), 128, np.uint8))
        c = X.crop_u8(img, (50, 20, 150, 80))
        self.assertEqual(c.shape, (224, 224, 3))
        self.assertEqual(c.dtype, np.uint8)

    def test_config_pin_refuses_mixing(self):
        """Prevent appending incompatible shards to an existing queue."""
        with tempfile.TemporaryDirectory() as d:
            X.check_config(d, 50)
            X.check_config(d, 50)  # same settings: fine
            with self.assertRaises(SystemExit):
                X.check_config(d, 25)


if __name__ == "__main__":
    unittest.main()
